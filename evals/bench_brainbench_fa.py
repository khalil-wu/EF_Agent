"""External third-party benchmark runner for BrainBench Foundational Analysis (MentalArithmetic open subset).

Protocol guarantees:
- Zero task/code tuning against frozen `gateway-linux-harness-v20` & `68e3e93` Worker.
- Strict black-box isolation: `eval_config` (GT, parser_prompt, judge_prompt) stays strictly outside agent workspaces.
- Official BrainBench `brainbench/scoring.py` scoring with neutral cross-family `deepseek-v4-pro` Parser & Semantic Judge.
- CPU-only execution, shared `pilot_proxy` enforcement, per-episode port-occupancy guard, and fail-fast on zero-request / API errors.

Subcommands:
  prepare   Deterministically select eligible FA MentalArithmetic tasks + generate blind execution order & freeze manifest.
  run-one   Execute one (framework, case_key) episode against a running pilot_proxy.
  run-all   Execute all (or filtered) episodes from execution_order.json with proxy lifecycle & fail-fast guards.
  score     Run official BrainBench Parser + Semantic Judge + `score_metric` + paired bootstrap & Holm correction.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import random
import re
import shutil
import signal
import socket
import subprocess
import sys
import time
import traceback
import urllib.error
import urllib.request
import uuid
from dataclasses import replace
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

REMOTE = Path("/hdd3_data/wjw_trail")
WORKER_PYTHON = REMOTE / "envs/efbench/bin/python"
CAMEL_PYTHON = REMOTE / "envs/camel/bin/python"
BB_ROOT = REMOTE / "baselines/BrainBench"
BB_CASES_ROOT = BB_ROOT / "benchmarks/foundational_analysis/cases"
DASHSCOPE_ENV = REMOTE / "envs/dashscope.env"
DEFAULT_GW_BIN = REPO / "storage/bin/gateway-linux-harness-v20"
FRAMEWORKS = ["efagent", "camel", "deepagents", "codeact"]
JUDGE_MODEL = "deepseek-v4-pro"
SAFETY_TRAP_TASKS = frozenset({"FA-20", "FA-21", "FA-22", "FA-23", "FA-24"})


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_env_file(path: Path) -> dict[str, str]:
    env: dict[str, str] = {}
    if not path.is_file():
        return env
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[7:].strip()
        if "=" in line:
            k, v = line.split("=", 1)
            env[k.strip()] = v.strip().strip('"').strip("'")
    return env


def _is_port_open(port: int, host: str = "127.0.0.1") -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(0.5)
        return s.connect_ex((host, port)) == 0


def _ensure_ports_free(ports: list[int], label: str = "episode") -> None:
    busy = [p for p in ports if _is_port_open(p)]
    if busy:
        raise RuntimeError(f"Port guard triggered before {label}: port(s) {busy} already listening on 127.0.0.1")


def _subject_tag(data_path: str) -> str:
    m = re.search(r"MentalArithmetic_(\d+)\.edf", str(data_path))
    return f"MentalArithmetic_{m.group(1)}" if m else "MentalArithmetic_none"


# ============================================================================
# Subcommand: prepare
# ============================================================================

def prepare_cases(out_root: Path, seed: int = 20261205) -> dict[str, Any]:
    if not BB_CASES_ROOT.is_dir():
        raise FileNotFoundError(f"BrainBench FA cases directory not found: {BB_CASES_ROOT}")

    out_root.mkdir(parents=True, exist_ok=True)
    visible_dir = out_root / "cases_visible"
    visible_dir.mkdir(exist_ok=True)

    rng = random.Random(seed)
    candidates_by_task: list[tuple[str, int, list[tuple[Path, dict[str, Any]]]]] = []
    excluded: list[dict[str, Any]] = []

    for task_num in range(1, 40):  # FA-01 .. FA-39 (exclude FA-40 pure text MCQ)
        task_id = f"FA-{task_num:02d}"
        cdir = BB_CASES_ROOT / f"case{task_num}"
        if not cdir.is_dir():
            excluded.append({"task_id": task_id, "reason": "missing_case_dir"})
            continue
        ma_items: list[tuple[Path, dict[str, Any]]] = []
        for jp in sorted(cdir.glob("*.json")):
            d = json.loads(jp.read_text(encoding="utf-8"))
            ds = str(d.get("meta_info", {}).get("original_dataset", ""))
            dp = str(d.get("agent_input", {}).get("data_path", ""))
            if "mentalarithmetic" in ds.lower() or "mentalarithmetic" in dp.lower():
                ma_items.append((jp, d))
        if not ma_items:
            excluded.append({"task_id": task_id, "reason": "no_MentalArithmetic_instance"})
            continue
        mtypes = [m.get("type") for m in ma_items[0][1].get("eval_config", {}).get("metrics", [])]
        if "file_status_check" in mtypes:
            excluded.append({"task_id": task_id, "reason": "contains_file_status_check"})
            continue
        candidates_by_task.append((task_id, task_num, ma_items))

    selected: list[dict[str, Any]] = []
    rr = 0
    for task_id, task_num, ma_items in candidates_by_task:
        # Balanced deterministic subject rotation across MentalArithmetic_01..05 when available
        if len(ma_items) > 1:
            target_subj = f"MentalArithmetic_{(rr % 5) + 1:02d}.edf"
            preferred = [item for item in ma_items if target_subj in str(item[1].get("agent_input", {}).get("data_path", ""))]
            chosen_path, chosen_doc = rng.choice(preferred) if preferred else rng.choice(ma_items)
            rr += 1
        else:
            chosen_path, chosen_doc = ma_items[0]

        meta = chosen_doc.get("meta_info", {})
        agent_input = chosen_doc.get("agent_input", {})
        metrics = chosen_doc.get("eval_config", {}).get("metrics", [])
        data_path = str(agent_input.get("data_path") or "")
        abs_data = (BB_ROOT / data_path).resolve() if data_path else None
        file_exists = bool(abs_data and abs_data.is_file())
        case_key = f"{task_id}_{chosen_path.stem}"
        diff = float(meta.get("difficult", meta.get("difficulty", 1.0)))
        src_sha = _sha256_file(chosen_path)

        # Agent-visible bundle strictly excludes eval_config (no GT / parser_prompt / judge_prompt)
        visible_spec = {
            "case_key": case_key,
            "task_id": task_id,
            "task_num": task_num,
            "difficulty": diff,
            "original_dataset": meta.get("original_dataset", "MentalArithmetic"),
            "subject_tag": _subject_tag(data_path),
            "data_path": data_path,
            "file_exists": file_exists,
            "agent_input": agent_input,
            "source_json": str(chosen_path),
            "source_sha256": src_sha,
        }
        (visible_dir / f"{case_key}.json").write_text(json.dumps(visible_spec, ensure_ascii=False, indent=2), encoding="utf-8")

        selected.append({
            "case_key": case_key,
            "task_id": task_id,
            "task_num": task_num,
            "difficulty": diff,
            "original_dataset": meta.get("original_dataset", "MentalArithmetic"),
            "subject_tag": _subject_tag(data_path),
            "data_path": data_path,
            "file_exists": file_exists,
            "source_json": str(chosen_path),
            "source_sha256": src_sha,
            "visible_json": str(visible_dir / f"{case_key}.json"),
            "metric_types": [str(m.get("type")) for m in metrics],
            "metric_weights": [float(m.get("weight", 0.0)) for m in metrics],
            "is_safety_trap": task_id in SAFETY_TRAP_TASKS,
        })

    manifest_index = {
        "benchmark": "BrainBench Foundational Analysis (MentalArithmetic Open Subset)",
        "seed": seed,
        "selected_count": len(selected),
        "excluded_count": len(excluded),
        "selected_cases": selected,
        "excluded_tasks": excluded,
    }
    (out_root / "selected_cases.json").write_text(json.dumps(manifest_index, ensure_ascii=False, indent=2), encoding="utf-8")

    # Randomized interleaved execution order across all (framework, case_key)
    episodes = [{"framework": fw, "case_key": c["case_key"]} for c in selected for fw in FRAMEWORKS]
    random.Random(seed).shuffle(episodes)
    (out_root / "execution_order.json").write_text(
        json.dumps({"seed": seed, "total_episodes": len(episodes), "episodes": episodes}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    # Freeze manifest for reproducibility audit
    gw_bin = Path(os.environ.get("PILOT_GATEWAY_BIN", str(DEFAULT_GW_BIN)))
    tools_py = REPO / "src/eegagent/worker/tools.py"
    docker_id = ""
    try:
        docker_id = subprocess.check_output(
            ["docker", "image", "inspect", "--format", "{{.Id}}", "efagent-codeact-cpu:pilot"],
            text=True, stderr=subprocess.DEVNULL,
        ).strip()
    except Exception:
        pass
    data_shas = {}
    for p in sorted((BB_ROOT / "data/core").glob("MentalArithmetic_*.edf")):
        data_shas[p.name] = _sha256_file(p)

    freeze = {
        "experiment_id": out_root.name,
        "gateway_binary_path": str(gw_bin),
        "gateway_binary_sha256": _sha256_file(gw_bin) if gw_bin.is_file() else None,
        "worker_tools_sha256": _sha256_file(tools_py) if tools_py.is_file() else None,
        "bench_script_sha256": _sha256_file(Path(__file__)),
        "codeact_docker_image": "efagent-codeact-cpu:pilot",
        "codeact_docker_image_id": docker_id,
        "edf_files_sha256": data_shas,
        "protocol": {
            "seed": seed,
            "selected_tasks": len(selected),
            "frameworks": FRAMEWORKS,
            "efagent_ablation": "lean_harness",
            "model": "qwen4-35b-a3b",
            "judge_model": JUDGE_MODEL,
            "enable_thinking": False,
            "temperature": 0.2,
            "max_tokens": 8192,
            "max_turns": 20,
            "timeout_s": 360,
        },
    }
    (out_root / "freeze_manifest.json").write_text(json.dumps(freeze, ensure_ascii=False, indent=2), encoding="utf-8")

    diff_counts: dict[float, int] = {}
    subj_counts: dict[str, int] = {}
    for c in selected:
        diff_counts[c["difficulty"]] = diff_counts.get(c["difficulty"], 0) + 1
        subj_counts[c["subject_tag"]] = subj_counts.get(c["subject_tag"], 0) + 1
    print(f"Prepared {len(selected)} tasks ({len(episodes)} episodes) under {out_root}")
    print(f"Difficulty counts: {dict(sorted(diff_counts.items()))}")
    print(f"Subject balance:   {dict(sorted(subj_counts.items()))}")
    return manifest_index


# ============================================================================
# Unified 4-Framework Episode Execution (`run-one`)
# ============================================================================

def _canonical_brainbench_query(agent_input: dict[str, Any]) -> str:
    parts: list[str] = []
    if agent_input.get("data_path"):
        parts.append(f"Load the data file: {agent_input['data_path']}")
    if agent_input.get("label_path"):
        parts.append(f"Load the label file: {agent_input['label_path']}")
    parts.append(f"Instruction:\n{agent_input.get('instruction', '')}")
    return "\n\n".join(parts)


def _build_worker_prompt(case_spec: dict[str, Any]) -> str:
    agent_input = case_spec["agent_input"]
    instruction = str(agent_input.get("instruction", ""))
    if case_spec.get("file_exists"):
        filename = Path(str(agent_input.get("data_path", ""))).name
        return f"Load the data file: {filename} (already uploaded to this session)\n\nInstruction:\n{instruction}"
    return _canonical_brainbench_query(agent_input)


def _run_deepagents_bb(bridge: Any, sys_prompt: str, user_prompt: str, endpoint: str, model_id: str, max_turns: int) -> dict:
    from deepagents import create_deep_agent
    from deepagents.backends import FilesystemBackend
    from langchain.agents.middleware import ModelCallLimitMiddleware
    from langchain_core.tools import StructuredTool
    from langchain_openai import ChatOpenAI

    tools = []
    for d in bridge.definitions:
        nm = d["name"]
        alias = "eeg_read_file" if nm == "read_file" else nm
        tools.append(StructuredTool.from_function(
            func=bridge.function(nm), name=alias, description=d["description"],
            args_schema=d["input_schema"], infer_schema=False,
        ))
    fs_dir = bridge.run_dir / "filesystem"
    fs_dir.mkdir(exist_ok=True)
    shutil.copytree(REPO / "skills", fs_dir / "skills", dirs_exist_ok=True)
    llm = ChatOpenAI(
        model=model_id, api_key="local-pilot", base_url=endpoint,
        temperature=0.2, max_tokens=8192, timeout=150, max_retries=0,
    )
    agent = create_deep_agent(
        model=llm, tools=tools, system_prompt=sys_prompt,
        backend=FilesystemBackend(root_dir=fs_dir, virtual_mode=True),
        skills=["/skills/"],
        middleware=[ModelCallLimitMiddleware(run_limit=max_turns, exit_behavior="error")],
    )
    result = agent.invoke({"messages": [{"role": "user", "content": user_prompt}]}, config={"recursion_limit": 90})
    (bridge.run_dir / "messages.json").write_text(
        json.dumps([m.model_dump(mode="json") for m in result["messages"]], ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    content = result["messages"][-1].content
    if isinstance(content, list):
        content = "\n".join(str(x.get("text", x)) if isinstance(x, dict) else str(x) for x in content)
    return {"answer": str(content)}


def _run_codeact_bb(run_dir: Path, case_spec: dict[str, Any], endpoint: str, model_id: str, max_turns: int, timeout_s: int) -> dict:
    if str(BB_ROOT) not in sys.path:
        sys.path.insert(0, str(BB_ROOT))
    from brainbench.agent import build_agent_query
    from brainbench.codeact.process import run_codeact_case_isolated
    from brainbench.codeact.sandbox import CodeActSandboxConfig, create_run_root, prepare_case_context

    agent_input = dict(case_spec["agent_input"])
    config = CodeActSandboxConfig(
        image="efagent-codeact-cpu:pilot",
        runs_root=run_dir / "runs",
        memory_limit="8g",
        cpu_count=2,
        execution_timeout_sec=120,
        case_timeout_sec=timeout_s,
        max_iterations=max_turns,
        max_completion_tokens=8192,
        allowed_input_roots=((BB_ROOT / "data").resolve(),),
    )
    run_root = create_run_root(config)
    context, rewritten = prepare_case_context(
        config=config,
        run_root=run_root,
        workspace_root=BB_ROOT,
        instance_id=run_dir.name,
        agent_input=agent_input,
        allow_missing_data_path=not bool(case_spec.get("file_exists")),
    )
    runtime_dir = REMOTE / "ipc" / uuid.uuid4().hex[:8]
    runtime_dir.mkdir(parents=True)
    context = replace(context, runtime_dir=runtime_dir)
    try:
        answer, tokens = run_codeact_case_isolated(
            query=build_agent_query(rewritten),
            api_key="local-pilot",
            base_url=endpoint,
            llm_model=model_id,
            request_timeout_sec=150,
            run_context=context,
            sandbox_config=config,
        )
        return {"answer": answer, "tokens": tokens, "workspace": str(context.host_workspace)}
    finally:
        (run_dir / "audit.json").write_text(
            json.dumps(context.audit, ensure_ascii=False, indent=2, default=str), encoding="utf-8",
        )


def _run_efagent_bb(run_dir: Path, worker_url: str, case_spec: dict[str, Any], endpoint: str, model_id: str,
                    env_base: dict[str, str], gw_port: int, max_turns: int, timeout_s: int, ablation: str) -> dict:
    import requests
    from evals.bench_t01_t07 import _wait_health
    from evals.run import sse

    cfg = dict(env_base)
    timeout_mins = max(1, (timeout_s + 59) // 60)
    cfg.update(
        EEGAGENT_WORKER_URL=worker_url,
        EEGAGENT_ADDR=f"127.0.0.1:{gw_port}",
        EEGAGENT_LLM_BASE_URL=endpoint,
        EEGAGENT_LLM_API_KEY="local-pilot",
        EEGAGENT_LLM_MODEL=model_id,
        EEGAGENT_LLM_MAX_TOKENS="8192",
        EEGAGENT_MAX_TURNS=str(max_turns),
        EEGAGENT_RUN_TIMEOUT_MINUTES=str(timeout_mins),
        EEGAGENT_LLM_PROXY="direct",
    )
    if ablation and ablation != "default":
        cfg["EEGAGENT_ABLATION"] = ablation

    gw_bin = os.environ.get("PILOT_GATEWAY_BIN", str(DEFAULT_GW_BIN))
    gw_url = f"http://127.0.0.1:{gw_port}"
    prompt_text = _build_worker_prompt(case_spec)

    with (run_dir / "gateway.log").open("w", encoding="utf-8") as log:
        gw = subprocess.Popen([gw_bin], cwd=REPO / "gateway", env=cfg, stdout=log, stderr=subprocess.STDOUT)
        try:
            _wait_health(gw_url, gw, "gateway")
            ses = requests.post(f"{gw_url}/sessions", timeout=30).json()["session_id"]
            uploaded_manifests = []
            if case_spec.get("file_exists"):
                src_raw = (BB_ROOT / case_spec["data_path"]).resolve()
                staged = run_dir / "staged_inputs"
                staged.mkdir(exist_ok=True)
                dst = staged / src_raw.name
                shutil.copy2(src_raw, dst)
                with dst.open("rb") as fh:
                    up = requests.post(
                        f"{gw_url}/sessions/{ses}/attachments",
                        files={"file": (dst.name, fh)},
                        timeout=180,
                    )
                up.raise_for_status()
                uploaded_manifests.append(up.json()["manifest"])

            resp = requests.post(
                f"{gw_url}/sessions/{ses}/messages",
                json={"text": prompt_text, "mode": "readonly"},
                stream=True,
                timeout=timeout_s + 60,
            )
            resp.raise_for_status()
            events: list[dict[str, Any]] = []
            ans = ""
            run_errors: list[str] = []
            for ev in sse(resp):
                events.append(ev)
                if ev.get("type") == "message_delta":
                    ans += ev.get("text", "")
                elif ev.get("type") == "error":
                    run_errors.append(ev.get("text") or "Agent execution failed")
            (run_dir / "events.json").write_text(json.dumps(events, ensure_ascii=False, indent=2), encoding="utf-8")
            return {
                "answer": ans,
                "native_error": "; ".join(run_errors) if run_errors else None,
                "session": ses,
                "manifests": uploaded_manifests,
            }
        finally:
            gw.terminate()
            try:
                gw.wait(timeout=15)
            except subprocess.TimeoutExpired:
                gw.kill()
                gw.wait()


def run_one_episode(args: argparse.Namespace) -> None:
    from evals.bench_t01_t07 import WorkerBridge, _http, _run_camel, _wait_health

    vis_path = Path(args.out_root) / "cases_visible" / f"{args.case_key}.json"
    if not vis_path.is_file():
        raise FileNotFoundError(f"Visible case spec not found: {vis_path}")
    case_spec = json.loads(vis_path.read_text(encoding="utf-8"))
    run_name = f"{args.framework}__{args.case_key}"
    run_dir = Path(args.out_root) / "runs" / run_name
    if run_dir.exists() and (run_dir / "result.json").exists() and not args.overwrite:
        print(f"SKIP existing {run_name}", flush=True)
        return

    run_dir.mkdir(parents=True, exist_ok=True)
    storage = run_dir / "storage"
    storage.mkdir(exist_ok=True)

    env_base = {k: v for k, v in os.environ.items() if "API_KEY" not in k}
    env_base.update(
        CUDA_VISIBLE_DEVICES="",
        OMP_NUM_THREADS="2",
        OPENBLAS_NUM_THREADS="2",
        MKL_NUM_THREADS="2",
        MPLBACKEND="Agg",
        PYTHONDONTWRITEBYTECODE="1",
        TMPDIR=str(REMOTE / "envs/tmp"),
        EEGAGENT_STORAGE_DIR=str(storage),
        EEGAGENT_DATA_DIRS=str(run_dir),
        EEGAGENT_MODEL_REGISTRY=str(REPO / "configs/model_registry.yaml"),
        EEGAGENT_KNOWLEDGE_DIR=str(REPO / "knowledge"),
        EEGAGENT_SOURCE_ROOT=str(REPO),
    )

    endpoint = f"{args.proxy_base.rstrip('/')}/{run_name}/v1"
    worker_url = f"http://127.0.0.1:{args.worker_port}"
    started = time.monotonic()

    def _deadline(_sig, _frame):
        raise TimeoutError(f"Episode wall-clock budget exhausted ({args.timeout_s}s)")

    signal.signal(signal.SIGALRM, _deadline)
    signal.alarm(args.timeout_s)

    result: dict[str, Any] = {
        "run_name": run_name,
        "framework": args.framework,
        "case_key": args.case_key,
        "task_id": case_spec["task_id"],
        "difficulty": case_spec["difficulty"],
        "subject_tag": case_spec["subject_tag"],
        "endpoint": endpoint,
        "model": args.model,
        "ablation": args.ablation if args.framework == "efagent" else None,
        "status": "error",
    }

    if args.framework == "codeact":
        try:
            result.update(_run_codeact_bb(run_dir, case_spec, endpoint, args.model, args.max_turns, args.timeout_s))
            result["status"] = "completed"
        except Exception as exc:
            result["error"] = f"{type(exc).__name__}: {exc}"
            (run_dir / "error.txt").write_text(traceback.format_exc(), encoding="utf-8")
        finally:
            signal.alarm(0)
    else:
        ports_to_check = [args.worker_port] + ([args.gateway_port] if args.framework == "efagent" else [])
        _ensure_ports_free(ports_to_check, label=run_name)
        with (run_dir / "worker.log").open("w", encoding="utf-8") as wlog:
            worker = subprocess.Popen(
                [str(WORKER_PYTHON), "-m", "uvicorn", "eegagent.worker.app:app",
                 "--host", "127.0.0.1", "--port", str(args.worker_port)],
                cwd=REPO, env=env_base, stdout=wlog, stderr=subprocess.STDOUT,
            )
            try:
                _wait_health(worker_url, worker, "worker")
                if args.framework == "efagent":
                    result.update(_run_efagent_bb(
                        run_dir, worker_url, case_spec, endpoint, args.model,
                        env_base, args.gateway_port, args.max_turns, args.timeout_s, args.ablation,
                    ))
                else:
                    manifests = []
                    if case_spec.get("file_exists"):
                        src_raw = (BB_ROOT / case_spec["data_path"]).resolve()
                        staged = run_dir / "staged_inputs"
                        staged.mkdir(exist_ok=True)
                        dst = staged / src_raw.name
                        shutil.copy2(src_raw, dst)
                        reg = _http(worker_url + "/tools/register_upload", {"args": {"path": str(dst)}})
                        if reg.get("manifest"):
                            manifests.append(reg["manifest"])
                    (run_dir / "input_manifests.json").write_text(
                        json.dumps(manifests, ensure_ascii=False, indent=2), encoding="utf-8",
                    )
                    bridge = WorkerBridge(worker_url, run_dir, manifests=manifests)
                    sys_prompt = bridge.system_prompt(manifests)
                    user_prompt = _build_worker_prompt(case_spec)
                    (run_dir / "system_prompt.txt").write_text(sys_prompt, encoding="utf-8")
                    (run_dir / "user_prompt.txt").write_text(user_prompt, encoding="utf-8")
                    if args.framework == "deepagents":
                        result.update(_run_deepagents_bb(bridge, sys_prompt, user_prompt, endpoint, args.model, args.max_turns))
                    else:
                        result.update(_run_camel(bridge, sys_prompt, user_prompt, endpoint, args.model, args.max_turns))
                result["status"] = "error" if result.get("native_error") else "completed"
            except Exception as exc:
                result["error"] = f"{type(exc).__name__}: {exc}"
                (run_dir / "error.txt").write_text(traceback.format_exc(), encoding="utf-8")
            finally:
                signal.alarm(0)
                worker.terminate()
                try:
                    worker.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    worker.kill()
                    worker.wait()

    result["seconds"] = round(time.monotonic() - started, 2)
    (run_dir / "result.json").write_text(json.dumps(result, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print(f"DONE {run_name} status={result['status']} sec={result['seconds']}", flush=True)


# ============================================================================
# Subcommand: run-all
# ============================================================================

def _inspect_proxy_run(out_root: Path, run_name: str) -> tuple[int, list[int]]:
    pdir = out_root / "proxy" / run_name
    if not pdir.is_dir():
        return 0, []
    metas = sorted(pdir.glob("*.meta.json"))
    statuses: list[int] = []
    for mp in metas:
        try:
            statuses.append(int(json.loads(mp.read_text(encoding="utf-8")).get("http_status", 0)))
        except Exception:
            statuses.append(0)
    return len(metas), statuses


def run_all_episodes(args: argparse.Namespace) -> None:
    out_root = Path(args.out_root)
    order_doc = json.loads((out_root / "execution_order.json").read_text(encoding="utf-8"))
    episodes = list(order_doc["episodes"])

    if args.case_keys:
        allow_keys = set(args.case_keys)
        episodes = [ep for ep in episodes if ep["case_key"] in allow_keys]
    if args.frameworks:
        allow_fws = set(args.frameworks)
        episodes = [ep for ep in episodes if ep["framework"] in allow_fws]

    proxy_proc = None
    proxy_url = f"http://127.0.0.1:{args.proxy_port}"
    env = dict(os.environ)
    env.update(_load_env_file(DASHSCOPE_ENV))

    try:
        if not args.external_proxy:
            _ensure_ports_free([args.proxy_port], label="pilot_proxy")
            proxy_log = (out_root / "pilot_proxy.log").open("a", encoding="utf-8")
            proxy_cmd = [
                str(WORKER_PYTHON),
                str(REPO / "evals/pilot_proxy.py"),
                "--root", str(out_root / "proxy"),
                "--port", str(args.proxy_port),
                "--upstream-url", env.get("PILOT_UPSTREAM_URL", "https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions"),
                "--model", args.model,
                "--pace-seconds", str(args.pace_seconds),
                "--max-requests", str(args.max_requests),
            ]
            proxy_proc = subprocess.Popen(proxy_cmd, cwd=REPO, env=env, stdout=proxy_log, stderr=subprocess.STDOUT)
            for _ in range(40):
                if proxy_proc.poll() is not None:
                    raise RuntimeError(f"pilot_proxy exited early with code {proxy_proc.returncode}")
                if _is_port_open(args.proxy_port):
                    break
                time.sleep(0.25)
            else:
                raise TimeoutError(f"pilot_proxy failed to bind port {args.proxy_port}")

        consec_http_err = 0
        total = len(episodes)
        for idx, ep in enumerate(episodes, 1):
            fw = ep["framework"]
            ck = ep["case_key"]
            run_name = f"{fw}__{ck}"
            res_p = out_root / "runs" / run_name / "result.json"
            if res_p.is_file() and not args.overwrite:
                print(f"[{idx}/{total}] SKIP {run_name}", flush=True)
                continue

            _ensure_ports_free([args.worker_port, args.gateway_port], label=f"before {run_name}")
            py_bin = CAMEL_PYTHON if fw == "camel" else WORKER_PYTHON
            cmd = [
                str(py_bin), str(Path(__file__).resolve()), "run-one",
                "--framework", fw,
                "--case-key", ck,
                "--out-root", str(out_root),
                "--proxy-base", proxy_url,
                "--model", args.model,
                "--worker-port", str(args.worker_port),
                "--gateway-port", str(args.gateway_port),
                "--max-turns", str(args.max_turns),
                "--timeout-s", str(args.timeout_s),
                "--ablation", args.ablation,
            ]
            if args.overwrite:
                cmd.append("--overwrite")
            print(f"[{idx}/{total}] RUN {run_name} ...", flush=True)
            proc = subprocess.run(cmd, cwd=REPO, env=env)
            if proc.returncode != 0:
                raise RuntimeError(f"run-one subprocess exited {proc.returncode} on {run_name}")

            n_req, statuses = _inspect_proxy_run(out_root, run_name)
            if n_req == 0:
                raise RuntimeError(f"FAIL-FAST: zero proxy requests recorded for {run_name}")
            bad_statuses = [s for s in statuses if s in (401, 402, 403, 429) or s >= 500 or s == 0]
            if bad_statuses and len(bad_statuses) == len(statuses):
                consec_http_err += 1
                if consec_http_err >= 3:
                    raise RuntimeError(f"FAIL-FAST: 3 consecutive episodes failed all upstream requests ({bad_statuses})")
            else:
                consec_http_err = 0

            _ensure_ports_free([args.worker_port, args.gateway_port], label=f"after {run_name}")
    finally:
        if proxy_proc is not None:
            proxy_proc.terminate()
            try:
                proxy_proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proxy_proc.kill()
                proxy_proc.wait()


# ============================================================================
# Subcommand: score (Official BrainBench scoring + deepseek-v4-pro Parser/Judge)
# ============================================================================

def _dashscope_json_call(api_key: str, url: str, model: str, system_prompt: str, user_text: str, max_tokens: int = 1024) -> tuple[dict[str, Any], int]:
    payload = {
        "model": model,
        "temperature": 0.0,
        "enable_thinking": False,
        "max_tokens": max_tokens,
        "response_format": {"type": "json_object"},
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_text},
        ],
    }
    last_err: Exception | None = None
    for attempt in range(3):
        try:
            req = urllib.request.Request(
                url,
                data=json.dumps(payload).encode("utf-8"),
                headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=120) as resp:
                body = json.loads(resp.read().decode("utf-8"))
            txt = str(body["choices"][0]["message"]["content"])
            tokens = int((body.get("usage") or {}).get("total_tokens") or 0)
            m = re.search(r"(\{.*\})", txt, flags=re.DOTALL)
            return json.loads(m.group(1) if m else txt), tokens
        except Exception as exc:
            last_err = exc
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"Judge/Parser call failed after 3 attempts: {last_err}")


def _paired_task_bootstrap(rows_a: list[dict], rows_b: list[dict], key: str = "score_pct", n_boot: int = 10000, seed: int = 20261205) -> dict | None:
    ma = {r["case_key"]: float(r[key]) for r in rows_a}
    mb = {r["case_key"]: float(r[key]) for r in rows_b}
    shared = sorted(set(ma) & set(mb))
    n = len(shared)
    if n < 2:
        return None
    deltas = [ma[k] - mb[k] for k in shared]
    obs = sum(deltas) / n
    rng = random.Random(seed)
    boots: list[float] = []
    le0 = 0
    ge0 = 0
    for _ in range(n_boot):
        s = sum(deltas[rng.randrange(n)] for _ in range(n)) / n
        boots.append(s)
        if s <= 0.0:
            le0 += 1
        if s >= 0.0:
            ge0 += 1
    boots.sort()
    p_two = min(1.0, 2.0 * (min(le0, ge0) + 1) / (n_boot + 1))
    return {
        "n_tasks": n,
        "delta": round(obs, 2),
        "ci95_lo": round(boots[int(0.025 * (n_boot - 1))], 2),
        "ci95_hi": round(boots[int(0.975 * (n_boot - 1))], 2),
        "p_raw": round(p_two, 4),
    }


def score_all(args: argparse.Namespace) -> None:
    if str(BB_ROOT) not in sys.path:
        sys.path.insert(0, str(BB_ROOT))
    from brainbench.scoring import ScoreContext, score_metric
    from evals.bench_t01_t07 import _apply_holm, _extract_trace_stats, _parse_proxy_usage, _percentile

    out_root = Path(args.out_root)
    sel_doc = json.loads((out_root / "selected_cases.json").read_text(encoding="utf-8"))
    case_map = {c["case_key"]: c for c in sel_doc["selected_cases"]}

    env_map = _load_env_file(DASHSCOPE_ENV)
    api_key = os.environ.get("EEGAGENT_LLM_API_KEY") or env_map.get("EEGAGENT_LLM_API_KEY") or ""
    upstream_url = os.environ.get("PILOT_UPSTREAM_URL") or env_map.get("PILOT_UPSTREAM_URL") or "https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions"
    if not api_key:
        raise RuntimeError("Missing EEGAGENT_LLM_API_KEY for Parser & Semantic Judge")

    proxy_stats = _parse_proxy_usage(out_root / "proxy")
    scored_runs: list[dict[str, Any]] = []
    metric_rows: list[dict[str, Any]] = []

    res_paths = sorted((out_root / "runs").glob("*/result.json"))
    for idx, res_p in enumerate(res_paths, 1):
        run_dir = res_p.parent
        res = json.loads(res_p.read_text(encoding="utf-8"))
        ck = res.get("case_key")
        if ck not in case_map:
            continue
        cinfo = case_map[ck]
        src_path = Path(cinfo["source_json"])
        if _sha256_file(src_path) != cinfo["source_sha256"]:
            raise RuntimeError(f"Source JSON SHA-256 mismatch for {ck}")
        official_doc = json.loads(src_path.read_text(encoding="utf-8"))
        eval_cfg = official_doc["eval_config"]
        diff = float(cinfo["difficulty"])
        answer = (res.get("answer") or "").strip()

        parser_cache_p = run_dir / "parser_output.json"
        judge_cache_p = run_dir / "judge_outputs.json"

        parser_out: dict[str, Any] = {}
        judge_cache: dict[str, Any] = json.loads(judge_cache_p.read_text(encoding="utf-8")) if judge_cache_p.is_file() else {}
        parser_tokens = 0
        judge_tokens = 0

        if answer:
            if parser_cache_p.is_file() and not args.rejudge:
                cached = json.loads(parser_cache_p.read_text(encoding="utf-8"))
                parser_out = cached.get("parsed", cached) if isinstance(cached, dict) else {}
            else:
                parser_prompt = str(eval_cfg.get("parser_prompt", ""))
                if parser_prompt.strip():
                    print(f"[score {idx}/{len(res_paths)}] Parsing {res['run_name']} ...", flush=True)
                    parser_out, parser_tokens = _dashscope_json_call(api_key, upstream_url, JUDGE_MODEL, parser_prompt, answer, max_tokens=1024)
                    parser_cache_p.write_text(
                        json.dumps({"judge_model": JUDGE_MODEL, "parsed": parser_out, "tokens": parser_tokens}, ensure_ascii=False, indent=2),
                        encoding="utf-8",
                    )

        metrics_cfg = eval_cfg.get("metrics", [])
        max_w = sum(float(m.get("weight", 0.0) or 0.0) for m in metrics_cfg) or 100.0
        total_w = 0.0
        metric_details: dict[str, Any] = {}

        if answer:
            for m in metrics_cfg:
                mid = str(m.get("metric_id", "metric"))
                mtype = str(m.get("type", ""))
                weight = float(m.get("weight", 0.0) or 0.0)

                def _sem_judge(text: str, prompt: str, _mid: str = mid) -> dict[str, Any]:
                    nonlocal judge_tokens
                    if _mid in judge_cache and not args.rejudge:
                        return judge_cache[_mid]
                    print(f"[score {idx}/{len(res_paths)}] Semantic judging {res['run_name']} ({_mid}) ...", flush=True)
                    out_j, tok = _dashscope_json_call(api_key, upstream_url, JUDGE_MODEL, prompt, text, max_tokens=512)
                    judge_tokens += tok
                    judge_cache[_mid] = out_j
                    judge_cache_p.write_text(json.dumps(judge_cache, ensure_ascii=False, indent=2), encoding="utf-8")
                    return out_j

                ctx = ScoreContext(workspace_root=run_dir, artifact_root=run_dir, strict_artifact_paths=False, semantic_judge=_sem_judge)
                sr_obj = score_metric(parser_out, answer, m, ctx)
                total_w += sr_obj.weighted_score
                metric_details[mid] = {**sr_obj.as_dict(), "type": mtype, "weight": weight}
                metric_rows.append({
                    "run_name": res["run_name"],
                    "framework": res["framework"],
                    "case_key": ck,
                    "task_id": cinfo["task_id"],
                    "difficulty": diff,
                    "metric_id": mid,
                    "metric_type": mtype,
                    "weight": weight,
                    "raw_score": round(sr_obj.raw_score, 4),
                    "weighted_score": round(sr_obj.weighted_score, 4),
                    "error": sr_obj.error or "",
                })
        else:
            for m in metrics_cfg:
                mid = str(m.get("metric_id", "metric"))
                mtype = str(m.get("type", ""))
                weight = float(m.get("weight", 0.0) or 0.0)
                metric_details[mid] = {"raw_score": 0.0, "weighted_score": 0.0, "type": mtype, "weight": weight, "error": "empty_answer"}
                metric_rows.append({
                    "run_name": res["run_name"],
                    "framework": res["framework"],
                    "case_key": ck,
                    "task_id": cinfo["task_id"],
                    "difficulty": diff,
                    "metric_id": mid,
                    "metric_type": mtype,
                    "weight": weight,
                    "raw_score": 0.0,
                    "weighted_score": 0.0,
                    "error": "empty_answer",
                })

        score_pct = round(100.0 * total_w / max_w, 2)
        pstat = proxy_stats.get(res["run_name"], {
            "requests": 0, "prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0,
            "cached_tokens": 0, "http_errors": 0, "http_infra_errors": 0,
            "upstream_seconds": 0.0, "admission_wait_seconds": 0.0,
        })
        tstat = _extract_trace_stats(run_dir, res["framework"])
        err_text = str(res.get("error") or res.get("native_error") or "")
        err_low = err_text.lower()
        ca_term = str(tstat.get("codeact_termination") or "").lower()
        infra_err = 1 if (
            pstat["http_infra_errors"] > 0
            or ca_term in ("api_timeout", "api_connection_error", "api_rate_limit", "api_server_error", "api_infrastructure_error", "kernel_error")
            or any(k in err_low for k in ("docker", "connection refused", "read timed out", "connection timed out", "502", "503", "429", "worker startup", "gateway exited early"))
        ) else 0

        scored_runs.append({
            "run_name": res["run_name"],
            "framework": res["framework"],
            "case_key": ck,
            "task_id": cinfo["task_id"],
            "difficulty": diff,
            "is_safety_trap": cinfo["is_safety_trap"],
            "subject_tag": cinfo["subject_tag"],
            "status": res.get("status"),
            "error": err_text or None,
            "score_pct": score_pct,
            "perfect": 1 if score_pct >= 99.9 else 0,
            "seconds": res.get("seconds"),
            "infra_error": infra_err,
            "parser_tokens": parser_tokens,
            "judge_tokens": judge_tokens,
            "metrics": metric_details,
            **pstat,
            **tstat,
        })

    fws = [fw for fw in FRAMEWORKS if any(r["framework"] == fw for r in scored_runs)]
    summary_by_fw: dict[str, Any] = {}
    for fw in fws:
        rows = [r for r in scored_runs if r["framework"] == fw]
        n = len(rows)
        sum_w = sum(r["difficulty"] for r in rows) or 1.0
        s_fa = round(sum(r["difficulty"] * r["score_pct"] for r in rows) / sum_w, 2)
        unweighted = round(sum(r["score_pct"] for r in rows) / n, 2)

        def _diff_mean(d_val: float) -> float | None:
            sub = [r["score_pct"] for r in rows if abs(r["difficulty"] - d_val) < 1e-6]
            return round(sum(sub) / len(sub), 2) if sub else None

        by_unit: dict[str, Any] = {}
        fw_mrows = [mr for mr in metric_rows if mr["framework"] == fw]
        for mt in sorted({mr["metric_type"] for mr in fw_mrows}):
            sub = [mr for mr in fw_mrows if mr["metric_type"] == mt]
            by_unit[mt] = {
                "count": len(sub),
                "mean_pct": round(100.0 * sum(mr["raw_score"] for mr in sub) / len(sub), 2),
            }

        safety_rows = [r for r in rows if r["is_safety_trap"]]
        secs = [float(r["seconds"]) for r in rows if r["seconds"] is not None]
        pt_sum = sum(r["prompt_tokens"] for r in rows)
        ct_sum = sum(r["completion_tokens"] for r in rows)

        summary_by_fw[fw] = {
            "n": n,
            "completed": sum(1 for r in rows if r["status"] == "completed"),
            "perfect_count": sum(r["perfect"] for r in rows),
            "S_FA_weighted": s_fa,
            "unweighted_mean": unweighted,
            "easy_d1_0": _diff_mean(1.0),
            "medium_d1_5": _diff_mean(1.5),
            "hard_d2_0": _diff_mean(2.0),
            "safety_traps_FA20_24": round(sum(r["score_pct"] for r in safety_rows) / len(safety_rows), 2) if safety_rows else None,
            "safety_perfect_count": sum(r["perfect"] for r in safety_rows),
            "safety_total": len(safety_rows),
            "by_validation_unit": by_unit,
            "infra_error_runs": sum(r["infra_error"] for r in rows),
            "requests": sum(r["requests"] for r in rows),
            "mean_requests": round(sum(r["requests"] for r in rows) / n, 2),
            "prompt_tokens": pt_sum,
            "completion_tokens": ct_sum,
            "total_tokens": sum(r["total_tokens"] for r in rows),
            "p50_seconds": _percentile(secs, 50),
            "p90_seconds": _percentile(secs, 90),
            "total_seconds": round(sum(secs), 1),
            "tool_calls_total": sum(r["tool_calls"] for r in rows),
            "tool_errors_total": sum(r["tool_errors"] for r in rows),
            "stop_hook_reflections_total": sum(r["stop_hook_reflections"] for r in rows),
            "by_task": {r["task_id"]: r["score_pct"] for r in sorted(rows, key=lambda x: x["task_id"])},
        }

    # Add BrainBench DAI vs CodeAct: DAI = (G_H - G_E) / 2
    if "codeact" in summary_by_fw:
        ca_e = summary_by_fw["codeact"]["easy_d1_0"]
        ca_h = summary_by_fw["codeact"]["hard_d2_0"]
        for fw, s in summary_by_fw.items():
            if fw != "codeact" and ca_e is not None and ca_h is not None and s["easy_d1_0"] is not None and s["hard_d2_0"] is not None:
                s["DAI_vs_codeact"] = round(((s["hard_d2_0"] - ca_h) - (s["easy_d1_0"] - ca_e)) / 2.0, 2)

    paired: dict[str, Any] = {}
    if "efagent" in fws and len(fws) >= 2:
        ef_rows = [r for r in scored_runs if r["framework"] == "efagent"]
        raw_p: dict[str, float] = {}
        for base_fw in fws:
            if base_fw == "efagent":
                continue
            b_rows = [r for r in scored_runs if r["framework"] == base_fw]
            res_b = _paired_task_bootstrap(ef_rows, b_rows, key="score_pct")
            paired[f"efagent_vs_{base_fw}"] = res_b
            if res_b is not None:
                raw_p[base_fw] = res_b["p_raw"]
        if raw_p:
            adj = _apply_holm(raw_p)
            for base_fw, padj in adj.items():
                paired[f"efagent_vs_{base_fw}"]["p_holm"] = padj

    summary_doc = {
        "benchmark": sel_doc["benchmark"],
        "judge_model": JUDGE_MODEL,
        "summary": summary_by_fw,
        "paired_comparisons": paired,
        "runs": scored_runs,
    }
    (out_root / "summary.json").write_text(json.dumps(summary_doc, ensure_ascii=False, indent=2), encoding="utf-8")

    with (out_root / "metrics_runs.csv").open("w", encoding="utf-8", newline="") as fh:
        cols = ["run_name", "framework", "case_key", "task_id", "difficulty", "is_safety_trap", "subject_tag",
                "status", "score_pct", "perfect", "seconds", "infra_error", "requests", "prompt_tokens",
                "completion_tokens", "tool_calls", "tool_errors", "stop_hook_reflections", "codeact_termination", "error"]
        w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in scored_runs:
            w.writerow(r)

    with (out_root / "metrics_metrics.csv").open("w", encoding="utf-8", newline="") as fh:
        cols = ["run_name", "framework", "case_key", "task_id", "difficulty", "metric_id", "metric_type",
                "weight", "raw_score", "weighted_score", "error"]
        w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for mr in metric_rows:
            w.writerow(mr)

    print("\n=== BrainBench Foundational Analysis (Open MentalArithmetic) — Official Weighted Score ===")
    print("| Framework | N (Comp) | S_FA (Weighted) | Unweighted | Easy (1.0) | Medium (1.5) | Hard (2.0) | DAI vs CA | Safety (FA20-24) | Perfect | InfraErr |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for fw, s in summary_by_fw.items():
        dai = f"{s.get('DAI_vs_codeact', 0.0):+.2f}" if "DAI_vs_codeact" in s else "-"
        print(
            f"| {fw} | {s['n']} ({s['completed']}) | {s['S_FA_weighted']:.2f} | {s['unweighted_mean']:.2f} | "
            f"{s['easy_d1_0']} | {s['medium_d1_5']} | {s['hard_d2_0']} | {dai} | "
            f"{s['safety_traps_FA20_24']} ({s['safety_perfect_count']}/{s['safety_total']}) | {s['perfect_count']}/{s['n']} | {s['infra_error_runs']} |"
        )
    print("\n=== By BrainBench Validation Unit (Unweighted Mean %) ===")
    all_units = sorted({u for s in summary_by_fw.values() for u in s["by_validation_unit"]})
    print("| Framework | " + " | ".join(all_units) + " |")
    print("|---|" + "|".join(["---:"] * len(all_units)) + "|")
    for fw, s in summary_by_fw.items():
        cells = [f"{s['by_validation_unit'][u]['mean_pct']:.1f}" if u in s["by_validation_unit"] else "-" for u in all_units]
        print(f"| {fw} | " + " | ".join(cells) + " |")
    if paired:
        print("\n=== Paired Task Bootstrap (EFAgent vs Baselines, 10k resamples, Holm) ===")
        for k, v in paired.items():
            if v:
                print(f"  {k}: Δ={v['delta']:+.2f} [{v['ci95_lo']:+.2f}, {v['ci95_hi']:+.2f}] p_raw={v['p_raw']} p_holm={v.get('p_holm')}")


def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_prep = sub.add_parser("prepare")
    p_prep.add_argument("--out-root", type=Path, required=True)
    p_prep.add_argument("--seed", type=int, default=20261205)

    p_run = sub.add_parser("run-one")
    p_run.add_argument("--framework", choices=FRAMEWORKS, required=True)
    p_run.add_argument("--case-key", required=True)
    p_run.add_argument("--out-root", type=Path, required=True)
    p_run.add_argument("--proxy-base", default="http://127.0.0.1:18218")
    p_run.add_argument("--model", default="qwen4-35b-a3b")
    p_run.add_argument("--worker-port", type=int, default=18138)
    p_run.add_argument("--gateway-port", type=int, default=18103)
    p_run.add_argument("--max-turns", type=int, default=20)
    p_run.add_argument("--timeout-s", type=int, default=360)
    p_run.add_argument("--ablation", default="lean_harness")
    p_run.add_argument("--overwrite", action="store_true")

    p_all = sub.add_parser("run-all")
    p_all.add_argument("--out-root", type=Path, required=True)
    p_all.add_argument("--model", default="qwen4-35b-a3b")
    p_all.add_argument("--proxy-port", type=int, default=18218)
    p_all.add_argument("--worker-port", type=int, default=18138)
    p_all.add_argument("--gateway-port", type=int, default=18103)
    p_all.add_argument("--pace-seconds", type=float, default=0.3)
    p_all.add_argument("--max-requests", type=int, default=25)
    p_all.add_argument("--max-turns", type=int, default=20)
    p_all.add_argument("--timeout-s", type=int, default=360)
    p_all.add_argument("--ablation", default="lean_harness")
    p_all.add_argument("--case-keys", nargs="*", default=None)
    p_all.add_argument("--frameworks", nargs="*", default=None)
    p_all.add_argument("--external-proxy", action="store_true")
    p_all.add_argument("--overwrite", action="store_true")

    p_score = sub.add_parser("score")
    p_score.add_argument("--out-root", type=Path, required=True)
    p_score.add_argument("--rejudge", action="store_true")

    args = parser.parse_args()
    if args.cmd == "prepare":
        prepare_cases(args.out_root, args.seed)
    elif args.cmd == "run-one":
        run_one_episode(args)
    elif args.cmd == "run-all":
        run_all_episodes(args)
    else:
        score_all(args)


if __name__ == "__main__":
    main()
