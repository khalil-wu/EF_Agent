"""Official EEGAgentBench (T1-T6, 1,072 scenarios) head-to-head benchmark runner.

Compares two frameworks under identical model & decoding conditions via local pilot_proxy:
  1. efagent      - Frozen EFAgent Gateway (v21) + Worker + Knowledge Base
  2. native_react - Official EEGAgentBenchmark 10-tool text ReAct runner (`run_scenario`)

Scientific rigor & fairness guarantees:
  - Strict anti-leakage: `gold_private` / answer_keys are never exposed to either agent;
    uploaded files for EFAgent are renamed to anonymous official `record_id + ext`
    (e.g. `EPOCH_00001.npy`, `EEG_0002.txt`), eliminating filename label leakage
    (`edn_clean_*`, `Z002`, `S001`, etc.); `EEGAGENT_DATA_DIRS` points to an empty dir.
  - Identical clinical instructions, whitelisted metadata, output schema, model,
    `enable_thinking=False`, `temperature=0.2`, `max_tokens=8192`, `max_turns`, and timeout.
  - Official corpus-level scoring via `eeg_agent_bench.reporting.official.aggregate_task`
    and `aggregate_benchmark` (`"official": true` on complete 1,072-scenario runs).

Subcommands:
  run-smoke       Run official 12-scenario smoke set (`benchmark/smoke/`, 24 episodes).
  run-all         Run full official benchmark (`benchmark/scenarios/`, up to 2,144 episodes).
  run-native-one  Internal worker subprocess for isolated `native_react` episode execution.
  score           Export official `runs.jsonl`, invoke `reporting.official`, and merge proxy stats.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import csv
import hashlib
import json
import os
import queue
import re
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
import traceback
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

REMOTE = Path("/hdd3_data/wjw_trail")
EAB_ROOT = REMOTE / "baselines/EEGAgentBenchmark"
WORKER_PYTHON = REMOTE / "envs/efbench/bin/python"
DASHSCOPE_ENV = REMOTE / "envs/dashscope.env"
DEFAULT_GW_BIN = REPO / "storage/bin/gateway-linux-harness-v21"

TASKS = ("T1", "T2", "T3", "T4", "T5", "T6")
FRAMEWORKS = ("efagent", "native_react")

# Symmetric per-task budgets shared identically by efagent and native_react.
TASK_BUDGETS: dict[str, dict[str, int]] = {
    "T1": {"max_turns": 6, "timeout_s": 180, "max_tool_calls": 0},
    "T2": {"max_turns": 20, "timeout_s": 240, "max_tool_calls": 999},
    "T3": {"max_turns": 25, "timeout_s": 300, "max_tool_calls": 999},
    "T4": {"max_turns": 25, "timeout_s": 300, "max_tool_calls": 999},
    "T5": {"max_turns": 40, "timeout_s": 480, "max_tool_calls": 999},
    "T6": {"max_turns": 40, "timeout_s": 480, "max_tool_calls": 999},
}

RAW_SR_EXTS = frozenset({".npy", ".txt", ".csv", ".tsv"})

_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*\n?(.*?)\n?\s*```", re.DOTALL | re.IGNORECASE)
_SAFE_ID_RE = re.compile(r"[^A-Za-z0-9_-]+")


# ============================================================================
# Shared utilities
# ============================================================================

def _ensure_eab_importable() -> None:
    if str(EAB_ROOT) not in sys.path:
        sys.path.insert(0, str(EAB_ROOT))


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


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}.{threading.get_ident()}")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    os.replace(tmp, path)


def _safe_id(text: str) -> str:
    cleaned = _SAFE_ID_RE.sub("_", text).strip("_") or "item"
    if cleaned != text:
        suffix = hashlib.sha1(text.encode("utf-8")).hexdigest()[:6]
        return f"{cleaned}_{suffix}"
    return cleaned


def _safe_run_id(framework: str, task_id: str, scenario_id: str) -> str:
    # Guaranteed alphanumeric + underscore/hyphen for pilot_proxy validation.
    return f"{framework}__{task_id}__{_safe_id(scenario_id)}"


def _is_port_open(port: int, host: str = "127.0.0.1") -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(0.5)
        return s.connect_ex((host, port)) == 0


def _ensure_ports_free(ports: list[int], label: str = "episode") -> None:
    busy = [p for p in ports if _is_port_open(p)]
    if busy:
        raise RuntimeError(f"Port guard triggered before {label}: port(s) {busy} already listening")


def _wait_health(url: str, proc: subprocess.Popen, name: str, timeout_s: float = 60.0) -> None:
    import requests

    deadline = time.monotonic() + timeout_s
    last_err = ""
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"{name} exited prematurely with code {proc.returncode}")
        try:
            r = requests.get(f"{url}/health", timeout=2.0)
            if r.status_code == 200:
                return
            last_err = f"HTTP {r.status_code}"
        except Exception as exc:
            last_err = str(exc)
        time.sleep(0.2)
    raise TimeoutError(f"{name} failed to pass /health within {timeout_s}s ({last_err})")


def _resolve_benchmark_dirs(smoke: bool) -> tuple[Path, Path, Path]:
    base = EAB_ROOT / ("benchmark/smoke" if smoke else "benchmark")
    return base / "scenarios", base / "answer_keys", base / "runtime"


def _load_task_scenarios(task_id: str, smoke: bool, include_answer_keys: bool = True) -> list[Any]:
    _ensure_eab_importable()
    from eeg_agent_bench.core.scenario import load_scenarios

    scen_dir, key_dir, rt_dir = _resolve_benchmark_dirs(smoke)
    scen_path = scen_dir / f"{task_id}.jsonl"
    key_path = (key_dir / f"{task_id}.jsonl") if include_answer_keys else None
    rt_path = rt_dir / f"{task_id}.jsonl"
    return load_scenarios(
        scen_path,
        answer_key_path=key_path if (key_path and key_path.exists()) else None,
        runtime_manifest_path=rt_path if rt_path.exists() else None,
        data_root=EAB_ROOT,
    )


def _strip_gold_from_scenario(scenario: Any) -> Any:
    """Return a shallow copy of Scenario with gold_private cleared for black-box execution."""
    import copy

    sc = copy.deepcopy(scenario)
    sc.gold_private = {}
    return sc


# ============================================================================
# Prompt Construction & Final-Answer Extraction for EFAgent
# ============================================================================

_EFAGENT_TOOL_OVERVIEW = (
    "## Tools & Execution\n"
    "You have access to your native EEG analysis tools (and Python sandbox if needed) "
    "to inspect and quantitatively analyze the EEG recording attached to this session.\n"
    "- Invoke your native tools directly via function calling; never print tool invocations as plain text.\n"
    "- Ground every clinical decision in real computed signal measurements from your tools.\n"
    "- When your analysis is complete, present your final answer with the exact "
    "`final_answer` JSON block specified below."
)


def _adapt_system_template_for_efagent(template: str) -> str:
    """Keep 100% of official clinical instructions & final_answer schema; remove only text tool_call syntax."""
    text = template.format(tool_overview=_EFAGENT_TOOL_OVERVIEW)
    # Remove the `## Data Access ... When you are ready to` text tool-call block while preserving
    # the `When you are ready to ... {"action": "final_answer", ...}` instructions verbatim.
    text = re.sub(
        r"## Data Access\b.*?(?=When you are ready to\b)",
        "## Final Answer Format\n",
        text,
        flags=re.DOTALL,
    )
    # Fallback if a template had `## Action Format` without `## Data Access`.
    text = re.sub(
        r"## Action Format\s+When you want to call a tool.*?(?=When you are ready to\b)",
        "## Final Answer Format\n",
        text,
        flags=re.DOTALL,
    )
    return text.strip()


def _build_efagent_prompt(task_id: str, bundle: Any, scenario: Any, uploaded_map: dict[str, str]) -> str:
    """Assemble EFAgent's user prompt with 100% parity to official system + user messages."""
    task = bundle.task
    if task_id == "T1":
        msgs = task.build_messages(scenario, [])
        sys_part = msgs[0]["content"].strip()
        usr_part = msgs[1]["content"].strip()
        return (
            f"{sys_part}\n\n---\n\n{usr_part}\n\n"
            "IMPORTANT: Do NOT call any tools for this exam question. "
            "Answer directly using your clinical EEG knowledge and end with the exact JSON block."
        )

    sys_part = _adapt_system_template_for_efagent(task.system_prompt_template)
    usr_part = task._build_user_prompt(scenario)
    for rec_id, anon_name in uploaded_map.items():
        usr_part = usr_part.replace(
            f"- **Record ID**: `{rec_id}`",
            f"- **Record ID**: `{rec_id}` (uploaded to this session as `{anon_name}`)",
        )
    return f"{sys_part}\n\n---\n\n{usr_part}"


def _iter_json_dicts(text: str) -> list[dict[str, Any]]:
    """Extract all parseable JSON dict objects from fenced blocks and balanced braces."""
    candidates: list[dict[str, Any]] = []
    if not text:
        return candidates

    # 1. Markdown ```json ... ``` blocks
    for m in _JSON_FENCE_RE.finditer(text):
        raw = m.group(1).strip()
        try:
            obj = json.loads(raw)
            if isinstance(obj, dict):
                candidates.append(obj)
        except (json.JSONDecodeError, TypeError):
            pass

    # 2. Balanced top-level { ... } objects in text (handles JSON inside prose)
    n = len(text)
    i = 0
    while i < n:
        if text[i] == "{":
            depth = 0
            in_str = False
            escape = False
            for j in range(i, n):
                ch = text[j]
                if in_str:
                    if escape:
                        escape = False
                    elif ch == "\\":
                        escape = True
                    elif ch == '"':
                        in_str = False
                    continue
                if ch == '"':
                    in_str = True
                elif ch == "{":
                    depth += 1
                elif ch == "}":
                    depth -= 1
                    if depth == 0:
                        snippet = text[i : j + 1]
                        try:
                            obj = json.loads(snippet)
                            if isinstance(obj, dict):
                                candidates.append(obj)
                        except (json.JSONDecodeError, TypeError):
                            pass
                        i = j
                        break
        i += 1
    return candidates


def _extract_final_answer_dict(text: str, task_id: str) -> dict[str, Any] | None:
    """Select the final answer dict from free-form text (preferring the last matching block)."""
    dicts = _iter_json_dicts(text)
    if not dicts:
        return None

    key_hints: dict[str, tuple[str, ...]] = {
        "T1": ("answer",),
        "T2": ("classification", "label"),
        "T3": ("classification", "label"),
        "T4": ("classification", "label"),
        "T5": ("seizure_events",),
        "T6": ("hypnogram_rle",),
    }
    expected_keys = key_hints.get(task_id, ())

    # Prefer the LAST dict explicitly marked action == "final_answer" with relevant key
    for d in reversed(dicts):
        if d.get("action") == "final_answer" and any(k in d for k in expected_keys):
            return d
    # Next: LAST dict marked action == "final_answer"
    for d in reversed(dicts):
        if d.get("action") == "final_answer":
            return d
    # Next: LAST dict carrying the task's primary output key (excluding tool_call objects)
    for d in reversed(dicts):
        if d.get("action") == "tool_call":
            continue
        if any(k in d for k in expected_keys):
            return d
    return None


def _validate_prediction(task_id: str, scenario: Any, prediction: dict[str, Any]) -> list[str]:
    """Validate prediction against official EEGAgentBench JSON Schema + T6 hypnogram rules."""
    _ensure_eab_importable()
    from eeg_agent_bench.runners.run_scenario import _schema_errors, _sleep_hypnogram_errors

    errors: list[str] = []
    if scenario.expected_output_schema:
        errors.extend(_schema_errors(prediction, scenario.expected_output_schema))
    if task_id == "T6":
        errors.extend(_sleep_hypnogram_errors(prediction, scenario))
    return errors


# ============================================================================
# Persistent EFAgent Worker Slot Manager
# ============================================================================

class EFAgentSlot:
    """Manages one isolated concurrent slot with a recycled persistent Python Worker."""

    def __init__(
        self,
        slot_id: int,
        out_root: Path,
        worker_port: int,
        gateway_port: int,
        env_base: dict[str, str],
        recycle_every: int = 25,
    ) -> None:
        self.slot_id = slot_id
        self.out_root = out_root
        self.worker_port = worker_port
        self.gateway_port = gateway_port
        self.worker_url = f"http://127.0.0.1:{worker_port}"
        self.slot_dir = out_root / "slots" / f"slot_{slot_id}"
        self.storage_dir = self.slot_dir / "storage"
        self.empty_data_dir = self.slot_dir / "empty_data_root"
        self.slot_dir.mkdir(parents=True, exist_ok=True)
        self.storage_dir.mkdir(parents=True, exist_ok=True)
        self.empty_data_dir.mkdir(parents=True, exist_ok=True)
        self.recycle_every = recycle_every
        self._episodes_since_start = 0
        self._worker_proc: subprocess.Popen | None = None
        self._worker_log_fh: Any = None

        self.env_base = {k: v for k, v in env_base.items() if "API_KEY" not in k}
        self.env_base.update(
            CUDA_VISIBLE_DEVICES="",
            OMP_NUM_THREADS="2",
            OPENBLAS_NUM_THREADS="2",
            MKL_NUM_THREADS="2",
            MPLBACKEND="Agg",
            PYTHONDONTWRITEBYTECODE="1",
            TMPDIR=str(REMOTE / "envs/tmp"),
            EEGAGENT_STORAGE_DIR=str(self.storage_dir),
            EEGAGENT_DATA_DIRS=str(self.empty_data_dir),
            EEGAGENT_MODEL_REGISTRY=str(REPO / "configs/model_registry.yaml"),
            EEGAGENT_KNOWLEDGE_DIR=str(REPO / "knowledge"),
            EEGAGENT_SOURCE_ROOT=str(REPO),
        )

    def ensure_worker(self) -> None:
        if self._worker_proc is not None:
            alive = self._worker_proc.poll() is None
            if alive and self._episodes_since_start < self.recycle_every:
                return
            self.stop_worker()

        _ensure_ports_free([self.worker_port], label=f"slot_{self.slot_id} worker")
        log_path = self.slot_dir / "worker.log"
        self._worker_log_fh = log_path.open("a", encoding="utf-8")
        self._worker_log_fh.write(f"\n=== WORKER START {time.strftime('%Y-%m-%d %H:%M:%S')} ===\n")
        self._worker_log_fh.flush()
        self._worker_proc = subprocess.Popen(
            [
                str(WORKER_PYTHON), "-m", "uvicorn", "eegagent.worker.app:app",
                "--host", "127.0.0.1", "--port", str(self.worker_port),
            ],
            cwd=REPO,
            env=self.env_base,
            stdout=self._worker_log_fh,
            stderr=subprocess.STDOUT,
        )
        _wait_health(self.worker_url, self._worker_proc, f"worker(slot_{self.slot_id})", timeout_s=90.0)
        self._episodes_since_start = 0

    def mark_episode_done(self) -> None:
        self._episodes_since_start += 1

    def stop_worker(self) -> None:
        if self._worker_proc is not None:
            proc = self._worker_proc
            self._worker_proc = None
            try:
                proc.terminate()
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
            except Exception:
                pass
        if self._worker_log_fh is not None:
            try:
                self._worker_log_fh.close()
            except Exception:
                pass
            self._worker_log_fh = None


# ============================================================================
# EFAgent Episode Execution
# ============================================================================

def _stream_gateway_message(
    gw_url: str,
    session_id: str,
    text: str,
    timeout_s: float,
    gw_proc: subprocess.Popen,
) -> tuple[str, list[dict[str, Any]], list[str]]:
    import requests
    from evals.run import sse

    deadline = time.monotonic() + timeout_s
    ans_parts: list[str] = []
    events: list[dict[str, Any]] = []
    run_errors: list[str] = []
    timed_out = threading.Event()

    def _watchdog() -> None:
        rem = deadline - time.monotonic()
        if rem > 0 and timed_out.wait(rem):
            return
        if not timed_out.is_set():
            timed_out.set()
            try:
                gw_proc.terminate()
            except Exception:
                pass

    wd = threading.Thread(target=_watchdog, daemon=True)
    wd.start()
    try:
        resp = requests.post(
            f"{gw_url}/sessions/{session_id}/messages",
            json={"text": text, "mode": "readonly"},
            stream=True,
            timeout=(15.0, max(30.0, timeout_s + 15.0)),
        )
        resp.raise_for_status()
        for ev in sse(resp):
            events.append(ev)
            etype = ev.get("type")
            if etype == "message_delta":
                ans_parts.append(ev.get("text", ""))
            elif etype == "error":
                run_errors.append(ev.get("text") or "Agent execution failed")
            if time.monotonic() > deadline:
                raise TimeoutError(f"Episode wall-clock budget exhausted ({timeout_s:.0f}s)")
    finally:
        timed_out.set()
    return "".join(ans_parts), events, run_errors


def _run_efagent_episode(
    slot: EFAgentSlot,
    task_id: str,
    bundle: Any,
    scenario: Any,
    run_dir: Path,
    safe_run_id: str,
    proxy_base: str,
    model_id: str,
    ablation: str,
    max_turns: int,
    timeout_s: int,
) -> dict[str, Any]:
    import requests

    started = time.monotonic()
    run_dir.mkdir(parents=True, exist_ok=True)
    slot.ensure_worker()
    _ensure_ports_free([slot.gateway_port], label=f"gateway {safe_run_id}")

    endpoint = f"{proxy_base.rstrip('/')}/{safe_run_id}/v1"
    gw_bin = os.environ.get("PILOT_GATEWAY_BIN", str(DEFAULT_GW_BIN))
    gw_url = f"http://127.0.0.1:{slot.gateway_port}"
    timeout_mins = max(1, (timeout_s + 59) // 60)

    gw_env = dict(slot.env_base)
    gw_env.update(
        EEGAGENT_WORKER_URL=slot.worker_url,
        EEGAGENT_ADDR=f"127.0.0.1:{slot.gateway_port}",
        EEGAGENT_LLM_BASE_URL=endpoint,
        EEGAGENT_LLM_API_KEY="local-pilot",
        EEGAGENT_LLM_MODEL=model_id,
        EEGAGENT_LLM_MAX_TOKENS=str(os.environ.get("PILOT_MAX_TOKENS", "8192")),
        EEGAGENT_MAX_TURNS=str(max_turns),
        EEGAGENT_RUN_TIMEOUT_MINUTES=str(timeout_mins),
        EEGAGENT_LLM_PROXY="direct",
    )
    if ablation and ablation != "default":
        gw_env["EEGAGENT_ABLATION"] = ablation

    result: dict[str, Any] = {
        "scenario_id": scenario.scenario_id,
        "task_id": task_id,
        "framework": "efagent",
        "safe_run_id": safe_run_id,
        "model": model_id,
        "ablation": ablation,
        "status": "failed",
        "invalid": True,
        "prediction": {},
        "error": None,
        "format_failure": False,
        "protocol_retries": 0,
    }

    with (run_dir / "gateway.log").open("w", encoding="utf-8") as gw_log:
        gw = subprocess.Popen(
            [gw_bin], cwd=REPO / "gateway", env=gw_env, stdout=gw_log, stderr=subprocess.STDOUT
        )
        try:
            _wait_health(gw_url, gw, f"gateway({safe_run_id})", timeout_s=30.0)
            ses_resp = requests.post(f"{gw_url}/sessions", timeout=30)
            ses_resp.raise_for_status()
            ses_id = ses_resp.json()["session_id"]

            # Stage and upload records using strictly anonymous official `record_id + ext` names.
            uploaded_map: dict[str, str] = {}
            uploaded_manifests: list[dict[str, Any]] = []
            for rec in scenario.records:
                if not rec.data_path:
                    raise FileNotFoundError(f"Missing data_path for record {rec.record_id}")
                src_path = Path(rec.data_path)
                if not src_path.is_absolute():
                    src_path = (EAB_ROOT / src_path).resolve()
                if not src_path.is_file():
                    raise FileNotFoundError(f"Signal file not found: {src_path}")

                ext = src_path.suffix.lower()
                anon_name = f"{rec.record_id}{ext}"
                form_data: dict[str, str] = {}
                if ext in RAW_SR_EXTS:
                    sr = (rec.metadata or {}).get("sampling_rate")
                    if sr is not None:
                        form_data["sample_rate_hz"] = str(sr)
                    ch_names = (rec.metadata or {}).get("channel_names")
                    if isinstance(ch_names, list) and ch_names and all(isinstance(c, str) for c in ch_names):
                        form_data["channel_names"] = ",".join(ch_names)

                with src_path.open("rb") as fh:
                    up = requests.post(
                        f"{gw_url}/sessions/{ses_id}/attachments",
                        data=form_data,
                        files={"file": (anon_name, fh)},
                        timeout=180,
                    )
                up.raise_for_status()
                up_json = up.json()
                uploaded_map[rec.record_id] = anon_name
                if up_json.get("manifest"):
                    uploaded_manifests.append(up_json["manifest"])

            prompt_text = _build_efagent_prompt(task_id, bundle, scenario, uploaded_map)
            (run_dir / "prompt.txt").write_text(prompt_text, encoding="utf-8")

            remaining = max(30.0, timeout_s - (time.monotonic() - started))
            ans, events, run_errors = _stream_gateway_message(gw_url, ses_id, prompt_text, remaining, gw)

            # Parse & validate final answer; allow at most 1 format-only repair turn (vs native_react's 3).
            extracted = _extract_final_answer_dict(ans, task_id)
            prediction = bundle.task.parse_final_answer(extracted if extracted is not None else ans)
            val_errors = _validate_prediction(task_id, scenario, prediction) if extracted is not None else ["no final_answer JSON found"]

            all_events = list(events)
            repair_ans = ""
            if val_errors and not run_errors and (time.monotonic() - started) < timeout_s - 25:
                result["protocol_retries"] = 1
                repair_prompt = (
                    "Your previous response did not contain a schema-valid `final_answer` JSON block "
                    f"(issues: {'; '.join(val_errors[:4])}). "
                    "Do NOT call any more tools. Based solely on your completed analysis above, "
                    "output ONLY the valid `{\"action\": \"final_answer\", ...}` JSON block matching "
                    "the Expected Output Schema."
                )
                rem2 = max(20.0, timeout_s - (time.monotonic() - started))
                repair_ans, events2, run_errors2 = _stream_gateway_message(gw_url, ses_id, repair_prompt, rem2, gw)
                all_events.extend(events2)
                if run_errors2:
                    run_errors.extend(run_errors2)
                ext2 = _extract_final_answer_dict(repair_ans, task_id)
                if ext2 is not None:
                    pred2 = bundle.task.parse_final_answer(ext2)
                    val_errors2 = _validate_prediction(task_id, scenario, pred2)
                    prediction = pred2
                    val_errors = val_errors2

            _atomic_write_json(run_dir / "events.json", all_events)
            tool_calls = sum(
                1 for e in all_events
                if e.get("type") in ("tool_execution_start", "tool_start")
            )
            tool_errors = sum(
                1 for e in all_events
                if e.get("type") in ("tool_execution_end", "tool_end")
                and (
                    bool(e.get("is_error"))
                    or e.get("status") == "error"
                    or bool(e.get("error"))
                    or (isinstance(e.get("result"), dict) and e["result"].get("status") == "error")
                )
            )
            turns = sum(1 for e in all_events if e.get("type") == "turn_start")

            result.update(
                session_id=ses_id,
                manifests=uploaded_manifests,
                answer=ans,
                repair_answer=repair_ans or None,
                prediction=prediction,
                tool_calls=tool_calls,
                tool_errors=tool_errors,
                turns=turns,
                validation_errors=val_errors,
            )

            is_max_turns_exhausted = any(("轮数上限" in e or "max turns" in e.lower()) for e in run_errors)
            if run_errors and not extracted and not repair_ans and not is_max_turns_exhausted:
                # Infrastructure / LLM failure without any answer -> invalid=True (resumable)
                result["status"] = "failed"
                result["invalid"] = True
                result["error"] = "; ".join(run_errors)
            else:
                # Completed episode; max-turn exhaustion & format/schema errors remain in official denominator just like native_react
                result["status"] = "completed"
                result["invalid"] = False
                result["format_failure"] = bool(val_errors) or is_max_turns_exhausted
                if is_max_turns_exhausted and not extracted:
                    result["prediction"] = {}
                    result["error"] = "; ".join(run_errors)
                elif run_errors:
                    result["native_warning"] = "; ".join(run_errors)
        except Exception as exc:
            result["status"] = "failed"
            result["invalid"] = True
            result["error"] = f"{type(exc).__name__}: {exc}"
            (run_dir / "error.txt").write_text(traceback.format_exc(), encoding="utf-8")
        finally:
            try:
                gw.terminate()
                gw.wait(timeout=10)
            except subprocess.TimeoutExpired:
                gw.kill()
                gw.wait()
            except Exception:
                pass
            slot.mark_episode_done()

    result["seconds"] = round(time.monotonic() - started, 2)
    _atomic_write_json(run_dir / "result.json", result)
    return result


# ============================================================================
# Native ReAct Isolated Subprocess Execution (`run-native-one`)
# ============================================================================

def run_native_one(args: argparse.Namespace) -> None:
    """Execute one official EEGAgentBench native_react scenario in an isolated process."""
    _ensure_eab_importable()
    import eeg_agent_bench.agents.adapters  # noqa: F401
    from eeg_agent_bench.agents.base import AgentAdapterFactory
    from eeg_agent_bench.config import AgentConfig, RolloutConfig
    from eeg_agent_bench.envs.tool_env import ToolEnvironment
    from eeg_agent_bench.runners.run_scenario import run_scenario
    from eeg_agent_bench.tasks.registry import get_task_bundle
    from eeg_agent_bench.tools.loader import load_tool_registry

    started = time.monotonic()
    run_dir = Path(args.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)

    scenarios = _load_task_scenarios(args.task_id, smoke=args.smoke, include_answer_keys=False)
    scenario = next((s for s in scenarios if s.scenario_id == args.scenario_id), None)
    if scenario is None:
        raise KeyError(f"Scenario {args.scenario_id} not found in {args.task_id} (smoke={args.smoke})")
    scenario = _strip_gold_from_scenario(scenario)

    bundle = get_task_bundle(args.task_id)
    tool_registry = load_tool_registry(str(EAB_ROOT / "configs/tools.yaml"))
    env = ToolEnvironment(tool_registry)

    budget = TASK_BUDGETS[args.task_id]
    max_turns = args.max_turns or budget["max_turns"]
    timeout_s = args.timeout_s or budget["timeout_s"]
    max_tool_calls = budget["max_tool_calls"]

    endpoint = f"{args.proxy_base.rstrip('/')}/{args.safe_run_id}/v1"
    agent_cfg = AgentConfig(
        name="native_react_openai_compatible",
        provider="openai_compatible",
        model=args.model,
        base_url=endpoint,
        api_key="local-pilot",
        temperature=0.2,
        max_tokens=int(os.environ.get("PILOT_MAX_TOKENS", "8192")),
        request_timeout=240.0,
        max_retries=2,
        response_format="text",
        tool_protocol="text",
    )
    adapter = AgentAdapterFactory.create(agent_cfg)
    rollout_cfg = RolloutConfig(
        max_turns=max_turns,
        max_tool_calls=max_tool_calls,
        max_protocol_retries=3,
    )

    def _deadline(_sig: int, _frame: Any) -> None:
        raise TimeoutError(f"Episode wall-clock budget exhausted ({timeout_s}s)")

    signal.signal(signal.SIGALRM, _deadline)
    signal.alarm(timeout_s)

    result_doc: dict[str, Any] = {
        "scenario_id": scenario.scenario_id,
        "task_id": args.task_id,
        "framework": "native_react",
        "safe_run_id": args.safe_run_id,
        "model": args.model,
        "status": "failed",
        "invalid": True,
        "prediction": {},
        "error": None,
    }

    try:
        tool_specs = tool_registry.list_for_scenario(scenario)
        initial_messages = bundle.task.build_messages(scenario, tool_specs)
        # Note: pass evaluators=[] during rollout so gold_private is completely absent at execution time.
        eval_result, trajectory = run_scenario(
            scenario=scenario,
            agent=adapter,
            env=env,
            tool_registry=tool_registry,
            evaluators=[],
            initial_messages=initial_messages,
            rollout_config=rollout_cfg,
        )
        traj_dicts = [t.to_dict() if hasattr(t, "to_dict") else t.__dict__ for t in trajectory]
        _atomic_write_json(run_dir / "trajectory.json", traj_dicts)

        usage = dict(eval_result.usage or {})
        tool_errors = sum(
            1 for t in trajectory
            if getattr(t, "observation", None) and isinstance(t.observation, dict) and t.observation.get("status") == "error"
        )
        result_doc.update(
            status=eval_result.status,
            invalid=bool(eval_result.invalid),
            prediction=eval_result.prediction or {},
            error=eval_result.error,
            usage=usage,
            tool_calls=int(usage.get("tool_calls", 0)),
            tool_errors=tool_errors,
            turns=int(usage.get("turns", 0)),
            format_failure=bool(usage.get("format_failure", False)),
            protocol_retries=int(usage.get("protocol_retries", 0)),
        )
    except TimeoutError as exc:
        # Hard timeout: treat as infrastructure/wall-clock failure if 0 turns or completed empty?
        # Keep consistent with official run_scenario: wall-clock timeout -> failed/invalid unless exhausted budget.
        result_doc["status"] = "failed"
        result_doc["invalid"] = True
        result_doc["error"] = str(exc)
        (run_dir / "error.txt").write_text(traceback.format_exc(), encoding="utf-8")
    except Exception as exc:
        result_doc["status"] = "failed"
        result_doc["invalid"] = True
        result_doc["error"] = f"{type(exc).__name__}: {exc}"
        (run_dir / "error.txt").write_text(traceback.format_exc(), encoding="utf-8")
    finally:
        signal.alarm(0)

    result_doc["seconds"] = round(time.monotonic() - started, 2)
    _atomic_write_json(run_dir / "result.json", result_doc)


# ============================================================================
# Concurrent Orchestrator (`run-smoke` / `run-all`)
# ============================================================================

def _inspect_proxy_run(out_root: Path, safe_run_id: str) -> tuple[int, list[int]]:
    pdir = out_root / "proxy" / safe_run_id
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


def _run_suite(args: argparse.Namespace, smoke: bool) -> None:
    _ensure_eab_importable()
    from eeg_agent_bench.tasks.registry import get_task_bundle

    out_root = Path(args.out_root).resolve()
    out_root.mkdir(parents=True, exist_ok=True)

    tasks = list(args.tasks) if args.tasks else list(TASKS)
    frameworks = list(args.frameworks) if args.frameworks else list(FRAMEWORKS)

    # Load all requested scenarios without answer keys for pure black-box execution.
    task_scenarios: dict[str, list[Any]] = {}
    bundles: dict[str, Any] = {}
    episodes: list[tuple[str, str, Any]] = []
    seen_safe_ids: set[str] = set()

    for tid in tasks:
        scs = _load_task_scenarios(tid, smoke=smoke, include_answer_keys=False)
        if args.limit_per_task and args.limit_per_task > 0:
            scs = scs[: args.limit_per_task]
        task_scenarios[tid] = scs
        bundles[tid] = get_task_bundle(tid)
        # Interleave efagent and native_react per scenario so paired progress stays balanced.
        for sc in scs:
            for fw in frameworks:
                srid = _safe_run_id(fw, tid, sc.scenario_id)
                if srid in seen_safe_ids:
                    raise RuntimeError(f"Collision in safe_run_id: {srid}")
                seen_safe_ids.add(srid)
                episodes.append((fw, tid, sc))

    # Write freeze manifest
    gw_bin = Path(os.environ.get("PILOT_GATEWAY_BIN", str(DEFAULT_GW_BIN)))
    freeze = {
        "benchmark": "EEGAgentBench (smoke)" if smoke else "EEGAgentBench (official full)",
        "model": args.model,
        "frameworks": frameworks,
        "tasks": tasks,
        "total_episodes": len(episodes),
        "concurrency": args.concurrency,
        "ablation": args.ablation,
        "gateway_bin": str(gw_bin),
        "gateway_sha256": _sha256_file(gw_bin) if gw_bin.is_file() else None,
        "task_budgets": TASK_BUDGETS,
        "decoding": {"enable_thinking": False, "temperature": 0.2, "max_tokens": 8192},
        "started_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    freeze["upstream_url"] = args.upstream_url or os.environ.get("PILOT_UPSTREAM_URL", "dashscope_default")
    freeze["reasoning_effort"] = args.reasoning_effort or os.environ.get("PILOT_REASONING_EFFORT")
    fm_path = out_root / "freeze_manifest.json"
    if fm_path.exists():
        fm_path = out_root / f"freeze_manifest_resume_{time.strftime('%Y%m%d_%H%M%S')}.json"
    _atomic_write_json(fm_path, freeze)

    (REMOTE / "envs/tmp").mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    for k, v in _load_env_file(DASHSCOPE_ENV).items():
        env.setdefault(k, v)
    if args.upstream_url:
        env["PILOT_UPSTREAM_URL"] = args.upstream_url
    if args.reasoning_effort:
        env["PILOT_REASONING_EFFORT"] = args.reasoning_effort
    if args.max_tokens:
        env["PILOT_MAX_TOKENS"] = str(args.max_tokens)
        os.environ["PILOT_MAX_TOKENS"] = str(args.max_tokens)
    env.update(
        CUDA_VISIBLE_DEVICES="",
        OMP_NUM_THREADS="2",
        OPENBLAS_NUM_THREADS="2",
        MKL_NUM_THREADS="2",
        MPLBACKEND="Agg",
        PYTHONDONTWRITEBYTECODE="1",
        TMPDIR=str(REMOTE / "envs/tmp"),
    )

    proxy_proc: subprocess.Popen | None = None
    proxy_log_fh: Any = None
    proxy_url = f"http://127.0.0.1:{args.proxy_port}"

    slots: list[EFAgentSlot] = [
        EFAgentSlot(
            slot_id=i,
            out_root=out_root,
            worker_port=args.worker_port_base + i,
            gateway_port=args.gateway_port_base + i,
            env_base=env,
            recycle_every=args.worker_recycle_every,
        )
        for i in range(args.concurrency)
    ]

    # Filter already-completed episodes for resumability.
    pending: list[tuple[int, str, str, Any]] = []
    skipped = 0
    for idx, (fw, tid, sc) in enumerate(episodes, 1):
        res_path = out_root / "runs" / fw / tid / _safe_id(sc.scenario_id) / "result.json"
        if res_path.is_file() and not args.overwrite:
            try:
                prev = json.loads(res_path.read_text(encoding="utf-8"))
                if prev.get("status") == "completed" and not prev.get("invalid"):
                    skipped += 1
                    continue
            except Exception:
                pass
        pending.append((idx, fw, tid, sc))

    print(
        f"=== EEGAgentBench ({'SMOKE' if smoke else 'FULL'}) | model={args.model} | "
        f"total={len(episodes)} skipped={skipped} pending={len(pending)} concurrency={args.concurrency} ===",
        flush=True,
    )
    if not pending:
        print("All requested episodes are already completed.", flush=True)
        return

    try:
        if not args.external_proxy:
            _ensure_ports_free([args.proxy_port], label="pilot_proxy")
            proxy_log_fh = (out_root / "pilot_proxy.log").open("a", encoding="utf-8")
            proxy_cmd = [
                str(WORKER_PYTHON),
                str(REPO / "evals/pilot_proxy.py"),
                "--root", str(out_root / "proxy"),
                "--port", str(args.proxy_port),
                "--upstream-url", env.get("PILOT_UPSTREAM_URL", "https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions"),
                "--model", args.model,
                "--pace-seconds", str(args.pace_seconds),
                "--max-requests", str(args.max_requests),
                "--upstream-timeout", "240",
                "--max-tokens", str(args.max_tokens),
            ]
            if env.get("PILOT_REASONING_EFFORT"):
                proxy_cmd.extend(["--reasoning-effort", env["PILOT_REASONING_EFFORT"]])
            proxy_proc = subprocess.Popen(proxy_cmd, cwd=REPO, env=env, stdout=proxy_log_fh, stderr=subprocess.STDOUT)
            for _ in range(40):
                if proxy_proc.poll() is not None:
                    raise RuntimeError(f"pilot_proxy exited early with code {proxy_proc.returncode}")
                if _is_port_open(args.proxy_port):
                    break
                time.sleep(0.25)
            else:
                raise TimeoutError(f"pilot_proxy failed to bind port {args.proxy_port}")

        task_queue: queue.Queue[tuple[int, str, str, Any]] = queue.Queue()
        for item in pending:
            task_queue.put(item)

        stop_event = threading.Event()
        state_lock = threading.Lock()
        stats = {"done": skipped, "completed": 0, "failed": 0, "consec_infra_err": 0}
        fatal_error: list[str] = []
        t0 = time.monotonic()

        def _worker_loop(slot: EFAgentSlot) -> None:
            while not stop_event.is_set():
                try:
                    idx, fw, tid, sc = task_queue.get_nowait()
                except queue.Empty:
                    return

                base_srid = _safe_run_id(fw, tid, sc.scenario_id)
                srid = base_srid
                if (out_root / "proxy" / srid).exists():
                    attempt = 2
                    while (out_root / "proxy" / f"{base_srid}__r{attempt}").exists():
                        attempt += 1
                    srid = f"{base_srid}__r{attempt}"
                run_dir = out_root / "runs" / fw / tid / _safe_id(sc.scenario_id)
                budget = TASK_BUDGETS[tid]
                max_turns = args.max_turns or budget["max_turns"]
                timeout_s = args.timeout_s or budget["timeout_s"]

                try:
                    if fw == "efagent":
                        res = _run_efagent_episode(
                            slot=slot,
                            task_id=tid,
                            bundle=bundles[tid],
                            scenario=_strip_gold_from_scenario(sc),
                            run_dir=run_dir,
                            safe_run_id=srid,
                            proxy_base=proxy_url,
                            model_id=args.model,
                            ablation=args.ablation,
                            max_turns=max_turns,
                            timeout_s=timeout_s,
                        )
                    else:
                        cmd = [
                            str(WORKER_PYTHON),
                            str(Path(__file__).resolve()),
                            "run-native-one",
                            "--task-id", tid,
                            "--scenario-id", sc.scenario_id,
                            "--safe-run-id", srid,
                            "--run-dir", str(run_dir),
                            "--proxy-base", proxy_url,
                            "--model", args.model,
                            "--max-turns", str(max_turns),
                            "--timeout-s", str(timeout_s),
                        ]
                        if smoke:
                            cmd.append("--smoke")
                        try:
                            proc = subprocess.run(cmd, cwd=REPO, env=env, timeout=timeout_s + 45)
                            if proc.returncode != 0 and not (run_dir / "result.json").is_file():
                                res = {
                                    "scenario_id": sc.scenario_id,
                                    "task_id": tid,
                                    "framework": "native_react",
                                    "safe_run_id": srid,
                                    "status": "failed",
                                    "invalid": True,
                                    "prediction": {},
                                    "error": f"native subprocess exited {proc.returncode}",
                                    "seconds": 0.0,
                                }
                                _atomic_write_json(run_dir / "result.json", res)
                            else:
                                res = json.loads((run_dir / "result.json").read_text(encoding="utf-8"))
                        except subprocess.TimeoutExpired:
                            res = {
                                "scenario_id": sc.scenario_id,
                                "task_id": tid,
                                "framework": "native_react",
                                "safe_run_id": srid,
                                "status": "failed",
                                "invalid": True,
                                "prediction": {},
                                "error": f"subprocess hard timeout ({timeout_s + 45}s)",
                                "seconds": float(timeout_s + 45),
                            }
                            _atomic_write_json(run_dir / "result.json", res)

                    # Fail-fast check on consecutive upstream HTTP failures (including 400 billing/bad-request)
                    n_req, statuses = _inspect_proxy_run(out_root, srid)
                    bad_statuses = [s for s in statuses if s in (400, 401, 402, 403, 404) or s >= 500 or s == 0]
                    is_infra_fail = bool(res.get("invalid")) and (n_req == 0 or (bad_statuses and len(bad_statuses) == len(statuses)))

                    with state_lock:
                        stats["done"] += 1
                        if res.get("status") == "completed" and not res.get("invalid"):
                            stats["completed"] += 1
                            stats["consec_infra_err"] = 0
                        else:
                            stats["failed"] += 1
                            if is_infra_fail:
                                stats["consec_infra_err"] += 1
                            else:
                                stats["consec_infra_err"] = 0

                        elapsed = time.monotonic() - t0
                        done_now = stats["completed"] + stats["failed"]
                        rate = done_now / max(elapsed, 0.1)
                        eta_min = (len(pending) - done_now) / max(rate, 1e-6) / 60.0
                        fmt_flag = " FMT_ERR" if res.get("format_failure") else ""
                        err_flag = f" ERR={str(res.get('error'))[:80]}" if res.get("error") else ""
                        print(
                            f"[{stats['done']}/{len(episodes)}] {fw:12s} {tid} {sc.scenario_id} "
                            f"status={res.get('status')} sec={res.get('seconds', 0):.1f}s "
                            f"req={n_req} tc={res.get('tool_calls', 0)}/{res.get('tool_errors', 0)}"
                            f"{fmt_flag}{err_flag} (ETA {eta_min:.1f}m)",
                            flush=True,
                        )
                        if stats["consec_infra_err"] >= 6:
                            msg = (
                                f"FAIL-FAST: {stats['consec_infra_err']} consecutive infrastructure/upstream "
                                f"failures (last={srid}, statuses={statuses}, err={res.get('error')})"
                            )
                            fatal_error.append(msg)
                            stop_event.set()
                finally:
                    task_queue.task_done()

        with concurrent.futures.ThreadPoolExecutor(max_workers=args.concurrency) as pool:
            futs = [pool.submit(_worker_loop, slot) for slot in slots]
            for fut in futs:
                fut.result()

        if fatal_error:
            raise RuntimeError(fatal_error[0])
    finally:
        for slot in slots:
            slot.stop_worker()
        if proxy_proc is not None:
            proxy_proc.terminate()
            try:
                proxy_proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proxy_proc.kill()
                proxy_proc.wait()
        if proxy_log_fh is not None:
            try:
                proxy_log_fh.close()
            except Exception:
                pass


# ============================================================================
# Official Scoring & Reporting (`score`)
# ============================================================================

def _parse_proxy_usage_for_run(proxy_root: Path, safe_run_id: str) -> dict[str, Any]:
    pdir = proxy_root / safe_run_id
    out = {
        "n_requests": 0,
        "http_errors": 0,
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "total_tokens": 0,
        "proxy_seconds": 0.0,
        "admission_wait_seconds": 0.0,
    }
    if not pdir.is_dir():
        return out
    for mp in sorted(pdir.glob("*.meta.json")):
        out["n_requests"] += 1
        try:
            meta = json.loads(mp.read_text(encoding="utf-8"))
            st = int(meta.get("http_status", 0))
            if st != 200:
                out["http_errors"] += 1
            out["proxy_seconds"] += float(meta.get("seconds", 0.0))
            out["admission_wait_seconds"] += float(meta.get("admission_wait_seconds", 0.0))
        except Exception:
            out["http_errors"] += 1
        resp_p = mp.with_name(mp.name.replace(".meta.json", ".response"))
        if resp_p.is_file():
            raw = resp_p.read_text(encoding="utf-8", errors="ignore")
            usage = None
            if raw.lstrip().startswith("{"):
                try:
                    usage = json.loads(raw).get("usage")
                except Exception:
                    usage = None
            else:
                # SSE stream: inspect trailing `data: {...}` chunks for usage
                for line in reversed(raw.splitlines()):
                    if line.startswith("data:"):
                        payload = line[5:].strip()
                        if payload and payload != "[DONE]":
                            try:
                                obj = json.loads(payload)
                                if obj.get("usage"):
                                    usage = obj["usage"]
                                    break
                            except Exception:
                                continue
            if isinstance(usage, dict):
                out["prompt_tokens"] += int(usage.get("prompt_tokens") or 0)
                out["completion_tokens"] += int(usage.get("completion_tokens") or 0)
                out["total_tokens"] += int(usage.get("total_tokens") or (
                    int(usage.get("prompt_tokens") or 0) + int(usage.get("completion_tokens") or 0)
                ))
    out["proxy_seconds"] = round(out["proxy_seconds"], 3)
    out["admission_wait_seconds"] = round(out["admission_wait_seconds"], 3)
    return out


def _score_partial_task(task_id: str, scenarios: list[Any], indexed_runs: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Non-official progress / smoke metric calculator using the exact official task evaluators."""
    _ensure_eab_importable()
    from eeg_agent_bench.evaluators.artifact_classification import normalise_label
    from eeg_agent_bench.evaluators.event_based_f1 import (
        DEFAULT_EVENT_BASED_PARAMETERS,
        aggregate_event_based_metrics,
        score_event_based_record,
    )
    from eeg_agent_bench.evaluators.hypnogram_metrics import (
        HypnogramCohenKappaEvaluator,
        HypnogramMacroF1Evaluator,
    )
    from eeg_agent_bench.evaluators.mcq_accuracy import normalise_answer
    from eeg_agent_bench.evaluators.seizure_event import _parse_events, match_events, temporal_dice
    from eeg_agent_bench.reporting.official import PRIMARY_METRIC, REFERENCE_CLASSES, _subject_id

    done_scenarios = [s for s in scenarios if s.scenario_id in indexed_runs and indexed_runs[s.scenario_id].get("status") == "completed"]
    if not done_scenarios:
        return {"official": False, "task_id": task_id, "n_completed": 0, "n_expected": len(scenarios), "primary_metric": PRIMARY_METRIC[task_id], "primary_score": None}

    if task_id == "T1":
        correct = 0
        invalid_pred = 0
        for sc in done_scenarios:
            pred = indexed_runs[sc.scenario_id].get("prediction") or {}
            gold = str(sc.gold_private.get("answer", "")).strip().upper()
            got = normalise_answer(pred.get("answer") if isinstance(pred, dict) else None, sc.input.get("options"))
            if got not in REFERENCE_CLASSES["T1"]:
                invalid_pred += 1
            if got == gold:
                correct += 1
        acc = correct / len(done_scenarios)
        return {
            "official": False,
            "task_id": task_id,
            "n_completed": len(done_scenarios),
            "n_expected": len(scenarios),
            "primary_metric": "accuracy",
            "primary_score": acc,
            "metrics": {"accuracy": acc, "correct": correct, "invalid_predictions": invalid_pred},
        }

    if task_id in ("T2", "T3", "T4"):
        ref = REFERENCE_CLASSES[task_id]
        by_cf = {lbl.casefold(): lbl for lbl in ref}
        pairs: list[tuple[str, str]] = []
        for sc in done_scenarios:
            gold_raw = str(sc.gold_private.get("label", "")).strip()
            gold = normalise_label(gold_raw) if task_id == "T2" else by_cf.get(gold_raw.casefold(), "")
            pred_d = indexed_runs[sc.scenario_id].get("prediction") or {}
            raw = pred_d.get("classification") if isinstance(pred_d, dict) else None
            pred = normalise_label(raw) if task_id == "T2" else by_cf.get(str(raw or "").strip().casefold(), "")
            pairs.append((gold, pred))
        correct = sum(1 for g, p in pairs if g == p)
        present_classes = [c for c in ref if any(g == c for g, _ in pairs)]
        f1s: list[float] = []
        invalid_pred = sum(1 for _, p in pairs if p not in ref)
        for c in present_classes:
            tp = sum(1 for g, p in pairs if g == c and p == c)
            fp = sum(1 for g, p in pairs if g != c and p == c)
            fn = sum(1 for g, p in pairs if g == c and p != c)
            f1s.append((2 * tp / (2 * tp + fp + fn)) if (2 * tp + fp + fn) else 0.0)
        mf1 = sum(f1s) / len(f1s) if f1s else 0.0
        return {
            "official": False,
            "task_id": task_id,
            "n_completed": len(done_scenarios),
            "n_expected": len(scenarios),
            "primary_metric": "macro_f1",
            "primary_score": mf1,
            "metrics": {"accuracy": correct / len(pairs), "macro_f1": mf1, "invalid_predictions": invalid_pred},
        }

    if task_id == "T5":
        event_records = []
        dice_vals = []
        missed_pos = 0
        over_neg = 0
        n_pos = 0
        n_neg = 0
        for sc in done_scenarios:
            dur = float(sc.records[0].metadata.get("duration_sec", 0.0))
            gold_ev = sc.gold_private.get("seizure_events", [])
            pred_d = indexed_runs[sc.scenario_id].get("prediction") or {}
            pred_ev = pred_d.get("seizure_events", []) if isinstance(pred_d, dict) else []
            rscore = score_event_based_record(gold_ev, pred_ev, dur, DEFAULT_EVENT_BASED_PARAMETERS)
            event_records.append({"subject_id": _subject_id(sc), **rscore})
            pg = _parse_events(gold_ev)
            pp = _parse_events(pred_ev)
            if pg:
                n_pos += 1
                dice_vals.append(temporal_dice(pg, pp))
                missed_pos += int(match_events(pg, pp)["tp_gold"] == 0)
            else:
                n_neg += 1
                over_neg += int(bool(pp))
        agg = aggregate_event_based_metrics(event_records)
        ef1 = agg["subject_average"]["event_based_f1"]
        ef1 = 0.0 if ef1 is None else float(ef1)
        return {
            "official": False,
            "task_id": task_id,
            "n_completed": len(done_scenarios),
            "n_expected": len(scenarios),
            "primary_metric": "event_f1",
            "primary_score": ef1,
            "metrics": {
                "event_f1": ef1,
                "dice_s": (sum(dice_vals) / len(dice_vals)) if dice_vals else None,
                "miss_rate": (missed_pos / n_pos) if n_pos else None,
                "over_alarm_rate": (over_neg / n_neg) if n_neg else None,
                "n_positive": n_pos,
                "n_negative": n_neg,
            },
        }

    # T6
    me = HypnogramMacroF1Evaluator()
    ke = HypnogramCohenKappaEvaluator()
    macros, kappas = [], []
    empty_preds = 0
    for sc in done_scenarios:
        pred_d = indexed_runs[sc.scenario_id].get("prediction") or {}
        if not isinstance(pred_d, dict):
            pred_d = {}
        empty_preds += int(not pred_d.get("hypnogram_rle"))
        macros.append(me.evaluate(sc, pred_d).value)
        kappas.append(ke.evaluate(sc, pred_d).value)
    mf1 = sum(macros) / len(macros)
    kap = sum(kappas) / len(kappas)
    return {
        "official": False,
        "task_id": task_id,
        "n_completed": len(done_scenarios),
        "n_expected": len(scenarios),
        "primary_metric": "macro_f1",
        "primary_score": mf1,
        "metrics": {"macro_f1": mf1, "cohen_kappa": kap, "empty_predictions": empty_preds},
    }


def score_all(args: argparse.Namespace) -> None:
    _ensure_eab_importable()
    from eeg_agent_bench.reporting.official import (
        OfficialMetricError,
        aggregate_benchmark,
        aggregate_task,
        write_json,
    )

    out_root = Path(args.out_root).resolve()
    smoke = bool(args.smoke)
    tasks = list(args.tasks) if args.tasks else list(TASKS)
    frameworks = list(args.frameworks) if args.frameworks else list(FRAMEWORKS)

    summary: dict[str, Any] = {
        "benchmark": "EEGAgentBench (smoke)" if smoke else "EEGAgentBench (official full)",
        "out_root": str(out_root),
        "scored_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "frameworks": {},
    }
    csv_rows: list[dict[str, Any]] = []

    for fw in frameworks:
        fw_task_summaries: dict[str, Any] = {}
        official_task_list: list[dict[str, Any]] = []
        fw_totals = {
            "episodes": 0, "completed": 0, "failed": 0, "format_failures": 0,
            "tool_calls": 0, "tool_errors": 0,
            "prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0,
            "n_requests": 0, "seconds": 0.0,
        }

        for tid in tasks:
            scenarios = _load_task_scenarios(tid, smoke=smoke, include_answer_keys=True)
            runs_jsonl_rows: list[dict[str, Any]] = []
            indexed_runs: dict[str, dict[str, Any]] = {}

            for sc in scenarios:
                res_p = out_root / "runs" / fw / tid / _safe_id(sc.scenario_id) / "result.json"
                if not res_p.is_file():
                    continue
                res = json.loads(res_p.read_text(encoding="utf-8"))
                srid = res.get("safe_run_id") or _safe_run_id(fw, tid, sc.scenario_id)
                pusage = _parse_proxy_usage_for_run(out_root / "proxy", srid)

                row = {
                    "scenario_id": sc.scenario_id,
                    "status": res.get("status", "failed"),
                    "prediction": res.get("prediction") or {},
                    "usage": {
                        "tool_calls": int(res.get("tool_calls", 0)),
                        "wall_time_sec": float(res.get("seconds", 0.0)),
                        "prompt_tokens": pusage["prompt_tokens"],
                        "completion_tokens": pusage["completion_tokens"],
                        "total_tokens": pusage["total_tokens"],
                        "format_failure": bool(res.get("format_failure", False)),
                    },
                    "error": res.get("error"),
                    "invalid": bool(res.get("invalid", False)),
                }
                runs_jsonl_rows.append(row)
                indexed_runs[sc.scenario_id] = row

                fw_totals["episodes"] += 1
                if row["status"] == "completed" and not row["invalid"]:
                    fw_totals["completed"] += 1
                else:
                    fw_totals["failed"] += 1
                fw_totals["format_failures"] += int(bool(res.get("format_failure", False)))
                fw_totals["tool_calls"] += int(res.get("tool_calls", 0))
                fw_totals["tool_errors"] += int(res.get("tool_errors", 0))
                fw_totals["prompt_tokens"] += pusage["prompt_tokens"]
                fw_totals["completion_tokens"] += pusage["completion_tokens"]
                fw_totals["total_tokens"] += pusage["total_tokens"]
                fw_totals["n_requests"] += pusage["n_requests"]
                fw_totals["seconds"] += float(res.get("seconds", 0.0))

                csv_rows.append({
                    "framework": fw,
                    "task_id": tid,
                    "scenario_id": sc.scenario_id,
                    "status": row["status"],
                    "invalid": row["invalid"],
                    "format_failure": bool(res.get("format_failure", False)),
                    "seconds": res.get("seconds", 0.0),
                    "tool_calls": res.get("tool_calls", 0),
                    "tool_errors": res.get("tool_errors", 0),
                    "n_requests": pusage["n_requests"],
                    "prompt_tokens": pusage["prompt_tokens"],
                    "completion_tokens": pusage["completion_tokens"],
                    "total_tokens": pusage["total_tokens"],
                    "error": res.get("error") or "",
                })

            # Write official runs.jsonl per (framework, task)
            off_dir = out_root / "official_runs" / fw / tid
            off_dir.mkdir(parents=True, exist_ok=True)
            with (off_dir / "runs.jsonl").open("w", encoding="utf-8") as fh:
                for r in runs_jsonl_rows:
                    fh.write(json.dumps(r, ensure_ascii=False) + "\n")

            # Score via official `aggregate_task` whenever full & complete; fallback to partial helper for smoke/WIP.
            try:
                if smoke:
                    raise OfficialMetricError("smoke subset is non-official")
                tsum = aggregate_task(scenarios, runs_jsonl_rows)
                write_json(off_dir / "task_summary.json", tsum)
                official_task_list.append(tsum)
                fw_task_summaries[tid] = tsum
            except OfficialMetricError:
                psum = _score_partial_task(tid, scenarios, indexed_runs)
                _atomic_write_json(off_dir / "task_summary_partial.json", psum)
                fw_task_summaries[tid] = psum

        fw_totals["seconds"] = round(fw_totals["seconds"], 2)
        bench_summary: dict[str, Any]
        if len(official_task_list) == 6:
            bench_summary = aggregate_benchmark(official_task_list)
            write_json(out_root / "official_runs" / fw / "benchmark_summary.json", bench_summary)
        else:
            scores = {
                tid: fw_task_summaries[tid]["primary_score"]
                for tid in tasks
                if tid in fw_task_summaries and fw_task_summaries[tid].get("primary_score") is not None
            }
            bench_summary = {
                "official": False,
                "overall": (sum(scores.values()) / len(scores)) if scores else None,
                "primary_scores": scores,
            }

        # Also compute Signal-Analysis Overall (T2-T6)
        sig_scores = [
            fw_task_summaries[t]["primary_score"]
            for t in ("T2", "T3", "T4", "T5", "T6")
            if t in fw_task_summaries and fw_task_summaries[t].get("primary_score") is not None
        ]
        bench_summary["signal_t2_t6_mean"] = (sum(sig_scores) / len(sig_scores)) if sig_scores else None

        summary["frameworks"][fw] = {
            "benchmark_summary": bench_summary,
            "tasks": fw_task_summaries,
            "totals": fw_totals,
        }

    _atomic_write_json(out_root / "summary.json", summary)
    if csv_rows:
        with (out_root / "episodes.csv").open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(csv_rows[0].keys()))
            writer.writeheader()
            writer.writerows(csv_rows)

    # Pretty console summary
    print("\n================ EEGAgentBench Summary ================", flush=True)
    header = f"{'Framework':14s} | {'Off':3s} | {'T1':6s} | {'T2':6s} | {'T3':6s} | {'T4':6s} | {'T5':6s} | {'T6':6s} | {'Overall':7s} | {'T2-T6':6s} | {'Done':9s} | {'Tok(M)':7s}"
    print(header)
    print("-" * len(header))
    for fw in frameworks:
        fdoc = summary["frameworks"][fw]
        bs = fdoc["benchmark_summary"]
        ps = bs.get("primary_scores", {})
        tot = fdoc["totals"]

        def _fmt(v: Any) -> str:
            return f"{float(v):.4f}" if v is not None else "  --  "

        print(
            f"{fw:14s} | {'YES' if bs.get('official') else ' NO':3s} | "
            f"{_fmt(ps.get('T1')):6s} | {_fmt(ps.get('T2')):6s} | {_fmt(ps.get('T3')):6s} | "
            f"{_fmt(ps.get('T4')):6s} | {_fmt(ps.get('T5')):6s} | {_fmt(ps.get('T6')):6s} | "
            f"{_fmt(bs.get('overall')):7s} | {_fmt(bs.get('signal_t2_t6_mean')):6s} | "
            f"{tot['completed']:4d}/{tot['episodes']:<4d} | {tot['total_tokens']/1e6:7.2f}",
            flush=True,
        )
    print("=======================================================\n", flush=True)


# ============================================================================
# CLI Entrypoint
# ============================================================================

def _add_common_run_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--out-root", required=True)
    p.add_argument("--model", default="qwen4-35b-a3b")
    p.add_argument("--frameworks", nargs="+", choices=FRAMEWORKS, default=list(FRAMEWORKS))
    p.add_argument("--tasks", nargs="+", choices=TASKS, default=list(TASKS))
    p.add_argument("--concurrency", type=int, default=4)
    p.add_argument("--proxy-port", type=int, default=18220)
    p.add_argument("--worker-port-base", type=int, default=18140)
    p.add_argument("--gateway-port-base", type=int, default=18110)
    p.add_argument("--pace-seconds", type=float, default=0.15)
    p.add_argument("--max-requests", type=int, default=60)
    p.add_argument("--upstream-url", default=None, help="Override PILOT_UPSTREAM_URL")
    p.add_argument("--reasoning-effort", default=None, help="Override PILOT_REASONING_EFFORT (e.g. 'none' for Ollama)")
    p.add_argument("--max-tokens", type=int, default=8192, help="Max completion tokens per request")
    p.add_argument("--max-turns", type=int, default=0, help="Override per-task max_turns (0=use TASK_BUDGETS)")
    p.add_argument("--timeout-s", type=int, default=0, help="Override per-task timeout_s (0=use TASK_BUDGETS)")
    p.add_argument("--ablation", default="lean_harness")
    p.add_argument("--worker-recycle-every", type=int, default=25)
    p.add_argument("--limit-per-task", type=int, default=0)
    p.add_argument("--external-proxy", action="store_true")
    p.add_argument("--overwrite", action="store_true")


def main() -> None:
    parser = argparse.ArgumentParser(description="EEGAgentBench symmetric runner (EFAgent vs Native ReAct)")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_smoke = sub.add_parser("run-smoke", help="Run official 12-scenario smoke set")
    _add_common_run_args(p_smoke)

    p_all = sub.add_parser("run-all", help="Run full official 1,072-scenario benchmark")
    _add_common_run_args(p_all)

    p_nat = sub.add_parser("run-native-one", help="Internal isolated native_react single-scenario runner")
    p_nat.add_argument("--task-id", required=True, choices=TASKS)
    p_nat.add_argument("--scenario-id", required=True)
    p_nat.add_argument("--safe-run-id", required=True)
    p_nat.add_argument("--run-dir", required=True)
    p_nat.add_argument("--proxy-base", required=True)
    p_nat.add_argument("--model", required=True)
    p_nat.add_argument("--max-turns", type=int, default=0)
    p_nat.add_argument("--timeout-s", type=int, default=0)
    p_nat.add_argument("--smoke", action="store_true")

    p_score = sub.add_parser("score", help="Score completed runs with official reporting.official")
    p_score.add_argument("--out-root", required=True)
    p_score.add_argument("--smoke", action="store_true")
    p_score.add_argument("--frameworks", nargs="+", choices=FRAMEWORKS, default=list(FRAMEWORKS))
    p_score.add_argument("--tasks", nargs="+", choices=TASKS, default=list(TASKS))

    args = parser.parse_args()
    if args.cmd == "run-smoke":
        _run_suite(args, smoke=True)
    elif args.cmd == "run-all":
        _run_suite(args, smoke=False)
    elif args.cmd == "run-native-one":
        run_native_one(args)
    elif args.cmd == "score":
        score_all(args)


if __name__ == "__main__":
    main()
