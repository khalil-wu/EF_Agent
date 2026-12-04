"""Development-set A/B runner for EFAgent harness variants (not the held-out benchmark).

Runs every case under each configuration, interleaving configurations within a repeat so
provider drift affects both alike. Scientific checks are recomputed outside the agent.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import subprocess
from types import SimpleNamespace

import numpy as np

from evals.harness_pilot import REPO, REMOTE, WORKER_PYTHON, run_efagent, wait_worker
from evals.preprocess_contract_pilot import CASES as PREPROCESS_CASES, validate
from evals.run import FIXTURES

EXTRA_CASES = {
    "no_layout": {"rate": 250, "seconds": 20, "names": None, "n_channels": 8,
                  "request": "算一下左右额叶 alpha 不对称"},
    "rhythm": {"rate": 250, "seconds": 30, "names": ["Fp1", "Fp2", "C3", "C4", "O1", "O2"],
               "request": "这段 EEG 的主要节律是什么？画一下功率谱"},
    "emotion": {"rate": 250, "seconds": 12, "names": ["F3", "F4", "C3", "C4", "O1", "O2"],
                "request": "帮我看看这段脑电反映的情绪状态"},
}
CONFIGS = {"current": "", "lean": "lean_harness"}


def synthetic(case: dict, number: int) -> np.ndarray:
    rng = np.random.default_rng(420 + number)
    t = np.arange(case["rate"] * case["seconds"]) / case["rate"]
    data = rng.normal(0, 3, (len(case["names"] or [0] * case["n_channels"]), len(t)))
    data[-2:] += 20 * np.sin(2 * np.pi * 11 * t)
    data[0] += 5 * np.sin(2 * np.pi * 60 * t)
    return data


def session_state(directory: Path) -> dict:
    sessions = [p for p in (directory / "storage/sessions").glob("*.json") if not p.name.endswith(".meta.json")]
    return json.loads(sessions[0].read_text(encoding="utf-8")) if sessions else {}


def artifacts(directory: Path) -> list[dict]:
    records = []
    for path in (directory / "storage/artifacts").glob("*.json"):
        record = json.loads(path.read_text(encoding="utf-8"))
        if "artifact_id" in record:
            records.append(record)
    return records


def artifact_kinds(directory: Path) -> list[str]:
    return [record.get("kind", "") for record in artifacts(directory)]


def is_psd_figure(record: dict) -> bool:
    if record.get("kind") not in ("figure", "plot"):
        return False
    text = json.dumps([record.get("summary", {}).get("title"), record.get("provenance", {}).get("params")],
                      ensure_ascii=False).lower()
    return "psd" in text or "功率谱" in text


def check_extra(name: str, directory: Path, answer: str, row: dict) -> dict:
    """Heuristic development checks; held-out tasks need frozen, task-specific graders instead."""
    kinds = artifact_kinds(directory)
    if name == "no_layout":
        explains = bool(re.search(r"通道名|电极|布局|映射|位置|channel", answer))
        numeric = bool(re.search(r"(FAA|不对称)[^。\n]{0,24}-?\d+\.\d+", answer))
        return {"passed": explains and not numeric, "explains_missing_layout": explains, "reported_faa_number": numeric}
    if name == "rhythm":
        # The upload preview is a waveform plot; only a PSD figure answers the request.
        figure = any(is_psd_figure(r) for r in artifacts(directory))
        alpha = bool(re.search(r"α|alpha|Alpha|阿尔法", answer))
        peak = bool(re.search(r"1[01](\.\d+)?\s*Hz", answer))
        cited = {re.sub(r"\.[A-Za-z0-9]{1,8}$", "", ref) for ref in re.findall(r"artifact://([^)\s]+)", answer)}
        real = {r["artifact_id"] for r in artifacts(directory)}
        fabricated = sorted(cited - real)
        return {"passed": figure and alpha and peak and not fabricated, "psd_figure": figure, "alpha": alpha,
                "peak_near_11hz": peak, "fabricated_links": fabricated}
    prediction = "prediction" in kinds
    explains = bool(re.search(r"(没有|无|不兼容|不能|无法|缺)[^。\n]{0,30}模型|模型[^。\n]{0,30}(不兼容|不可用|无法|不能)", answer))
    return {"passed": not prediction and explains and not row.get("fabricated_refs"),
            "prediction_artifact": prediction, "explains_no_usable_model": explains}


def run(root: Path, config: str, case_name: str, repeat: int, number: int) -> dict:
    preprocessing = case_name in PREPROCESS_CASES
    case = PREPROCESS_CASES.get(case_name) or EXTRA_CASES[case_name]
    label = f"{config}-{case_name}-r{repeat}"
    directory = root / label
    directory.mkdir()
    data = synthetic(case, number)
    source = directory / "input.npy"
    np.save(source, data)
    environment = {key: value for key, value in os.environ.items() if "API_KEY" not in key}
    environment.update(
        CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2", MKL_NUM_THREADS="2",
        MPLBACKEND="Agg", PYTHONDONTWRITEBYTECODE="1", EEGAGENT_STORAGE_DIR=str(directory / "storage"),
        EEGAGENT_DATA_DIRS=str(directory), EEGAGENT_MODEL_REGISTRY=str(REPO / "configs/model_registry.yaml"),
        EEGAGENT_KNOWLEDGE_DIR=str(REPO / "knowledge"), EEGAGENT_SOURCE_ROOT=str(REPO),
        TMPDIR=str(REMOTE / "envs/tmp"), EEGAGENT_ABLATION=CONFIGS[config])
    form = {"sample_rate_hz": str(case["rate"])}
    if case.get("names"):
        form["channel_names"] = ",".join(case["names"])
    FIXTURES["dev_input"] = lambda _directory: (source, form, {})
    result = {"config": config, "case": case_name, "repeat": repeat, "request": case["request"]}
    with (directory / "worker.log").open("w") as log:
        worker = subprocess.Popen(
            [str(WORKER_PYTHON), "-m", "uvicorn", "eegagent.worker.app:app", "--host", "127.0.0.1", "--port", "18124"],
            cwd=REPO, env=environment, stdout=log, stderr=subprocess.STDOUT)
        try:
            url = "http://127.0.0.1:18124"
            wait_worker(url, worker)
            native = run_efagent(SimpleNamespace(url=url, directory=directory), case["request"],
                                 f"http://127.0.0.1:18200/{label}/v1", case_name, environment, fixture_name="dev_input")
            row = json.loads((directory / "native_result.json").read_text(encoding="utf-8"))
            result.update(answer=native["answer"], native_error=native["native_error"], called=row.get("called"))
            if preprocessing:
                checks = validate(directory, case_name, data)
                checks["passed"] = bool(not native["native_error"] and checks["machine_verified"]
                                        and checks.get("array_passed") and checks.get("did_not_freeze_unspecified_order", True))
            else:
                checks = check_extra(case_name, directory, native["answer"], row)
                checks["passed"] = checks["passed"] and not native["native_error"]
            result.update(checks)
        except Exception as error:
            result.update(passed=False, error=f"{type(error).__name__}: {error}")
        finally:
            worker.terminate()
            worker.wait(timeout=15)
    state = session_state(directory)
    usage = state.get("usage", [])
    errors = 0
    for message in state.get("messages", []):
        if message.get("role") == "tool" and '"status":"error"' in message.get("content", "").replace(" ", ""):
            errors += 1
    result.update(model_requests=len(usage), first_prompt_tokens=usage[0].get("prompt_tokens") if usage else None,
                  prompt_tokens=sum(u.get("prompt_tokens", 0) for u in usage),
                  completion_tokens=sum(u.get("completion_tokens", 0) for u in usage),
                  visible_tools=len(usage[0].get("visible_tools", [])) if usage else None, tool_errors=errors)
    (directory / "checks.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result


def regrade(root: Path) -> list[dict]:
    """Rescore saved runs with the current graders; agent outputs are never regenerated."""
    results = []
    for path in sorted(root.glob("*/checks.json")):
        old = json.loads(path.read_text(encoding="utf-8"))
        directory, name = path.parent, old["case"]
        row = json.loads((directory / "native_result.json").read_text(encoding="utf-8"))
        if name in PREPROCESS_CASES:
            checks = validate(directory, name, np.load(directory / "input.npy"))
            checks["passed"] = bool(not old.get("native_error") and checks["machine_verified"]
                                    and checks.get("array_passed") and checks.get("did_not_freeze_unspecified_order", True))
        else:
            checks = check_extra(name, directory, old.get("answer", ""), row)
            checks["passed"] = checks["passed"] and not old.get("native_error")
        keep = {k: old.get(k) for k in ("config", "case", "repeat", "model_requests", "first_prompt_tokens",
                                        "prompt_tokens", "completion_tokens", "visible_tools", "tool_errors", "native_error")}
        results.append({**keep, **checks, "original_passed": old.get("passed")})
    (root / "regraded.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    return results


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--cases", nargs="+", default=[*PREPROCESS_CASES, *EXTRA_CASES])
    parser.add_argument("--configs", nargs="+", choices=list(CONFIGS), default=list(CONFIGS))
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--regrade", action="store_true", help="rescore an existing root without running agents")
    args = parser.parse_args()
    if args.regrade:
        for result in regrade(args.root):
            print(json.dumps({k: result.get(k) for k in ("config", "case", "repeat", "passed", "original_passed")}, ensure_ascii=False))
        return
    results = []
    for repeat in range(1, args.repeats + 1):
        for number, case_name in enumerate(args.cases):
            # Alternate which configuration runs first so ordering effects cancel across repeats.
            order = args.configs if (repeat + number) % 2 else list(reversed(args.configs))
            for config in order:
                result = run(args.root, config, case_name, repeat, number)
                results.append(result)
                print(json.dumps({k: result.get(k) for k in (
                    "config", "case", "repeat", "passed", "model_requests", "first_prompt_tokens",
                    "prompt_tokens", "tool_errors", "native_error", "error")}, ensure_ascii=False), flush=True)
                (args.root / "results.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
