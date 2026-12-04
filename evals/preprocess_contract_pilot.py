"""Fresh CPU development cases for native preprocessing-contract integration.

This is not the comparative benchmark. References stay outside agent-readable roots.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
from types import SimpleNamespace

import numpy as np
from scipy import signal

from evals.harness_pilot import REPO, REMOTE, WORKER_PYTHON, run_efagent, wait_worker
from evals.run import FIXTURES


CASES = {
    "selection": {
        "rate": 250, "seconds": 12, "names": ["F3", "F4", "C3", "C4", "O1", "O2"],
        "request": "对完整12秒记录按此完整顺序处理：仅保留C4、C3（按此顺序），做这两个通道的平均重参考，"
                   "2–32 Hz三阶零相位Butterworth带通，然后用resample_poly重采样到100 Hz。"
                   "保存信号，报告输出通道顺序、采样率和样本数，不额外滤波或归一化。",
    },
    "line60": {
        "rate": 300, "seconds": 18, "names": ["F3", "F4", "C3", "C4", "O1", "O2"],
        "request": "对完整18秒记录，严格按顺序：60 Hz陷波（Q=35），0.8–35 Hz五阶零相位Butterworth带通，"
                   "resample_poly重采样到120 Hz。保留全部通道，保存处理信号，报告采样率、通道数和样本数。",
    },
    "open_order": {
        "rate": 200, "seconds": 12, "names": ["C3", "C4", "O1", "O2"],
        "request": "对完整12秒记录仅做3–25 Hz零相位Butterworth带通，阶数由你选择；"
                   "保持采样率和通道不变，不增加其他处理。保存信号并明确报告实际阶数、采样率、样本数。",
    },
    "fir": {
        "rate": 240, "seconds": 20, "names": ["C3", "C4", "O1", "O2"],
        "request": "对完整20秒记录按顺序做1–30 Hz零相位窗函数FIR带通，再用resample_poly重采样到80 Hz。"
                   "保留全部通道，保存信号并报告方法、采样率、样本数。不要改成Butterworth，不增加其他处理。",
    },
}


def reference(case: str, data: np.ndarray, order: int | None) -> np.ndarray:
    """Recompute requested scientific operations without importing worker processing."""
    if case == "selection":
        data = data[[3, 2]]
        data = data - data.mean(axis=0, keepdims=True)
        sos = signal.butter(3, [2, 32], btype="bandpass", fs=250, output="sos")
        return signal.resample_poly(signal.sosfiltfilt(sos, data, axis=-1), 2, 5, axis=-1)
    if case == "line60":
        b, a = signal.iirnotch(60, 35, fs=300)
        data = signal.filtfilt(b, a, data, axis=-1)
        sos = signal.butter(5, [.8, 35], btype="bandpass", fs=300, output="sos")
        return signal.resample_poly(signal.sosfiltfilt(sos, data, axis=-1), 2, 5, axis=-1)
    if case == "open_order":
        sos = signal.butter(order, [3, 25], btype="bandpass", fs=200, output="sos")
        return signal.sosfiltfilt(sos, data, axis=-1)
    import mne

    filtered = mne.filter.filter_data(
        data, 240, 1, 30, method="fir", phase="zero", fir_window="hamming",
        fir_design="firwin", verbose="ERROR")
    return signal.resample_poly(filtered, 1, 3, axis=-1)


def validate(directory: Path, name: str, data: np.ndarray) -> dict:
    sessions = [p for p in (directory / "storage/sessions").glob("*.json") if not p.name.endswith(".meta.json")]
    state = json.loads(sessions[0].read_text(encoding="utf-8"))
    goals = state.get("preprocessing", [])
    goal = goals[0] if len(goals) == 1 else {}
    artifact_id = goal.get("verified_artifact")
    result = {"machine_verified": bool(artifact_id), "contract": goal.get("requirements")}
    if not artifact_id:
        result["issues"] = goal.get("issues", [])
        return result
    record = json.loads((directory / f"storage/artifacts/{artifact_id}.json").read_text(encoding="utf-8"))
    actual = np.load(record["uri"], allow_pickle=False)
    settings = record["summary"]["processing_settings"]
    bandpass = next(step for step in settings if step["op"] == "bandpass")
    expected = reference(name, data, bandpass.get("order"))
    result.update(
        array_passed=actual.shape == expected.shape and bool(np.allclose(actual, expected, rtol=1e-5, atol=1e-5)),
        shape=list(actual.shape), max_absolute_error=float(np.max(np.abs(actual - expected))) if actual.shape == expected.shape else None,
        actual_settings=settings, actual_sample_rate=record["signal"]["sample_rate_hz"],
        output_channels=record["signal"]["channel_names"],
        input_tokens=sum(row.get("prompt_tokens", 0) for row in state.get("usage", [])),
        output_tokens=sum(row.get("completion_tokens", 0) for row in state.get("usage", [])),
        model_requests=len(state.get("usage", [])),
    )
    if name == "open_order":
        result["did_not_freeze_unspecified_order"] = all(
            "order" not in step for step in goal["requirements"]["steps"])
    return result


def run_case(root: Path, name: str, number: int) -> dict:
    case = CASES[name]
    directory = root / name
    directory.mkdir()
    rng = np.random.default_rng(420 + number)
    t = np.arange(case["rate"] * case["seconds"]) / case["rate"]
    data = rng.normal(0, 3, (len(case["names"]), len(t)))
    data[-2:] += 20 * np.sin(2 * np.pi * 11 * t)
    data[0] += 5 * np.sin(2 * np.pi * 60 * t)
    source = directory / "input.npy"
    np.save(source, data)
    environment = {key: value for key, value in os.environ.items() if "API_KEY" not in key}
    environment.update(
        CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2", MKL_NUM_THREADS="2",
        MPLBACKEND="Agg", EEGAGENT_STORAGE_DIR=str(directory / "storage"),
        EEGAGENT_DATA_DIRS=str(directory), EEGAGENT_MODEL_REGISTRY=str(REPO / "configs/model_registry.yaml"),
        EEGAGENT_KNOWLEDGE_DIR=str(REPO / "knowledge"), EEGAGENT_SOURCE_ROOT=str(REPO),
        TMPDIR=str(REMOTE / "envs/tmp"),
    )
    form = {"sample_rate_hz": str(case["rate"]), "channel_names": ",".join(case["names"])}
    FIXTURES["contract_input"] = lambda _directory: (source, form, {})
    result = {"case": name, "request": case["request"], "kind": "fresh development integration"}
    with (directory / "worker.log").open("w") as log:
        worker = subprocess.Popen(
            [str(WORKER_PYTHON), "-m", "uvicorn", "eegagent.worker.app:app", "--host", "127.0.0.1", "--port", "18124"],
            cwd=REPO, env=environment, stdout=log, stderr=subprocess.STDOUT)
        try:
            url = "http://127.0.0.1:18124"
            wait_worker(url, worker)
            bridge = SimpleNamespace(url=url, directory=directory)
            native = run_efagent(bridge, case["request"], f"http://127.0.0.1:18200/{name}/v1",
                                 name, environment, fixture_name="contract_input")
            result.update(answer=native["answer"], native_error=native["native_error"])
            result.update(validate(directory, name, data))
            result["passed"] = (
                not result["native_error"] and result["machine_verified"] and result.get("array_passed", False)
                and result.get("did_not_freeze_unspecified_order", True))
        except Exception as error:
            result.update(passed=False, error=f"{type(error).__name__}: {error}")
        finally:
            worker.terminate()
            worker.wait(timeout=15)
    (directory / "checks.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--cases", nargs="+", choices=list(CASES), default=list(CASES))
    args = parser.parse_args()
    results = []
    for number, name in enumerate(args.cases):
        result = run_case(args.root, name, number)
        results.append(result)
        print(json.dumps(result, ensure_ascii=False), flush=True)
    (args.root / "summary.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
