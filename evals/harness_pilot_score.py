"""Independent numeric checks on saved development-pilot deliverables."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.integrate import trapezoid
from scipy.signal import butter, filtfilt, iirnotch, resample_poly, sosfiltfilt, welch

from evals.harness_pilot import ROOT


def records(directory: Path) -> list[dict]:
    output = []
    for path in (directory / "storage/artifacts").glob("*.json"):
        record = json.loads(path.read_text())
        if "artifact_id" in record:
            output.append(record)
    return output


def preprocessing_check(directory: Path, artifacts: list[dict]) -> dict:
    data = np.load(directory / "input.npy", allow_pickle=False)
    b, a = iirnotch(50, 30, fs=250)
    expected = resample_poly(sosfiltfilt(
        butter(4, [1, 40], btype="bandpass", fs=250, output="sos"),
        filtfilt(b, a, data, axis=-1), axis=-1), 1, 2, axis=-1)
    paths = [Path(r["uri"]) for r in artifacts if r.get("kind") == "normalized_signal"]
    paths.extend(directory.glob("runs/**/workspace/**/*.npy"))
    checks = []
    for path in paths:
        measured = np.load(path, allow_pickle=False)
        if measured.shape != expected.shape:
            continue
        checks.append({
            "path": str(path), "shape": list(measured.shape),
            "max_absolute_error": float(np.max(np.abs(measured - expected))),
            "passed": bool(np.allclose(measured, expected, rtol=1e-5, atol=1e-5)),
        })
    return {"array_passed": any(c["passed"] for c in checks), "candidates": checks}


def features_check(directory: Path, artifacts: list[dict]) -> list[dict]:
    by_id = {r["artifact_id"]: r for r in artifacts}
    checks = []
    for record in artifacts:
        if record.get("kind") != "features" or "bandpower" not in record.get("summary", {}).get("features", []):
            continue
        summary = record["summary"]
        windows_record = by_id[summary["windows_id"]]
        windows = json.loads(Path(windows_record["uri"]).read_text())
        source = windows["source"]
        if source.startswith("art_"):
            source_record = by_id[source]
            data = np.load(source_record["uri"], allow_pickle=False)
            names = source_record["signal"]["channel_names"]
        else:
            manifest = json.loads((directory / "storage/manifests" / (source + ".json")).read_text())
            data = np.load(manifest["source_path"], allow_pickle=False)
            names = manifest["channel_names"]
        data = data[[names.index(name) for name in summary["channel_names"]]]
        rate = windows["sample_rate_hz"]
        nper = round(rate / summary["psd_resolution_hz"])
        settings = summary.get("measurement_settings", {}).get("welch", {})
        powers, spectra = [], []
        for window in windows["windows"]:
            block = data[:, window["start_sample"]:window["end_sample"]]
            frequency, psd = welch(block, fs=rate, nperseg=nper,
                                   window=settings.get("window", "hamming"), axis=-1)
            spectra.append(psd)
            bands = []
            for name in summary["band_names"]:
                low, high = summary["bands"][name]
                selected = (frequency >= low) & (frequency <= high)
                bands.append(trapezoid(psd[:, selected], frequency[selected], axis=-1))
            powers.append(np.stack(bands, axis=-1))
        expected = np.asarray(powers)
        with np.load(record["uri"], allow_pickle=False) as measured:
            actual = measured["bandpower"]
            array_ok = np.allclose(actual, expected, rtol=1e-5, atol=1e-6)
            spectrum_ok = ("psd_mean" in measured and
                           np.allclose(measured["psd_mean"], np.mean(spectra, axis=0),
                                       rtol=1e-5, atol=1e-6))
        mean = expected.mean(axis=(0, 1))
        relative = mean / mean.sum()
        summary_ok = all(
            np.isclose(summary["relative_bandpower"][name], relative[index], atol=5.1e-5)
            for index, name in enumerate(summary["band_names"]))
        checks.append({
            "artifact_id": record["artifact_id"], "n_windows": len(windows["windows"]),
            "max_absolute_error": float(np.max(np.abs(actual - expected))),
            "array_passed": bool(array_ok), "psd_passed": bool(spectrum_ok),
            "relative_summary_passed": bool(summary_ok),
            "dominant_band": summary["band_names"][int(np.argmax(mean))],
            "span_s": [windows["windows"][0]["start_s"], windows["windows"][-1]["end_s"]],
        })
    return checks


def plot_peak_checks(directory: Path, artifacts: list[dict]) -> list[dict]:
    checks = []
    for record in artifacts:
        summary = record.get("summary", {})
        if record.get("kind") != "plot" or summary.get("kind") != "psd":
            continue
        source = record["provenance"]["params"]["source"]
        if not source.startswith("sig_"):
            continue
        manifest = json.loads((directory / "storage/manifests" / (source + ".json")).read_text())
        data = np.load(manifest["source_path"], allow_pickle=False)
        rate = manifest["sample_rate_hz"]
        start, end = record["time_range_s"]
        data = data[:, round(start * rate):round(end * rate)]
        data = data[[manifest["channel_names"].index(name) for name in summary["channels_shown"]]]
        config = summary["measurement_settings"]["welch"]
        frequencies, density = welch(
            data, fs=rate, nperseg=config["nperseg"], noverlap=config["noverlap"],
            window=config["window"], axis=-1)
        low, high = summary["frequency_range_hz"]
        selected = (frequencies >= low) & (frequencies <= high)
        expected = round(float(frequencies[selected][np.argmax(density[:, selected].mean(axis=0))]), 2)
        per_channel = frequencies[selected][np.argmax(density[:, selected], axis=1)]
        observed = [row["peak_hz"] for row in summary["channel_peaks_shown"]]
        checks.append({
            "artifact_id": record["artifact_id"], "expected_peak_hz": expected,
            "reported_peak_hz": summary["peak_hz"], "span_s": [start, end],
            "peak_passed": bool(np.isclose(expected, summary["peak_hz"])),
            "channel_peaks_passed": bool(np.allclose(per_channel, observed, atol=0.005)),
        })
    return checks


def main() -> None:
    results = []
    for path in sorted(ROOT.glob("*/result.json")):
        directory = path.parent
        result = json.loads(path.read_text())
        artifacts = records(directory)
        check = {
            "run": directory.name, "framework": result["framework"], "task": result["task"],
            "status": result["status"], "error": result.get("error"),
            "seconds": result["seconds"], "answer": result.get("answer", ""),
            "figures": [str(p) for p in directory.rglob("*.png")],
        }
        if result["task"] == "preprocess":
            check["numeric"] = preprocessing_check(directory, artifacts)
        elif result["task"] == "psd":
            check["numeric"] = features_check(directory, artifacts)
            check["psd_plot_peaks"] = plot_peak_checks(directory, artifacts)
        results.append(check)
    (ROOT / "independent_checks.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    for result in results:
        print(result["run"], result["status"], json.dumps(result.get("numeric"), ensure_ascii=False),
              "figures", len(result["figures"]))


if __name__ == "__main__":
    main()
