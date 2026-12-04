"""Signal processing tools: preprocess, segment_signal, extract_features.

All functions are deterministic, take manifest/artifact ids, and write artifacts. Nothing here
interprets results; interpretation is the model's job with the skill's knowledge.
"""

from __future__ import annotations

import json
import math
import re
from fractions import Fraction

import numpy as np
from scipy import signal as sps
from scipy import stats as spstats

from eegagent.core.segment import WindowPolicy, plan_windows, _uniform_indices
from eegagent.worker.signals import (amplitude_unit, amplitude_unit_source, analysis_context, analysis_from_geometry,
                                    events_for_source, resolve_channel_types, resolve_signal, signal_metadata, time_coordinates)
from eegagent.worker.store import artifact_payload_path, load_artifact, load_manifest, make_artifact_id, resolve_inside_storage, save_artifact, sha256_of_file

VERSION = "1.3"
PREPROCESS_VERSION = "1.5"
FEATURE_VERSION = "1.6"

BANDS = {
    "standard": {"delta": (0.5, 4), "theta": (4, 8), "alpha": (8, 13), "beta": (13, 30), "gamma": (30, 50)},
    "camer_5band": {"delta": (0.5, 4), "theta": (4, 8), "alpha": (8, 14), "beta": (14, 30), "gamma": (30, 50)},
    "torcheeg_4band": {"theta": (4, 8), "alpha": (8, 14), "beta": (14, 31), "gamma": (31, 49)},
}

ASYM_PAIRS = [("F3", "F4"), ("F7", "F8"), ("AF3", "AF4"), ("FC5", "FC6"), ("C3", "C4"), ("T7", "T8"), ("CP5", "CP6"),
              ("P3", "P4"), ("P7", "P8"), ("O1", "O2")]
FRONTAL_ASYM_PAIRS = {("F3", "F4"), ("F7", "F8"), ("AF3", "AF4")}


def _norm(name: str) -> str:
    return name.strip().replace("EEG ", "").replace("-REF", "").replace("-LE", "").upper()


def save_signal(art_id: str, data: np.ndarray, sr: float, names: list[str], types: list[str], *, source_manifest_ids: list[str],
                parents: list[str], steps: list[str], summary: dict, params: dict, created_by: str, time_offset_s: float = 0.0,
                signal_kind: str = "continuous", segments: list[dict] | None = None, events: list[dict] | None = None) -> dict:
    """Persist a normalized_signal artifact (µV float32 .npy + record). Shared by preprocess, clean_artifacts, eeg.save_raw."""
    path = artifact_payload_path(art_id, "npy")
    arr_f32 = np.asarray(data, dtype=np.float32)
    np.save(path, arr_f32)
    with open(path, "rb") as saved_file:
        saved = np.load(saved_file, allow_pickle=False)
    saved_checks = {
        "shape": list(saved.shape), "shape_matches": saved.shape == data.shape,
        "finite": bool(np.isfinite(saved).all()), "dtype": str(saved.dtype),
        "sha256": sha256_of_file(path),
    }
    duration = data.shape[1] / sr
    segments = segments if segments is not None else [{"start_sample": 0, "end_sample": data.shape[1],
                                                       "original_start_s": float(time_offset_s),
                                                       "original_end_s": float(time_offset_s) + duration}]
    signal = {"kind": signal_kind, "sample_rate_hz": sr, "channel_names": list(names), "channel_types": list(types),
              "amplitude_unit": amplitude_unit(steps), "amplitude_unit_source": amplitude_unit_source(steps), "segments": segments}
    if signal_kind == "continuous" and len(segments) == 1:
        signal["time_offset_s"] = float(segments[0]["original_start_s"])
    if events is not None:
        signal["events"] = events
    return save_artifact({
        "artifact_id": art_id,
        "kind": "normalized_signal",
        "uri": str(path),
        "media_type": "application/x-npy",
        "source_manifest_ids": source_manifest_ids,
        "parent_artifact_ids": parents,
        "time_range_s": [0.0, round(duration, 3)],
        "shape": list(data.shape),
        "signal": signal,
        "analysis": analysis_from_geometry(art_id, signal),
        "summary": {"n_channels": data.shape[0], "sample_rate_hz": sr, "duration_s": round(duration, 3),
                    "amplitude_unit": amplitude_unit(steps), "amplitude_unit_source": amplitude_unit_source(steps),
                    "amplitude_unit_estimated": amplitude_unit_source(steps) in ("inferred", "format_assumption"),
                    "saved_signal_checks": saved_checks, **summary},
        "provenance": {"created_by": created_by, "params": params, "steps": steps},
    })


# ================================================================ preprocess

def preprocess(source_id: str, steps: list[dict]) -> dict:
    data, sr, names, prov, src_manifests = resolve_signal(source_id)
    types = resolve_channel_types(source_id, names)
    geometry = signal_metadata(source_id)
    segments = geometry["segments"]
    events = events_for_source(source_id)
    data = np.array(data, dtype=float, copy=True)
    applied: list[str] = []
    notes: list[str] = []
    effective: list[dict] = []

    for st in steps:
        op = st.get("op")
        setting = dict(st, input_sample_rate_hz=sr)
        if op == "pick_eeg":
            keep = [i for i, t in enumerate(types) if t == "eeg"]
            if not keep:
                raise ValueError("pick_eeg：没有 EEG 类型的通道")
            dropped = [f"{names[i]}({types[i]})" for i in range(len(names)) if i not in keep]
            data, names, types = data[keep], [names[i] for i in keep], [types[i] for i in keep]
            applied.append("pick_eeg")
            if dropped:
                notes.append(f"去除非 EEG 通道：{', '.join(dropped)}")
        elif op == "pick_channels":
            from eegagent.worker.channels import normalize_channel
            req_ch = st.get("channels", [])
            want_norm = [normalize_channel(c) for c in req_ch]
            idx = []
            for wn in want_norm:
                matched = [i for i, n in enumerate(names) if normalize_channel(n) == wn and i not in idx]
                if matched:
                    idx.append(matched[0])
            if not idx:
                raise ValueError(f"pick_channels：没有匹配的通道 {req_ch}")
            if len(idx) < len(want_norm):
                missing = [c for c, wn in zip(req_ch, want_norm) if not any(normalize_channel(names[i]) == wn for i in idx)]
                raise ValueError(f"pick_channels：以下请求通道不存在 {missing}")
            data, names, types = data[idx], [names[i] for i in idx], [types[i] for i in idx]
            applied.append("pick_channels")
            setting["channels"] = list(names)
        elif op == "crop":
            total_s = data.shape[1] / sr
            raw_s0 = st.get("start_s", st.get("crop_start_s"))
            raw_s1 = st.get("end_s", st.get("crop_end_s"))
            s0 = 0.0 if raw_s0 is None else float(raw_s0)
            s1 = total_s if raw_s1 is None else float(raw_s1)
            if s0 < 0 or s1 > total_s + 1e-9 or s0 >= s1:
                raise ValueError(f"crop 时间范围 {s0:g}–{s1:g} s 超出信号时长 {total_s:.3f} s")
            a0, b0 = round(s0 * sr), min(data.shape[1], round(s1 * sr))
            if b0 <= a0:
                raise ValueError("crop 截取范围不足一个采样点")
            pieces, transformed, mapped_events, cursor = [], [], [], 0
            for segment in segments:
                sa = max(a0, segment["start_sample"])
                sb = min(b0, segment["end_sample"])
                if sb <= sa:
                    continue
                piece = data[:, sa:sb]
                shift_s = (sa - segment["start_sample"]) / sr
                orig_start = segment["original_start_s"] + shift_s
                orig_end = orig_start + (sb - sa) / sr
                updated = dict(segment, start_sample=cursor, end_sample=cursor + (sb - sa),
                               original_start_s=orig_start, original_end_s=orig_end)
                if "epoch_tmin_s" in updated:
                    updated["epoch_tmin_s"] += shift_s
                transformed.append(updated)
                pieces.append(piece)
                for event in events:
                    if sa / sr <= event["onset_s"] < sb / sr:
                        mapped_events.append(dict(event, onset_s=cursor / sr + event["onset_s"] - sa / sr))
                cursor += sb - sa
            if not pieces:
                raise ValueError(f"crop 时间范围 {s0:g}–{s1:g} s 内无有效连续段样本")
            data, segments, events = np.concatenate(pieces, axis=1), transformed, mapped_events
            actual_s0, actual_s1 = a0 / sr, b0 / sr
            applied.append(f"crop_{actual_s0:g}_{actual_s1:g}")
            setting.update(start_s=actual_s0, end_s=actual_s1, start_sample=a0, end_sample=b0,
                           actual_duration_s=data.shape[1] / sr, baseline_subtracted=False,
                           boundary_policy="slice without baseline subtraction; preserve original recording coordinates")
        elif op == "rereference":
            method = {"average": "car", "avg": "car", "common_average": "car"}.get(st.get("method", "car"), st.get("method", "car"))
            if method not in ("car", "channel"):
                raise ValueError(f"未知重参考方法：{method}；可用 car（平均参考，也可写 average）或 channel")
            eeg = [i for i, t in enumerate(types) if t == "eeg"]
            if not eeg:
                raise ValueError("rereference：没有 EEG 类型的通道")
            if method == "car":
                data[eeg] = data[eeg] - data[eeg].mean(axis=0, keepdims=True)
                applied.append("rereference_car")
            else:
                ref = _norm(st.get("channel", ""))
                try:
                    j = [_norm(n) for n in names].index(ref)
                except ValueError as exc:
                    raise ValueError(f"rereference：参考通道 {st.get('channel')} 不存在") from exc
                data[eeg] = data[eeg] - data[j : j + 1]
                applied.append(f"rereference_{ref}")
            setting["method"] = method
        elif op == "notch":
            f0 = float(st.get("freq", 50))
            q = float(st.get("q", 30))
            if f0 >= sr / 2:
                raise ValueError(f"notch {f0} Hz 超过 Nyquist {sr / 2} Hz")
            b, a = sps.iirnotch(f0, q, fs=sr)
            volt = _volt_rows(types)
            for segment in segments:
                a0, b0 = segment["start_sample"], segment["end_sample"]
                data[volt, a0:b0] = sps.filtfilt(b, a, data[volt, a0:b0], axis=1)
            applied.append(f"notch_{int(f0)}")
            setting.update(freq_hz=f0, q=q, implementation="scipy filtfilt", boundary_policy="independent continuous segments")
        elif op == "bandpass":
            lo, hi = float(st.get("low", 0.5)), float(st.get("high", 50))
            order = int(st.get("order", 4))
            method = st.get("method", "iir")
            if method not in ("iir", "fir"):
                raise ValueError(f"未知滤波方法：{method}；零相位 Butterworth 使用 method='iir'（默认），"
                                 "由 scipy butter + sosfiltfilt 实现，阶数用 order 指定；"
                                 "method='fir' 是不同的窗函数 FIR 算法，不能替代用户指定的 Butterworth")
            if method == "fir" and "order" in st:
                raise ValueError("FIR 不接受 order：当前实现使用自动长度的窗函数滤波器。"
                                 "需要指定阶数的零相位 Butterworth 请用 method='iir' 和 order；不能静默改成 FIR")
            if hi >= sr / 2:
                hi = sr / 2 - 0.5
                notes.append(f"带通上限超过 Nyquist，已降到 {hi} Hz")
            if lo <= 0 or lo >= hi:
                raise ValueError(f"bandpass 频带无效：{lo}–{hi} Hz")
            volt = _volt_rows(types)
            if method == "fir":  # EEGLAB pop_eegfiltnew / MNE default: windowed-sinc FIR, zero phase
                import mne

                for segment in segments:
                    a, b = segment["start_sample"], segment["end_sample"]
                    data[volt, a:b] = mne.filter.filter_data(data[volt, a:b], sr, lo, hi, method="fir", phase="zero",
                                                            fir_window="hamming", fir_design="firwin", verbose="ERROR")
                applied.append(f"bandpass_{lo:g}_{hi:g}_fir")
            else:
                sos = sps.butter(order, [lo, hi], btype="bandpass", fs=sr, output="sos")
                for segment in segments:
                    a, b = segment["start_sample"], segment["end_sample"]
                    data[volt, a:b] = sps.sosfiltfilt(sos, data[volt, a:b], axis=1)
                applied.append(f"bandpass_{lo:g}_{hi:g}")
            setting.update(low_hz=lo, high_hz=hi, method=method, order=order if method == "iir" else None,
                           phase="zero", boundary_policy="independent continuous segments")
            if method == "fir":
                setting.update(fir_window="hamming", fir_design="firwin", filter_length="auto", pad="reflect_limited")
        elif op in ("highpass", "lowpass"):
            raw_fc = st.get("freq", st.get("freq_hz"))
            if raw_fc is None:
                raw_fc = st.get("low", st.get("low_hz")) if op == "highpass" else st.get("high", st.get("high_hz"))
            cutoff = float(raw_fc if raw_fc is not None else (0.5 if op == "highpass" else 45.0))
            order = int(st.get("order", 4))
            method = st.get("method", "iir")
            if method not in ("iir", "fir"):
                raise ValueError(f"未知滤波方法：{method}；可用 iir（默认零相位 Butterworth）或 fir")
            if method == "fir" and "order" in st:
                raise ValueError("FIR 不接受 order：当前实现使用自动长度的窗函数滤波器")
            if cutoff <= 0 or cutoff >= sr / 2:
                raise ValueError(f"{op} 截止频率 {cutoff:g} Hz 超出有效范围 (0, {sr / 2:g}) Hz")
            volt = _volt_rows(types)
            if method == "fir":
                import mne
                l_freq = cutoff if op == "highpass" else None
                h_freq = cutoff if op == "lowpass" else None
                for segment in segments:
                    a, b = segment["start_sample"], segment["end_sample"]
                    data[volt, a:b] = mne.filter.filter_data(data[volt, a:b], sr, l_freq, h_freq, method="fir",
                                                            phase="zero", fir_window="hamming", fir_design="firwin", verbose="ERROR")
                applied.append(f"{op}_{cutoff:g}_fir")
            else:
                sos = sps.butter(order, cutoff, btype="highpass" if op == "highpass" else "lowpass", fs=sr, output="sos")
                for segment in segments:
                    a, b = segment["start_sample"], segment["end_sample"]
                    data[volt, a:b] = sps.sosfiltfilt(sos, data[volt, a:b], axis=1)
                applied.append(f"{op}_{cutoff:g}")
            setting.update(cutoff_hz=cutoff, low_hz=cutoff if op == "highpass" else None,
                           high_hz=cutoff if op == "lowpass" else None, method=method,
                           order=order if method == "iir" else None, phase="zero",
                           boundary_policy="independent continuous segments")
        elif op == "resample":
            target = float(st.get("target_hz"))
            if target <= 0:
                raise ValueError("resample 需要 target_hz")
            if abs(target - sr) > 1e-6:
                ratio = (Fraction(str(target)) / Fraction(str(sr))).limit_denominator(100000)
                up, down = ratio.numerator, ratio.denominator
                pieces, transformed, mapped_events, cursor = [], [], [], 0
                next_sr = sr * up / down
                for segment in segments:
                    a, b = segment["start_sample"], segment["end_sample"]
                    piece = sps.resample_poly(data[:, a:b], up, down, axis=1)
                    transformed.append(dict(segment, start_sample=cursor, end_sample=cursor + piece.shape[1],
                                            original_end_s=segment.get("original_end_s", segment["original_start_s"] + (b-a)/sr)))
                    pieces.append(piece)
                    for event in events:
                        if a/sr <= event["onset_s"] < b/sr:
                            mapped_events.append(dict(event, onset_s=cursor/next_sr + event["onset_s"] - a/sr))
                    cursor += piece.shape[1]
                data, segments, events = np.concatenate(pieces, axis=1), transformed, mapped_events
                sr = next_sr
            applied.append(f"resample_{target:g}")
            setting.update(output_sample_rate_hz=sr, implementation="scipy resample_poly", window=["kaiser", 5.0],
                           padtype="constant", boundary_policy="independent continuous segments")
        elif op == "remove_baseline":
            secs = float(st.get("seconds", 3))
            n = int(secs * sr)
            if n <= 0 or any(n >= segment["end_sample"] - segment["start_sample"] for segment in segments):
                raise ValueError("remove_baseline 的 seconds 超出某个连续段/epoch的长度")
            volt = _volt_rows(types)
            pieces, transformed, mapped_events, cursor = [], [], [], 0
            drop = bool(st.get("drop", True))
            for segment in segments:
                a, b = segment["start_sample"], segment["end_sample"]
                data[volt, a:b] -= data[volt, a:a+n].mean(axis=1, keepdims=True)
                piece = data[:, a+n:b] if drop else data[:, a:b]
                updated = dict(segment, start_sample=cursor, end_sample=cursor + piece.shape[1])
                if drop:
                    updated["original_start_s"] += n / sr
                    if "epoch_tmin_s" in updated:
                        updated["epoch_tmin_s"] += n / sr
                transformed.append(updated)
                pieces.append(piece)
                cut = n if drop else 0
                for event in events:
                    if (a+cut)/sr <= event["onset_s"] < b/sr:
                        mapped_events.append(dict(event, onset_s=(cursor-a-cut)/sr + event["onset_s"]))
                cursor += piece.shape[1]
            data, segments, events = np.concatenate(pieces, axis=1), transformed, mapped_events
            if drop:
                notes.append(f"每个连续段/epoch分别去除前 {n/sr:g} s baseline，保留各段原始时间关系")
            applied.append(f"remove_baseline_{secs:g}")
            setting.update(samples=n, actual_seconds=n/sr, drop=drop, boundary_policy="each continuous segment / epoch separately")
        elif op == "normalize":
            method = st.get("method", "zscore")
            if method not in ("zscore", "minmax"):
                raise ValueError(f"未知归一化方法：{method}；可用 zscore 或 minmax")
            volt = _volt_rows(types)
            x = data[volt]
            if method == "zscore":
                sd = x.std(axis=1, keepdims=True)
                sd[sd == 0] = 1.0
                data[volt] = (x - x.mean(axis=1, keepdims=True)) / sd
            else:
                mn, mx = x.min(axis=1, keepdims=True), x.max(axis=1, keepdims=True)
                rng = np.where(mx - mn == 0, 1.0, mx - mn)
                data[volt] = (x - mn) / rng
            applied.append(f"normalize_{method}")
            setting["method"] = method
        else:
            raise ValueError(f"未知预处理步骤 op={op}")
        effective.append(setting)

    art_id = make_artifact_id("preprocess", PREPROCESS_VERSION, {"source": source_id, "steps": steps})
    record = save_signal(art_id, data, sr, names, types, source_manifest_ids=src_manifests,
                         parents=[source_id] if source_id.startswith("art_") else [], steps=prov + applied,
                         summary={"steps": applied, "notes": notes, "processing_settings": effective}, params={"source": source_id, "steps": steps},
                         created_by=f"preprocess@{PREPROCESS_VERSION}", signal_kind=geometry["kind"], segments=segments, events=events)
    with open(record["uri"], "rb") as saved_file:
        saved = np.load(saved_file, allow_pickle=False)
    record["summary"]["saved_signal_checks"] = {
        "shape": list(saved.shape), "shape_matches": saved.shape == data.shape,
        "finite": bool(np.isfinite(saved).all()), "dtype": str(saved.dtype),
        "sha256": sha256_of_file(artifact_payload_path(art_id, "npy")),
    }
    save_artifact(record)
    return {"status": "ok", "artifact": _public(record), "summary": record["summary"]}


def _volt_rows(types: list[str]) -> list[int]:
    """Rows that hold voltages (EEG/EOG/ECG/EMG); trigger and misc channels are never filtered or rescaled."""
    from eegagent.worker.channels import VOLT_TYPES

    rows = [i for i, t in enumerate(types) if t in VOLT_TYPES]
    return rows or list(range(len(types)))


# ================================================================ segment

def segment_signal(source_id: str, window_s: float, stride_s: float | None = None, partial: str = "drop",
                   max_windows: int | None = None, start_s: float | None = None, end_s: float | None = None) -> dict:
    data, sr, names, prov, src_manifests = resolve_signal(source_id)
    total = data.shape[1] / sr
    s0 = float(start_s or 0.0)
    s1 = float(end_s) if end_s is not None else total
    if s0 < 0 or s1 > total + 1e-9 or s0 >= s1:
        raise ValueError(f"时间范围 {s0}–{s1} s 超出信号时长 {total:.3f} s")
    stride = float(stride_s) if stride_s is not None else float(window_s)
    if window_s <= 0 or stride <= 0 or partial not in ("drop", "keep", "pad"):
        raise ValueError("window_s 和 stride_s 须为正数，partial 须为 drop / keep / pad")
    geometry = signal_metadata(source_id)
    rows = []
    for si, segment in enumerate(geometry["segments"]):
        seg_start = max(round(s0 * sr), segment["start_sample"])
        seg_end = min(round(s1 * sr), segment["end_sample"])
        if seg_end <= seg_start:
            continue
        wins = plan_windows((seg_end - seg_start) / sr, WindowPolicy(float(window_s), stride, partial=partial))
        for w in wins:
            a = seg_start + int(round(w.start_s * sr))
            b = min(seg_end, seg_start + int(round(w.end_s * sr)))
            rows.append({"start_s": a / sr, "end_s": b / sr, "start_sample": a, "end_sample": b,
                         "segment_index": si, "pad_right_samples": int(round(w.pad_right_s * sr)),
                         **time_coordinates(segment, a / sr, b / sr, sr)})
    rows = [dict(rows[i], index=j) for j, i in enumerate(_uniform_indices(len(rows), max_windows or 0))]
    first_orig = rows[0].get("original_time_range_s") if rows else None
    last_orig = rows[-1].get("original_time_range_s") if rows else None
    first_window_s = [round(float((first_orig or [rows[0]["start_s"], rows[0]["end_s"]])[0]), 4),
                      round(float((first_orig or [rows[0]["start_s"], rows[0]["end_s"]])[1]), 4)] if rows else None
    last_window_s = [round(float((last_orig or [rows[-1]["start_s"], rows[-1]["end_s"]])[0]), 4),
                     round(float((last_orig or [rows[-1]["start_s"], rows[-1]["end_s"]])[1]), 4)] if rows else None
    actual_covered_s = [first_window_s[0], last_window_s[1]] if rows else None
    support = {"window_s": float(window_s), "stride_s": stride, "partial": partial,
               "max_windows": max_windows, "n_windows": len(rows), "n_segments": len(geometry["segments"]),
               "first_window_s": first_window_s, "last_window_s": last_window_s, "actual_covered_s": actual_covered_s,
               "boundary_policy": "windows never cross continuous-segment / epoch boundaries",
               "range_selection": "selected source range; actual support is recorded per window"}
    context = {**analysis_context(source_id, s0, s1), "window_support": support}
    art_id = make_artifact_id("segment_signal", VERSION, {"source": source_id, "window_s": window_s, "stride_s": stride,
                                                          "partial": partial, "max_windows": max_windows, "start_s": s0, "end_s": s1})
    path = artifact_payload_path(art_id, "json")
    path.write_text(json.dumps({"source": source_id, "sample_rate_hz": sr, "channel_names": names,
                               "signal_kind": geometry["kind"], "window_support": support, "windows": rows},
                               ensure_ascii=False), encoding="utf-8")
    record = save_artifact({
        "artifact_id": art_id, "kind": "windows", "uri": str(path), "media_type": "application/json",
        "source_manifest_ids": src_manifests, "parent_artifact_ids": [source_id] if source_id.startswith("art_") else [],
        "time_range_s": [round(s0, 3), round(s1, 3)], "shape": [len(rows)],
        "signal": geometry, "analysis": context,
        "summary": {"n_windows": len(rows), "window_s": window_s, "stride_s": stride, "covers_s": [round(s0, 3), round(s1, 3)],
                    "first_window_s": first_window_s, "last_window_s": last_window_s, "actual_covered_s": actual_covered_s,
                    "source": source_id, "boundary_policy": support["boundary_policy"]},
        "provenance": {"created_by": f"segment_signal@{VERSION}",
                       "params": {"source": source_id, "window_s": window_s, "stride_s": stride, "partial": partial, "max_windows": max_windows},
                       "steps": prov + [f"segment_{window_s:g}_{stride:g}"]},
    })
    return {
        "status": "ok",
        "artifact": _public(record),
        "summary": record["summary"],
        "next_step_hint": f"已生成窗口表 {art_id}（{len(rows)} 窗）；内置 extract_features 已原生支持 features=['bandpower', 'de', 'hjorth', 'asymmetry', 'connectivity']（其中 bandpower 同时返回绝对与相对功率，de 默认即 3 阶零相位 Butterworth + ddof=1 + bit，hjorth 含 activity/mobility/complexity）。请直接调用 extract_features(windows_id='{art_id}', channels=[...], features=[...], custom_bands=..., welch=...) 并可配合 export('csv')，无需手写 Welch/Butterworth/DE/Hjorth 脚本。",
    }


def load_windows(windows_id: str):
    rec = load_artifact(windows_id)
    if rec.get("kind") != "windows":
        raise ValueError(f"{windows_id} is kind={rec.get('kind')}, expected windows")
    payload = json.loads(resolve_inside_storage(rec["uri"]).read_text(encoding="utf-8"))
    data, sr, names, prov, src = resolve_signal(payload["source"])
    return rec, payload, data, sr, names, prov, src


# ================================================================ features

WELCH_WINDOWS = ("hamming", "hann", "blackman", "boxcar")
_BAND_NAME = re.compile(r"^[A-Za-z][A-Za-z0-9_]{0,23}$")


def _welch(seg: np.ndarray, sr: float, nper: int | None = None, noverlap: int | None = None, window: str = "hamming"):
    nper = nper or int(min(seg.shape[1], max(64, 2 * sr)))
    noverlap = nper // 2 if noverlap is None else noverlap
    freqs, psd = sps.welch(seg, fs=sr, nperseg=nper, noverlap=noverlap, nfft=nper, axis=1,
                          window=window, detrend="constant", scaling="density", average="mean")
    return freqs, psd


def _custom_band_map(custom_bands) -> dict[str, tuple[float, float]]:
    """User-specified bands are used exactly as written; invalid definitions fail instead of falling back."""
    if not isinstance(custom_bands, dict) or not 1 <= len(custom_bands) <= 10:
        raise ValueError("custom_bands 需要 1–10 个频带，例如 {\"alpha\": [8, 12]}")
    bands = {}
    for name, edges in custom_bands.items():
        if not isinstance(name, str) or not _BAND_NAME.match(name):
            raise ValueError(f"频带名 {name!r} 只能包含字母、数字和下划线，并以字母开头")
        if not isinstance(edges, (list, tuple)) or len(edges) != 2:
            raise ValueError(f"频带 {name} 需要 [下限, 上限] 两个数值")
        low, high = (float(edge) for edge in edges)
        if not (math.isfinite(low) and math.isfinite(high) and 0 <= low < high):
            raise ValueError(f"频带 {name} 的范围无效：{list(edges)}")
        bands[name] = (low, high)
    return bands


def _welch_settings(welch, sr: float, max_samples: int) -> tuple[int, int, str, str]:
    """Return nperseg, noverlap, window and whether the values were requested or the documented default."""
    if welch is None:
        nper = int(min(max(64, 2 * sr), max_samples))
        return nper, nper // 2, "hamming", "default"
    if not isinstance(welch, dict):
        raise ValueError("welch 需要对象，例如 {\"segment_s\": 2, \"overlap\": 0.5, \"window\": \"hamming\"}")
    unknown = set(welch) - {"segment_s", "overlap", "window", "nperseg", "noverlap"}
    if unknown:
        raise ValueError(f"welch 不支持参数 {sorted(unknown)}；可用 segment_s、overlap、nperseg、noverlap、window")
    window = welch.get("window", "hamming")
    if window not in WELCH_WINDOWS:
        raise ValueError(f"welch.window 需要是 {', '.join(WELCH_WINDOWS)} 之一")
    if welch.get("nperseg") is not None and welch.get("segment_s") is None:
        raw_nper = float(welch["nperseg"])
        if not math.isfinite(raw_nper) or int(round(raw_nper)) < 8:
            raise ValueError(f"welch.nperseg={welch['nperseg']} 不足 8 个采样点")
        nper = int(round(raw_nper))
        if nper > max_samples:
            raise ValueError(f"welch.nperseg={nper} 超过分析窗口长度 {max_samples} 个采样点（{max_samples / sr:g} s）；请减小 nperseg 或加长窗口")
    else:
        segment_s = float(welch.get("segment_s", min(max(64, 2 * sr), max_samples) / sr))
        nper = int(round(segment_s * sr))
        if not math.isfinite(segment_s) or nper < 8:
            raise ValueError(f"welch.segment_s={segment_s:g} 在 {sr:g} Hz 下不足 8 个采样点")
        if nper > max_samples:
            raise ValueError(f"welch.segment_s={segment_s:g} s 超过分析窗口长度 {max_samples / sr:g} s；请缩短子段或加长窗口")
    if welch.get("noverlap") is not None and welch.get("overlap") is None:
        raw_nov = float(welch["noverlap"])
        if not math.isfinite(raw_nov) or not (0 <= int(round(raw_nov)) < nper):
            raise ValueError(f"welch.noverlap={welch['noverlap']} 需要在 [0, nperseg) 即 [0, {nper}) 内")
        noverlap = int(round(raw_nov))
    else:
        overlap = float(welch.get("overlap", 0.5))
        if not (math.isfinite(overlap) and 0 <= overlap < 1):
            raise ValueError("welch.overlap 需要在 [0, 1) 内，表示相邻子段重叠比例")
        noverlap = min(int(nper * overlap), nper - 1)
    return nper, noverlap, window, "requested"


def welch_by_segments(data: np.ndarray, sr: float, segments: list[dict], start_sample: int = 0,
                      end_sample: int | None = None):
    """Pool actual Welch subwindows while preventing a subwindow from crossing a discontinuity."""
    end_sample = data.shape[1] if end_sample is None else end_sample
    bounds = [(max(start_sample, s["start_sample"]), min(end_sample, s["end_sample"])) for s in segments]
    bounds = [(a, b) for a, b in bounds if b > a]
    nper = int(min(max(64, 2 * sr), min(b-a for a, b in bounds)))
    if nper < 2:
        raise ValueError("所选连续段/epoch不足两个采样点，无法计算 Welch PSD")
    weight_sum, pooled = 0, None
    for a, b in bounds:
        frequencies, density = _welch(data[:, a:b], sr, nper)
        count = 1 + (b-a-nper) // (nper - nper // 2)
        pooled = density * count if pooled is None else pooled + density * count
        weight_sum += count
    settings = {"window": "hamming", "nperseg": nper, "segment_s": nper/sr, "noverlap": nper//2,
                "nfft": nper, "detrend": "constant", "scaling": "density", "average": "mean",
                "boundary_policy": "Welch subwindows never cross continuous-segment / epoch boundaries",
                "aggregation": "equal weight over actual Welch subwindows", "n_welch_segments": weight_sum,
                "n_continuous_segments": len(bounds)}
    return frequencies, pooled / weight_sum, settings


def _bandpower(freqs, psd, band):
    lo, hi = band
    m = (freqs >= lo) & (freqs <= hi)
    if np.count_nonzero(m) < 2:
        return np.full(psd.shape[0], np.nan)
    integrate = getattr(np, "trapezoid", None) or np.trapz
    return integrate(psd[:, m], freqs[m], axis=1)


def _de_log(var: np.ndarray, log_base: str = "2") -> np.ndarray:
    scaled = 2 * math.pi * math.e * np.maximum(var, 1e-12)
    if log_base == "e":
        return 0.5 * np.log(scaled)
    if log_base == "10":
        return 0.5 * np.log10(scaled)
    return 0.5 * np.log2(scaled)


def _de_filtfilt(seg: np.ndarray, sr: float, band, order=3, ddof: int = 1, log_base: str = "2"):
    lo, hi = band
    sos = sps.butter(order, [lo, hi], btype="bandpass", fs=sr, output="sos")
    x = sps.sosfiltfilt(sos, seg, axis=1)
    var = x.var(axis=1, ddof=ddof)
    return _de_log(var, log_base)


def _de_lfilter(seg: np.ndarray, sr: float, band, order=5, ddof: int = 0, log_base: str = "2"):
    lo, hi = band
    b, a = sps.butter(order, [lo, hi], btype="bandpass", fs=sr)
    x = sps.lfilter(b, a, seg, axis=1)
    var = x.var(axis=1, ddof=ddof)
    return _de_log(var, log_base)


def _hjorth(seg: np.ndarray):
    d1 = np.diff(seg, axis=1)
    d2 = np.diff(d1, axis=1)
    act = seg.var(axis=1)
    mob = np.sqrt(d1.var(axis=1) / np.maximum(act, 1e-12))
    comp = np.sqrt(d2.var(axis=1) / np.maximum(d1.var(axis=1), 1e-12)) / np.maximum(mob, 1e-12)
    return np.stack([act, mob, comp], axis=1)


_BANDPASS_STEP_RE = re.compile(r"^bandpass_([0-9]+(?:\.[0-9]+)?)_([0-9]+(?:\.[0-9]+)?)(?:_fir)?$")
_HIGHPASS_STEP_RE = re.compile(r"^highpass_([0-9]+(?:\.[0-9]+)?)(?:_fir)?$")
_LOWPASS_STEP_RE = re.compile(r"^lowpass_([0-9]+(?:\.[0-9]+)?)(?:_fir)?$")


def _confirmed_passband_limits(src_manifests: list[str], prov: list[str]) -> tuple[float | None, float | None]:
    low_lim: float | None = None
    high_lim: float | None = None
    for st in prov:
        m = _BANDPASS_STEP_RE.match(st)
        if m:
            lo, hi = float(m.group(1)), float(m.group(2))
            low_lim = lo if low_lim is None else max(low_lim, lo)
            high_lim = hi if high_lim is None else min(high_lim, hi)
        elif mh := _HIGHPASS_STEP_RE.match(st):
            lo = float(mh.group(1))
            low_lim = lo if low_lim is None else max(low_lim, lo)
        elif ml := _LOWPASS_STEP_RE.match(st):
            hi = float(ml.group(1))
            high_lim = hi if high_lim is None else min(high_lim, hi)
    for mid in src_manifests or ():
        try:
            manifest = load_manifest(mid)
        except Exception:
            continue
        prep = (manifest.get("metadata_evidence") or {}).get("preprocessing") or {}
        if prep.get("source") not in ("file_header", "user_confirmed"):
            continue
        val = prep.get("value")
        if val == "deap_official_preprocessed":
            low_lim = 4.0 if low_lim is None else max(low_lim, 4.0)
            high_lim = 45.0 if high_lim is None else min(high_lim, 45.0)
        elif isinstance(val, dict):
            bp = val.get("bandpass_hz")
            if isinstance(bp, list) and len(bp) == 2:
                low_lim = float(bp[0]) if low_lim is None else max(low_lim, float(bp[0]))
                high_lim = float(bp[1]) if high_lim is None else min(high_lim, float(bp[1]))
            if isinstance(val.get("highpass_hz"), (int, float)):
                hp = float(val["highpass_hz"])
                low_lim = hp if low_lim is None else max(low_lim, hp)
            if isinstance(val.get("lowpass_hz"), (int, float)):
                lp = float(val["lowpass_hz"])
                high_lim = lp if high_lim is None else min(high_lim, lp)
    return low_lim, high_lim


def extract_features(windows_id: str, features: list[str], bands: str = "standard", de_method: str = "libeer_filtfilt",
                     custom_bands: dict | None = None, welch: dict | None = None,
                     de_log_base: str = "2", de_ddof: int | None = None, de_order: int | None = None,
                     de_filter_scope: str = "window", channels: list[str] | None = None) -> dict:
    from eegagent.worker.channels import normalize_channel
    rec_w, payload, data, sr, names, prov, src = load_windows(windows_id)
    types = resolve_channel_types(payload["source"], names)
    all_names, all_types = list(names), list(types)
    eeg_indices = [i for i, kind in enumerate(types) if kind == "eeg"]
    excluded = [name for name, kind in zip(names, types) if kind != "eeg"]
    if not eeg_indices:
        raise ValueError("记录没有 EEG 通道，无法提取 EEG 特征")
    data, names = data[eeg_indices], [names[i] for i in eeg_indices]
    if excluded:
        prov = prov + ["pick_eeg"]
    if channels is not None:
        if not isinstance(channels, (list, tuple)) or not channels:
            raise ValueError("channels 不能为空；省略该参数表示使用全部 EEG 通道")
        eeg_norm_map: dict[str, int] = {}
        for i, n in enumerate(names):
            eeg_norm_map.setdefault(normalize_channel(n), i)
        non_eeg_norm = {normalize_channel(n): f"{n}({t})" for n, t in zip(all_names, all_types) if t != "eeg"}
        picked_idx: list[int] = []
        missing_ch: list[str] = []
        rejected_non_eeg: list[str] = []
        for req in channels:
            rn = normalize_channel(str(req))
            if rn in eeg_norm_map:
                ci = eeg_norm_map[rn]
                if ci not in picked_idx:
                    picked_idx.append(ci)
            elif rn in non_eeg_norm:
                rejected_non_eeg.append(non_eeg_norm[rn])
            else:
                missing_ch.append(str(req))
        if rejected_non_eeg:
            raise ValueError(f"extract_features 仅计算 EEG 通道，不能包含外周/非 EEG 通道：{', '.join(rejected_non_eeg)}")
        if missing_ch or not picked_idx:
            raise ValueError(f"请求的 EEG 通道不存在：{missing_ch or list(channels)}；可用 EEG 通道：{names}")
        data, names = data[picked_idx], [names[i] for i in picked_idx]
        prov = prov + ["pick_channels"]
    if "de" in features and de_method not in ("libeer_filtfilt", "torcheeg_var"):
        raise ValueError(f"未知 DE 方法：{de_method}")
    if "de" in features and de_log_base not in ("2", "e", "10"):
        raise ValueError("de_log_base 需要是 '2'（bit）、'e'（nat）或 '10'")
    if "de" in features and de_ddof is not None and de_ddof not in (0, 1):
        raise ValueError("de_ddof 需要是 0 或 1")
    if "de" in features and de_order is not None and (not isinstance(de_order, int) or de_order < 1):
        raise ValueError("de_order 需要是正整数")
    if "de" in features and de_filter_scope not in ("window", "continuous"):
        raise ValueError("de_filter_scope 需要是 'window' 或 'continuous'")
    effective_de_ddof = (0 if de_method == "torcheeg_var" else 1) if de_ddof is None else int(de_ddof)
    effective_de_order = (5 if de_method == "torcheeg_var" else 3) if de_order is None else int(de_order)
    de_unit_name = {"2": "bit", "e": "nat", "10": "hartley"}.get(de_log_base, "bit")
    if not features:
        raise ValueError("至少选择一种特征")
    custom = _custom_band_map(custom_bands) if custom_bands is not None else None
    if custom is not None:
        bands = "standard"
    else:
        if bands in ("custom", "custom_bands"):
            raise ValueError(f"bands={bands!r} 需要同时传入 custom_bands 对象，例如 {{\"alpha\": [8, 13]}}")
        if bands not in BANDS:
            raise ValueError(f"未知频带定义：{bands}")
    if custom is not None and "de" in features and de_method == "torcheeg_var":
        raise ValueError("torcheeg_var 的 DE 使用固定四频带；自定义频带请选 de_method=libeer_filtfilt")
    if custom is not None and "asymmetry" in features and "alpha" not in custom:
        raise ValueError("asymmetry 按 alpha 频带计算；custom_bands 需要包含名为 alpha 的频带")
    band_map = custom if custom is not None else BANDS[bands]
    unavailable_bands = {name: list(band) for name, band in band_map.items() if band[1] >= sr / 2}
    band_map = {name: band for name, band in band_map.items() if name not in unavailable_bands}
    if not band_map and set(features) & {"bandpower", "band_stats", "asymmetry"}:
        raise ValueError(f"采样率 {sr:g} Hz 无法完整覆盖所选频带")
    band_names = list(band_map)
    de_bands = BANDS["torcheeg_4band"] if de_method == "torcheeg_var" else (custom if custom is not None else BANDS[bands])
    unavailable_de_bands = {name: list(band) for name, band in de_bands.items() if band[1] >= sr / 2} if "de" in features else {}
    de_bands = {name: band for name, band in de_bands.items() if band[1] < sr / 2}
    de_band_names = list(de_bands)
    if "de" in features and not de_bands:
        raise ValueError(f"采样率 {sr:g} Hz 无法完整覆盖 DE 频带")
    wins = payload["windows"]
    if not wins:
        raise ValueError("窗口表为空")
    unknown = [f for f in features if f not in ("psd", "bandpower", "de", "hjorth", "band_stats", "spectral_entropy", "asymmetry", "connectivity", "rms", "line_length", "zero_crossing_rate")]
    if unknown:
        raise ValueError(f"未知特征 {unknown}")

    out: dict[str, np.ndarray] = {}
    psd_sum = None
    freqs_ref = None
    W, C = len(wins), data.shape[0]
    shortest = min(w["end_sample"] - w["start_sample"] + w.get("pad_right_samples", 0) for w in wins)
    nper, noverlap, welch_window, welch_source = _welch_settings(welch, sr, shortest)
    need_psd = any(f in features for f in ("psd", "bandpower", "spectral_entropy", "asymmetry"))
    if need_psd:
        out["bandpower"] = np.full((W, C, len(band_names)), np.nan)
        if "spectral_entropy" in features:
            out["spectral_entropy"] = np.full((W, C, 1), np.nan)
    if "de" in features:
        out["de"] = np.full((W, C, len(de_band_names)), np.nan)
    if "hjorth" in features:
        out["hjorth"] = np.full((W, C, 3), np.nan)
    if "band_stats" in features:
        out["band_stats"] = np.full((W, C, len(band_names) * 3), np.nan)
    if "connectivity" in features:
        out["connectivity"] = np.full((W, C, C), np.nan)
    for name in ("rms", "line_length", "zero_crossing_rate"):
        if name in features:
            out[name] = np.empty((W, C, 1))

    continuous_de_filtered: dict[str, np.ndarray] = {}
    if "de" in features and de_filter_scope == "continuous":
        src_meta = signal_metadata(payload["source"])
        src_segments = src_meta.get("segments") or [{"start_sample": 0, "end_sample": data.shape[1]}]
        for b in de_band_names:
            lo, hi = de_bands[b]
            filtered_full = np.full_like(data, np.nan, dtype=float)
            for seg_info in src_segments:
                sa, sb = int(seg_info["start_sample"]), int(seg_info["end_sample"])
                if sb - sa < 8:
                    continue
                chunk = data[:, sa:sb].astype(float)
                if de_method == "torcheeg_var":
                    ba_b, ba_a = sps.butter(effective_de_order, [lo, hi], btype="bandpass", fs=sr)
                    filtered_full[:, sa:sb] = sps.lfilter(ba_b, ba_a, chunk, axis=1)
                else:
                    sos = sps.butter(effective_de_order, [lo, hi], btype="bandpass", fs=sr, output="sos")
                    filtered_full[:, sa:sb] = sps.sosfiltfilt(sos, chunk, axis=1)
            continuous_de_filtered[b] = filtered_full

    for wi, w in enumerate(wins):
        seg = data[:, w["start_sample"]:w["end_sample"]]
        if seg.shape[1] < 8:
            raise ValueError(f"窗口 {wi} 只有 {seg.shape[1]} 个采样点，无法计算所选特征；请增加窗口长度")
        seg = seg - seg.mean(axis=1, keepdims=True)
        if w.get("pad_right_samples"):
            seg = np.pad(seg, ((0, 0), (0, w["pad_right_samples"])))
        if need_psd:
            freqs, psd = _welch(seg, sr, nper, noverlap, welch_window)
            if psd_sum is None:
                psd_sum, freqs_ref = np.zeros_like(psd), freqs
            psd_sum += psd
            for bi, b in enumerate(band_names):
                out["bandpower"][wi, :, bi] = _bandpower(freqs, psd, band_map[b])
            if "spectral_entropy" in features:
                m = (freqs >= 0.5) & (freqs <= min(50, sr / 2))
                p = psd[:, m] / np.maximum(psd[:, m].sum(axis=1, keepdims=True), 1e-12)
                out["spectral_entropy"][wi, :, 0] = -(p * np.log2(np.maximum(p, 1e-12))).sum(axis=1) / math.log2(max(p.shape[1], 2))
        if "de" in features:
            if de_filter_scope == "continuous":
                for bi, b in enumerate(de_band_names):
                    fseg = continuous_de_filtered[b][:, w["start_sample"]:w["end_sample"]]
                    if w.get("pad_right_samples"):
                        fseg = np.pad(fseg - np.nanmean(fseg, axis=1, keepdims=True), ((0, 0), (0, w["pad_right_samples"])))
                    var = fseg.var(axis=1, ddof=effective_de_ddof)
                    out["de"][wi, :, bi] = _de_log(var, de_log_base)
            else:
                fn = _de_lfilter if de_method == "torcheeg_var" else _de_filtfilt
                for bi, b in enumerate(de_band_names):
                    out["de"][wi, :, bi] = fn(seg, sr, de_bands[b], order=effective_de_order, ddof=effective_de_ddof, log_base=de_log_base)
        if "hjorth" in features:
            out["hjorth"][wi] = _hjorth(seg)
        if "band_stats" in features:
            for bi, b in enumerate(band_names):
                lo, hi = band_map[b]
                sos = sps.butter(3, [lo, hi], btype="bandpass", fs=sr, output="sos")
                x = sps.sosfiltfilt(sos, seg, axis=1)
                out["band_stats"][wi, :, bi * 3 + 0] = np.mean(np.abs(x - x.mean(axis=1, keepdims=True)), axis=1)
                out["band_stats"][wi, :, bi * 3 + 1] = spstats.kurtosis(x, axis=1)
                out["band_stats"][wi, :, bi * 3 + 2] = spstats.skew(x, axis=1)
        if "connectivity" in features:
            with np.errstate(divide="ignore", invalid="ignore"):
                out["connectivity"][wi] = np.corrcoef(seg)
        if "rms" in out:
            out["rms"][wi, :, 0] = np.sqrt(np.mean(seg ** 2, axis=1))
        if "line_length" in out:
            out["line_length"][wi, :, 0] = np.mean(np.abs(np.diff(seg, axis=1)), axis=1)
        if "zero_crossing_rate" in out:
            out["zero_crossing_rate"][wi, :, 0] = np.sum(np.diff(np.signbit(seg), axis=1), axis=1) / (seg.shape[1] / sr)

    # asymmetry from alpha bandpower
    asym = None
    asym_pairs_found: list[str] = []
    if "asymmetry" in features:
        nn = [_norm(n) for n in names]
        alpha_i = band_names.index("alpha") if "alpha" in band_names else None
        vals = []
        for l, r in ASYM_PAIRS:
            if l in nn and r in nn and alpha_i is not None:
                li, ri = nn.index(l), nn.index(r)
                v = np.log(np.maximum(out["bandpower"][:, ri, alpha_i], 1e-12)) - np.log(np.maximum(out["bandpower"][:, li, alpha_i], 1e-12))
                vals.append(v)
                asym_pairs_found.append(f"{l}/{r}")
        if vals:
            asym = np.stack(vals, axis=1)  # [W, pairs]

    # ---- persist
    requested = {}
    if channels is not None:
        requested["channels"] = list(names)
    if custom is not None:
        requested["custom_bands"] = {name: list(edges) for name, edges in custom.items()}
    if welch_source == "requested":
        requested["welch"] = {"segment_s": nper / sr, "overlap": noverlap / nper, "window": welch_window}
    if "de" in features:
        if de_log_base != "2":
            requested["de_log_base"] = de_log_base
        if de_ddof is not None:
            requested["de_ddof"] = effective_de_ddof
        if de_order is not None:
            requested["de_order"] = effective_de_order
        if de_filter_scope != "window":
            requested["de_filter_scope"] = de_filter_scope
    art_id = make_artifact_id("extract_features", FEATURE_VERSION, {"windows": windows_id, "features": sorted(features), "bands": bands, "de_method": de_method, **requested})
    path = artifact_payload_path(art_id, "npz")
    arrays = {k: v for k, v in out.items()}
    if asym is not None:
        arrays["asymmetry"] = asym
    if psd_sum is not None:
        arrays["psd_mean"] = psd_sum / max(W, 1)
        arrays["psd_freqs"] = freqs_ref
    np.savez_compressed(path, **arrays)

    # ---- summary (prompt-safe)
    component_names = {"bandpower": band_names, "de": de_band_names, "hjorth": ["activity", "mobility", "complexity"],
                       "band_stats": [f"{band}_{stat}" for band in band_names for stat in ("mean_abs_deviation", "kurtosis", "skewness")],
                       "connectivity": names, "asymmetry": asym_pairs_found,
                       "spectral_entropy": ["spectral_entropy"], "rms": ["rms"],
                       "line_length": ["line_length"], "zero_crossing_rate": ["zero_crossing_rate"]}
    first_orig_w = wins[0].get("original_time_range_s") or [wins[0]["start_s"], wins[0]["end_s"]]
    last_orig_w = wins[-1].get("original_time_range_s") or [wins[-1]["start_s"], wins[-1]["end_s"]]
    first_w_s = [round(float(first_orig_w[0]), 4), round(float(first_orig_w[1]), 4)]
    last_w_s = [round(float(last_orig_w[0]), 4), round(float(last_orig_w[1]), 4)]
    summary: dict = {"n_windows": W, "n_channels": C, "first_window_s": first_w_s, "last_window_s": last_w_s,
                     "actual_covered_s": [first_w_s[0], last_w_s[1]],
                     "bands": {b: list(band_map[b]) for b in band_names},
                     "band_definition": "custom" if custom is not None else bands,
                     "band_names": band_names, "feature_components": {k: v for k, v in component_names.items() if k in arrays},
                     "feature_units": {"rms": amplitude_unit(prov), "line_length": amplitude_unit(prov) + "/sample", "zero_crossing_rate": "Hz"},
                     "features": list(arrays.keys()), "channel_names": names, "windows_id": windows_id,
                     "amplitude_unit": amplitude_unit(prov), "power_unit": amplitude_unit(prov) + "²",
                     "amplitude_unit_source": amplitude_unit_source(prov),
                     "amplitude_unit_estimated": amplitude_unit_source(prov) in ("inferred", "format_assumption")}
    summary["feature_units"].update(bandpower=amplitude_unit(prov) + "²", de=de_unit_name, connectivity="1",
                                    spectral_entropy="1", asymmetry="1")
    summary["feature_component_units"] = {
        "hjorth": [amplitude_unit(prov) + "²", "per_sample", "1"],
        "band_stats": [unit for _ in band_names for unit in (amplitude_unit(prov), "1", "1")]}
    settings = {"input_centering": "subtract each channel's arithmetic mean within each observed window; zero padding afterwards",
                "rms": {"centering": "window mean", "definition": "sqrt(mean(centered samples squared))"},
                "hjorth": {"derivative": "successive sample differences, without multiplying by sample_rate_hz",
                           "variance_ddof": 0, "mobility_unit": "per_sample", "complexity_unit": "1"},
                "connectivity": {"method": "Pearson correlation", "axis": "channels within each window"},
                "bandpower": {"method": "trapezoidal integration", "frequency_endpoints": "both inclusive"},
                "outer_windows": payload.get("window_support", rec_w.get("summary", {}))}
    settings = {key: value for key, value in settings.items() if key in out or key in ("input_centering", "outer_windows")}
    if need_psd:
        settings["welch"] = {"window": welch_window, "nperseg": nper, "segment_s": nper / sr,
                              "noverlap": noverlap, "overlap_s": noverlap / sr, "nfft": nper,
                              "detrend": "constant", "scaling": "density", "average": "mean", "one_sided": True,
                              "source": welch_source}
    summary["measurement_settings"] = settings
    if excluded:
        summary["excluded_non_eeg_channels"] = excluded
    if need_psd:
        summary["psd_resolution_hz"] = sr / nper
    if unavailable_bands:
        summary["unavailable_bands"] = unavailable_bands
        summary["notes"] = [f"采样率 {sr:g} Hz 下未计算的频带：{', '.join(unavailable_bands)}"]
    low_lim, high_lim = _confirmed_passband_limits(src, prov)
    if low_lim is not None or high_lim is not None:
        eval_bands = dict(band_map)
        if "de" in out:
            eval_bands.update(de_bands)
        attenuated = {
            b: list(edges) for b, edges in eval_bands.items()
            if (low_lim is not None and edges[1] <= low_lim) or (high_lim is not None and edges[0] >= high_lim)
        }
        if attenuated:
            summary["prior_filter_attenuated_bands"] = attenuated
            lim_desc = f"{low_lim:g}–{high_lim:g} Hz" if (low_lim is not None and high_lim is not None) else (f"≥{low_lim:g} Hz" if low_lim is not None else f"≤{high_lim:g} Hz")
            summary.setdefault("notes", []).append(
                f"源信号已存在不可逆通带限制（{lim_desc}），以下频带完全位于阻带内，数值仅为滤波器残余响应而非真实脑电节律：{', '.join(attenuated)}"
            )
    channel_means: dict[str, dict] = {}
    if "bandpower" in out:
        mean_bp = np.nanmean(out["bandpower"], axis=(0, 1))
        tot = np.nansum(mean_bp)
        summary["mean_bandpower"] = {b: _summary_number(mean_bp[i]) for i, b in enumerate(band_names)}
        if amplitude_unit(prov) == "µV":
            summary["mean_bandpower_uV2"] = summary["mean_bandpower"]
        summary["relative_bandpower"] = {b: _summary_number(mean_bp[i] / tot) if tot > 0 else None for i, b in enumerate(band_names)}
        summary["relative_bandpower_basis"] = [b for i,b in enumerate(band_names) if np.isfinite(mean_bp[i])]
        if C <= 8:
            per_ch_bp = np.nanmean(out["bandpower"], axis=0)
            channel_means["bandpower"] = {
                names[ci]: {b: round(float(per_ch_bp[ci, bi]), 6) if np.isfinite(per_ch_bp[ci, bi]) else None
                            for bi, b in enumerate(band_names)}
                for ci in range(C)
            }
        if "alpha" in band_names and np.isfinite(out["bandpower"][:, :, band_names.index("alpha")]).any():
            ai = band_names.index("alpha")
            per_w = np.nanmean(out["bandpower"][:, :, ai], axis=1)
            top = np.argsort(-per_w)[:3]
            summary["top_alpha_windows"] = [{"index": int(i), **{k: v for k, v in wins[i].items()
                                                 if k in ("start_s", "end_s", "original_time_range_s", "epoch_index", "epoch_relative_time_range_s")},
                                             "alpha_power": round(float(per_w[i]), 4)} for i in top]
            per_c = np.nanmean(out["bandpower"][:, :, ai], axis=0)
            summary["alpha_by_channel_top5"] = [{"channel": names[i], "alpha_power": round(float(per_c[i]), 4)} for i in np.argsort(-per_c)[:5]]
    if "de" in out:
        summary["mean_de"] = {b: _summary_number(np.nanmean(out["de"][:, :, i])) for i, b in enumerate(de_band_names)}
        if C <= 8:
            per_ch_de = np.nanmean(out["de"], axis=0)
            channel_means["de"] = {
                names[ci]: {b: round(float(per_ch_de[ci, bi]), 6) if np.isfinite(per_ch_de[ci, bi]) else None
                            for bi, b in enumerate(de_band_names)}
                for ci in range(C)
            }
        summary["de_bands"] = {b: list(de_bands[b]) for b in de_band_names}
        summary["de_band_names"] = de_band_names
        if unavailable_de_bands:
            summary["unavailable_de_bands"] = unavailable_de_bands
        summary["de_method"] = de_method
        summary["de_log_base"] = 2 if de_log_base == "2" else (10 if de_log_base == "10" else "e")
        summary["de_unit"] = de_unit_name
        summary["de_variance_ddof"] = effective_de_ddof
        summary["de_input_amplitude_unit"] = amplitude_unit(prov)
        summary["de_scale_note"] = "差分熵采用当前信号的幅值单位"
        summary["de_filter"] = {"family": "butterworth", "order": effective_de_order,
                                "implementation": "lfilter" if de_method == "torcheeg_var" else "sosfiltfilt",
                                "scope": "continuous segments before slicing" if de_filter_scope == "continuous" else "within each observed window",
                                "input_centering": "continuous segment" if de_filter_scope == "continuous" else "window mean"}
    if channel_means:
        summary["channel_means"] = channel_means
    elif C > 8 and ("bandpower" in out or "de" in out):
        summary["channel_means_note"] = (
            "全导联逐通道特征数组已保存在当前 features 产物 (.npz) 中；"
            "跨通道比值、跨试次/跨时段差值与 Top-K 排序请使用 run_python 调用 eeg.load_features(artifact_id) 精确计算，勿手算"
        )
    if "hjorth" in out:
        h = np.nanmean(out["hjorth"], axis=(0, 1))
        summary["mean_hjorth"] = {"activity": round(float(h[0]), 4), "mobility": round(float(h[1]), 4), "complexity": round(float(h[2]), 4)}
    if "spectral_entropy" in out:
        summary["mean_spectral_entropy"] = round(float(np.nanmean(out["spectral_entropy"])), 4)
    for tname in ("rms", "line_length", "zero_crossing_rate"):
        if tname in out:
            summary[f"mean_{tname}"] = _summary_number(np.nanmean(out[tname]))
    if "asymmetry" in features:
        if asym is not None:
            summary["alpha_asymmetry"] = {p: _summary_number(np.nanmean(asym[:, i])) for i, p in enumerate(asym_pairs_found)}
            summary["frontal_alpha_asymmetry"] = {p: v for p, v in summary["alpha_asymmetry"].items()
                                                   if tuple(p.split("/")) in FRONTAL_ASYM_PAIRS}
            summary["asymmetry_note"] = (
                "ln(右 alpha) − ln(左 alpha)。alpha 功率与皮层活动反向：正值=右侧 alpha 更高=左侧相对更活跃"
                "（Davidson 框架中与趋近动机相关）；负值=左侧 alpha 更高=右侧相对更活跃（与回避/退缩相关）。")
            if not summary["frontal_alpha_asymmetry"]:
                summary["asymmetry_note"] += ("本记录没有额叶左右电极对（F3/F4、F7/F8、AF3/AF4），列出的是"
                                              f"{'、'.join(asym_pairs_found)} 的半球差，不是额叶 alpha 不对称，不用于趋近/回避解释。")
        else:
            summary["asymmetry_note"] = "没有可用的左右对称通道对（需要如 F3/F4、AF3/AF4 的 10-20 名称）"
    if "connectivity" in out:
        import warnings
        summary["connectivity_method"] = "Pearson correlation"
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            cm = np.nanmean(out["connectivity"], axis=0)
            iu = np.triu_indices(C, 1)
            summary["n_channel_pairs"] = int(C * (C - 1) // 2)
            summary["mean_connectivity"] = _summary_number(np.nanmean(cm[iu])) if C > 1 else None
            summary["mean_abs_connectivity"] = _summary_number(np.nanmean(np.abs(cm[iu]))) if C > 1 else None
        if C > 1:
            pair_rows = [
                {"pair": [names[int(i)], names[int(j)]], "r": round(float(cm[i, j]), 6)}
                for i, j in zip(iu[0], iu[1])
                if np.isfinite(cm[i, j])
            ]
            pair_rows.sort(key=lambda row: (-row["r"], row["pair"][0], row["pair"][1]))
            summary["top_connectivity_pairs"] = pair_rows[:10]
            summary["bottom_connectivity_pairs"] = sorted(pair_rows, key=lambda row: (row["r"], row["pair"][0], row["pair"][1]))[:5]
            flat_in_corr = [names[ci] for ci in range(C) if any(np.ptp(data[ci, w["start_sample"]:w["end_sample"]]) == 0 for w in wins)]
            if flat_in_corr:
                summary["flat_channels_in_corr"] = flat_in_corr
                summary.setdefault("notes", []).append(f"以下通道在部分或全部窗口中幅值恒定（方差为 0），其 Pearson 相关系数未定义（NaN）：{', '.join(flat_in_corr)}")

    geometry = signal_metadata(payload["source"])
    geometry.update(channel_names=names, channel_types=["eeg"] * len(names))
    context = {**analysis_context(payload["source"], *rec_w["time_range_s"]),
               "window_support": payload.get("window_support", rec_w["summary"]), "settings": settings,
               "aggregation": {"summary": "arithmetic mean with equal weight over selected windows and EEG channels",
                               "psd_mean": "arithmetic mean with equal weight over selected windows, separately per channel",
                               "relative_bandpower": "ratio of mean absolute bandpower to the sum over available requested bands"}}
    record = save_artifact({
        "artifact_id": art_id, "kind": "features", "uri": str(path), "media_type": "application/x-npz",
        "source_manifest_ids": src, "parent_artifact_ids": [windows_id],
        "time_range_s": rec_w.get("time_range_s"), "shape": [W, C],
        "signal": geometry, "analysis": context,
        "summary": summary,
        "provenance": {"created_by": f"extract_features@{FEATURE_VERSION}",
                       "params": {"windows": windows_id, "features": features, "bands": bands, "de_method": de_method, **requested},
                       "steps": prov + ["features_" + "+".join(sorted(features))]},
    })
    return {"status": "ok", "artifact": _public(record), "summary": summary}


def _summary_number(value) -> float | None:
    """A feature undefined at this resolution is JSON null, never a fabricated zero or NaN token."""
    return round(float(value), 4) if np.isfinite(value) else None


def _public(record: dict) -> dict:
    """The compact artifact view returned to the model and the UI."""
    out = {k: record.get(k) for k in ("artifact_id", "kind", "uri", "media_type", "source_manifest_ids",
                                     "parent_artifact_ids", "time_range_s", "shape", "summary", "provenance")}
    if record.get("representations"):
        out["representations"] = record["representations"]
    if record.get("kind") == "prediction":
        provenance = record["provenance"]
        out["provenance"] = {**provenance,
                             "params": {key: value for key, value in provenance["params"].items() if key != "model"},
                             "params_omitted": "model" in provenance["params"]}
    if record.get("signal"):
        sig = record["signal"]
        out["signal"] = {k: v for k, v in sig.items() if k not in ("segments", "events")}
        segments = sig.get("segments", [])
        out["signal"]["n_segments"] = len(segments)
        if sig.get("kind") == "epochs":
            out["signal"]["time_axis"] = "packed epochs; boundaries are discontinuous"
            out["signal"]["epoch_tmin_range_s"] = [min(s["epoch_tmin_s"] for s in segments), max(s["epoch_tmin_s"] for s in segments)]
    if record.get("analysis"):
        out["analysis"] = dict(record["analysis"])
        ranges = out["analysis"].get("original_time_ranges_s", [])
        if len(ranges) > 8:
            out["analysis"].pop("original_time_ranges_s")
            out["analysis"].update(n_time_ranges=len(ranges), original_time_ranges_s_preview=ranges[:4] + ranges[-4:])
    return out
