"""run_python: execute model-written Python in a sandboxed subprocess with the `eeg` helper API.

Mirrors pi's bash tool contract: timeout, tail truncation (2000 lines / 50 KB), full output kept on disk,
non-zero → error result the model can read. The sandbox itself lives in sandbox_runner.py.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

from eegagent.worker.files import data_dirs, scratch_dir, readable_roots
from eegagent.worker.store import artifact_payload_path, ensure_layout, make_artifact_id, save_artifact, sha256_of_file, storage_dir

VERSION = "1.3"
MAX_LINES = 2000
MAX_BYTES = 50 * 1024
DEFAULT_TIMEOUT_S = 120
MAX_TIMEOUT_S = 900
INTERNAL_PREFIXES = (".run_", ".mpl", ".tmp", ".home")
INTERNAL_SUFFIXES = (".out", ".result.json", ".cfg.json", ".pyc")
DELIVERY_FORMATS = {
    ".csv": ("table", "text/csv"), ".tsv": ("table", "text/tab-separated-values"),
    ".npy": ("table", "application/x-npy"), ".npz": ("table", "application/x-npz"),
    ".json": ("report", "application/json"), ".md": ("report", "text/markdown"),
    ".txt": ("report", "text/plain"), ".html": ("report", "text/html"),
    ".pdf": ("report", "application/pdf"), ".py": ("report", "text/x-python"),
    ".xlsx": ("report", "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"),
    ".docx": ("report", "application/vnd.openxmlformats-officedocument.wordprocessingml.document"),
    ".png": ("plot", "image/png"), ".jpg": ("plot", "image/jpeg"),
    ".jpeg": ("plot", "image/jpeg"), ".svg": ("plot", "image/svg+xml"), ".webp": ("plot", "image/webp"),
}

_OPTIONAL_META_COLS = frozenset({
    "channel", "unit", "label", "label_text", "valence", "arousal", "assessment_status", "rationale",
    "error", "flat_channels", "notes", "note", "window_end", "epoch_index", "epoch_start_s", "epoch_end_s",
    "video_manifest_id", "video_start_s", "video_end_s", "sync_offset_s", "video_role", "model_id",
    "model_version", "run_id", "score_kind", "calibration_status", "weight_sha256", "input_recipe",
    "evaluation_status", "checkpoint_selection", "split_protocol", "original_time_ranges_s",
    "aggregation", "calibration", "shading", "unit_note", "sample_rate_note", "time_axis",
    "alpha_cf_hz", "peak_hz", "line_noise_ratio", "line_noise_50hz_ratio", "line_noise_60hz_ratio",
    "hf_noise_ratio", "changed_fraction", "relative_rms_change", "absolute_threshold", "threshold_unit",
    "trial", "trial_id", "trial_index", "subject_id", "source_path", "vision_path", "description", "caption",
    "max_windows", "max_trials", "start_s", "end_s", "metrics", "source_commit", "file_uri", "sha256",
    "n_components", "ransac", "baseline_duration_s", "order", "lowpass_hz", "highpass_hz",
})
_CONFIG_CONTAINER_KEYS = frozenset({"model", "window_support", "provenance", "params", "requested_range", "fit_filter_applied"})
_TEXT_COL_HINTS = (
    "name", "id", "path", "file", "status", "type", "kind", "mode", "desc", "title", "text",
    "reason", "step", "pair", "channel", "band", "unit", "label", "higher", "method", "source", "format",
)
_NUMERIC_KEY_HINTS = (
    "value", "score", "mean", "std", "median", "min", "max", "rms", "power", "de", "hjorth",
    "mobility", "complexity", "activity", "entropy", "corr", "faa", "asymmetry", "diff",
    "ratio", "amplitude", "latency", "freq", "hz",
)
_NON_FINITE_NAN = frozenset({"nan", "+nan", "-nan"})
_NON_FINITE_INF = frozenset({"inf", "+inf", "-inf", "infinity", "+infinity", "-infinity"})


def _is_numeric_semantic_key(name: str) -> bool:
    cname = name.strip().lower()
    if not cname or cname in _OPTIONAL_META_COLS:
        return False
    if cname in ("value", "r", "faa") or cname.startswith(("score:", "value:")):
        return True
    return any(h in cname for h in _NUMERIC_KEY_HINTS) and not any(t in cname for t in _TEXT_COL_HINTS)


def tail_truncate(text: str, max_lines: int = MAX_LINES, max_bytes: int = MAX_BYTES) -> tuple[str, bool]:
    lines = text.splitlines()
    out: list[str] = []
    nbytes = 0
    for ln in reversed(lines):
        b = len(ln.encode("utf-8")) + 1
        if len(out) >= max_lines or nbytes + b > max_bytes:
            break
        out.append(ln)
        nbytes += b
    out.reverse()
    truncated = len(out) < len(lines)
    return "\n".join(out), truncated


def _snapshot(scratch: Path) -> dict[str, float]:
    snap: dict[str, float] = {}
    for p in scratch.rglob("*"):
        if not p.is_file():
            continue
        rel = str(p.relative_to(scratch)).replace("\\", "/")
        if rel.startswith(INTERNAL_PREFIXES) or rel.endswith(INTERNAL_SUFFIXES) or "/.mpl/" in "/" + rel or "/.tmp/" in "/" + rel:
            continue
        try:
            snap[rel] = p.stat().st_mtime
        except OSError:
            pass
    return snap


def _next_index(scratch: Path) -> int:
    n = 0
    for p in scratch.glob("run_*.py"):
        try:
            n = max(n, int(p.stem.split("_")[1]))
        except (IndexError, ValueError):
            pass
    return n + 1


def _inspect_tabular_rows(header: list[str], iterable_rows) -> dict:
    ncols = len(header)
    col_empty = [0] * ncols
    col_numeric = [0] * ncols
    col_string = [0] * ncols
    rows = 0
    nan_count = 0
    inf_count = 0
    non_finite_paths: list[str] = []
    first_row = None
    last_row = None
    for row in iterable_rows:
        rows += 1
        preview = [str(c) if c is not None else "" for c in row[:8]]
        if first_row is None:
            first_row = preview
        last_row = preview
        for ci, cell in enumerate(row):
            col_label = (str(header[ci]).strip() if ci < ncols else "") or f"col_{ci}"
            if cell is None:
                if ci < ncols:
                    col_empty[ci] += 1
                continue
            if isinstance(cell, bool):
                if ci < ncols:
                    col_string[ci] += 1
                continue
            if isinstance(cell, (int, float)):
                if math.isnan(cell):
                    nan_count += 1
                    if col_label not in non_finite_paths and len(non_finite_paths) < 5:
                        non_finite_paths.append(col_label)
                elif math.isinf(cell):
                    inf_count += 1
                    if col_label not in non_finite_paths and len(non_finite_paths) < 5:
                        non_finite_paths.append(col_label)
                elif ci < ncols:
                    col_numeric[ci] += 1
                continue
            s = str(cell).strip()
            low = s.lower()
            if low in _NON_FINITE_NAN:
                nan_count += 1
                if col_label not in non_finite_paths and len(non_finite_paths) < 5:
                    non_finite_paths.append(col_label)
            elif low in _NON_FINITE_INF:
                inf_count += 1
                if col_label not in non_finite_paths and len(non_finite_paths) < 5:
                    non_finite_paths.append(col_label)
            elif low in ("", "null", "none"):
                if ci < ncols:
                    col_empty[ci] += 1
            else:
                if ci < ncols:
                    try:
                        val = float(s)
                        if math.isnan(val):
                            nan_count += 1
                            if col_label not in non_finite_paths and len(non_finite_paths) < 5:
                                non_finite_paths.append(col_label)
                        elif math.isinf(val):
                            inf_count += 1
                            if col_label not in non_finite_paths and len(non_finite_paths) < 5:
                                non_finite_paths.append(col_label)
                        else:
                            col_numeric[ci] += 1
                    except ValueError:
                        col_string[ci] += 1
    null_numeric_count = 0
    for ci, col_name in enumerate(header):
        raw_cname = str(col_name).strip() or f"col_{ci}"
        cname = raw_cname.lower()
        if cname in _OPTIONAL_META_COLS or col_empty[ci] == 0:
            continue
        if (col_numeric[ci] > 0 and col_string[ci] == 0) or (rows > 0 and col_empty[ci] == rows and _is_numeric_semantic_key(cname)):
            null_numeric_count += col_empty[ci]
            if raw_cname not in non_finite_paths and len(non_finite_paths) < 5:
                non_finite_paths.append(raw_cname)
    bad_cells = nan_count + inf_count
    empty_payload = rows == 0
    if empty_payload and not non_finite_paths:
        non_finite_paths.append("<empty_table>")
    finite = (bad_cells == 0) and (null_numeric_count == 0) and (not empty_payload)
    info: dict = {
        "rows": rows,
        "columns": [str(c) for c in header[:24]],
        "empty_payload": empty_payload,
        "non_finite_cells": bad_cells,
        "nan_count": nan_count,
        "inf_count": inf_count,
        "null_numeric_count": null_numeric_count,
        "has_null_numerics": null_numeric_count > 0,
        "non_finite_paths": non_finite_paths[:5],
        "finite": finite,
    }
    if first_row is not None:
        info["first_row_preview"] = first_row
    if rows > 1 and last_row is not None:
        info["last_row_preview"] = last_row
    return info


def inspect_payload_file(path: Path) -> dict | None:
    """Deterministic physical check of a saved table, JSON, or array (row counts, shapes, NaN/Inf, empty payloads, null numerics)."""
    try:
        st = path.stat()
        size = st.st_size
    except OSError:
        return None
    suffix = path.suffix.lower()
    ext = suffix.lstrip(".")
    try:
        sha = sha256_of_file(path)
    except OSError:
        sha = ""
    if size == 0:
        return {
            "ext": ext, "size_bytes": 0, "sha256": sha,
            "empty_file": True, "empty_payload": True, "finite": False,
            "nan_count": 0, "inf_count": 0, "null_numeric_count": 0,
        }
    if suffix in (".csv", ".tsv"):
        import csv
        delim = "\t" if suffix == ".tsv" else ","
        try:
            with path.open("r", encoding="utf-8-sig", errors="replace", newline="") as fh:
                reader = csv.reader(fh, delimiter=delim)
                header = next(reader, None)
                while header is not None and len(header) == 1 and header[0].lstrip().startswith(("#", "%")):
                    header = next(reader, None)
                if header is None:
                    return {
                        "ext": ext, "size_bytes": size, "sha256": sha, "rows": 0, "columns": [],
                        "empty_payload": True, "non_finite_cells": 0, "nan_count": 0,
                        "inf_count": 0, "null_numeric_count": 0, "has_null_numerics": False, "finite": False,
                    }
                info = _inspect_tabular_rows(header, reader)
                return {"ext": ext, "size_bytes": size, "sha256": sha, **info}
        except Exception:  # noqa: BLE001
            return {"ext": ext, "size_bytes": size, "sha256": sha, "empty_payload": False, "finite": False,
                    "nan_count": 0, "inf_count": 0, "null_numeric_count": 0}
    if suffix == ".json":
        try:
            raw = path.read_text(encoding="utf-8-sig", errors="replace")
        except OSError:
            return None
        if not raw.strip():
            return {
                "ext": "json", "size_bytes": size, "sha256": sha,
                "empty_file": True, "empty_payload": True, "finite": False,
                "nan_count": 0, "inf_count": 0, "null_numeric_count": 0,
            }
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError:
            return {
                "ext": "json", "size_bytes": size, "sha256": sha, "invalid_json": True,
                "empty_payload": False, "finite": False, "nan_count": 0, "inf_count": 0, "null_numeric_count": 0,
            }
        if isinstance(parsed, dict) and set(parsed.keys()) <= {"columns", "rows"} and isinstance(parsed.get("columns"), list) and isinstance(parsed.get("rows"), list):
            rows_list = parsed["rows"]
            if not rows_list or isinstance(rows_list[0], list):
                info = _inspect_tabular_rows([str(c) for c in parsed["columns"]], rows_list)
                return {"ext": "json", "size_bytes": size, "sha256": sha, **info}
        empty_payload = parsed is None or parsed == {} or parsed == []
        nan_count = 0
        inf_count = 0
        null_numeric_count = 0
        numeric_count = 0
        string_leaf_count = 0
        non_finite_paths: list[str] = []

        def _add_path(p: str) -> None:
            clean_p = p.lstrip("$.") or "$"
            if clean_p not in non_finite_paths and len(non_finite_paths) < 5:
                non_finite_paths.append(clean_p)

        def _walk(node, key_name: str = "", in_config: bool = False, jpath: str = "$") -> None:
            nonlocal nan_count, inf_count, null_numeric_count, numeric_count, string_leaf_count
            if isinstance(node, bool):
                return
            if isinstance(node, (int, float)):
                if math.isnan(node):
                    nan_count += 1
                    _add_path(jpath)
                elif math.isinf(node):
                    inf_count += 1
                    _add_path(jpath)
                else:
                    numeric_count += 1
                return
            if isinstance(node, str):
                low = node.strip().lower()
                if low in _NON_FINITE_NAN:
                    nan_count += 1
                    _add_path(jpath)
                elif low in _NON_FINITE_INF:
                    inf_count += 1
                    _add_path(jpath)
                elif low:
                    string_leaf_count += 1
                return
            if node is None:
                if not in_config and key_name and _is_numeric_semantic_key(key_name):
                    null_numeric_count += 1
                    _add_path(jpath)
                return
            if isinstance(node, list):
                if node and all(isinstance(item, dict) for item in node):
                    key_has_num: dict[str, int] = {}
                    key_has_str: dict[str, int] = {}
                    key_nulls: dict[str, int] = {}
                    key_first_null_path: dict[str, str] = {}
                    for idx, item in enumerate(node):
                        row_path = f"{jpath}[{idx}]"
                        for k, v in item.items():
                            ks = str(k)
                            child_path = f"{row_path}.{ks}"
                            if v is None:
                                key_nulls[ks] = key_nulls.get(ks, 0) + 1
                                key_first_null_path.setdefault(ks, child_path)
                            elif not isinstance(v, bool) and isinstance(v, (int, float)) and math.isfinite(v):
                                key_has_num[ks] = key_has_num.get(ks, 0) + 1
                            elif isinstance(v, str) and v.strip().lower() not in (_NON_FINITE_NAN | _NON_FINITE_INF):
                                key_has_str[ks] = key_has_str.get(ks, 0) + 1
                            _walk(v, "" if v is None else ks, in_config, child_path)
                    if not in_config:
                        for ks, n_null in key_nulls.items():
                            kl = ks.strip().lower()
                            if kl in _OPTIONAL_META_COLS:
                                continue
                            if (key_has_num.get(ks, 0) > 0 and key_has_str.get(ks, 0) == 0) or _is_numeric_semantic_key(ks):
                                null_numeric_count += n_null
                                _add_path(key_first_null_path.get(ks, ks))
                else:
                    for idx, item in enumerate(node):
                        _walk(item, "", in_config, f"{jpath}[{idx}]")
                return
            if isinstance(node, dict):
                for k, v in node.items():
                    ks = str(k)
                    child_cfg = in_config or (ks.strip().lower() in _CONFIG_CONTAINER_KEYS)
                    child_path = f"{jpath}.{ks}" if jpath != "$" else ks
                    _walk(v, ks, child_cfg, child_path)

        _walk(parsed)
        if empty_payload and not non_finite_paths:
            non_finite_paths.append("<empty_json>")
        all_null_numerics = (not empty_payload) and (numeric_count == 0) and (null_numeric_count > 0)
        finite = (not empty_payload) and (nan_count == 0) and (inf_count == 0) and (null_numeric_count == 0) and (not all_null_numerics)
        info_json: dict = {
            "ext": "json",
            "size_bytes": size,
            "sha256": sha,
            "empty_payload": empty_payload,
            "non_finite_cells": nan_count + inf_count,
            "nan_count": nan_count,
            "inf_count": inf_count,
            "null_numeric_count": null_numeric_count,
            "has_null_numerics": null_numeric_count > 0,
            "non_finite_paths": non_finite_paths[:5],
            "numeric_count": numeric_count,
            "finite": finite,
        }
        if isinstance(parsed, list):
            info_json["rows"] = len(parsed)
        elif isinstance(parsed, dict) and isinstance(parsed.get("rows"), list):
            info_json["rows"] = len(parsed["rows"])
        return info_json
    if suffix in (".npy", ".npz"):
        import numpy as np
        try:
            loaded = np.load(path, allow_pickle=False)
            if isinstance(loaded, np.ndarray):
                empty_payload = loaded.size == 0
                nan_c = int(np.isnan(loaded).sum()) if np.issubdtype(loaded.dtype, np.number) else 0
                inf_c = int(np.isinf(loaded).sum()) if np.issubdtype(loaded.dtype, np.number) else 0
                finite = (nan_c == 0) and (inf_c == 0) and (not empty_payload)
                nf_npy = ["<empty_array>"] if empty_payload else (["<array>"] if not finite else [])
                return {
                    "ext": "npy", "size_bytes": size, "sha256": sha,
                    "shape": list(loaded.shape), "dtype": str(loaded.dtype),
                    "empty_payload": empty_payload, "finite": finite,
                    "nan_count": nan_c, "inf_count": inf_c, "null_numeric_count": 0,
                    "non_finite_paths": nf_npy,
                }
            shapes = {}
            total_nan = 0
            total_inf = 0
            total_elems = 0
            nf_npz: list[str] = []
            for key in loaded.files:
                arr = loaded[key]
                shapes[key] = list(arr.shape)
                total_elems += int(arr.size)
                k_nan = 0
                k_inf = 0
                if np.issubdtype(arr.dtype, np.number):
                    k_nan = int(np.isnan(arr).sum())
                    k_inf = int(np.isinf(arr).sum())
                    total_nan += k_nan
                    total_inf += k_inf
                if (k_nan > 0 or k_inf > 0 or arr.size == 0) and len(nf_npz) < 5:
                    nf_npz.append(str(key))
            empty_payload = len(loaded.files) == 0 or total_elems == 0
            if empty_payload and not nf_npz:
                nf_npz.append("<empty_npz>")
            all_finite = (total_nan == 0) and (total_inf == 0) and (not empty_payload)
            return {
                "ext": "npz", "size_bytes": size, "sha256": sha,
                "arrays": shapes, "empty_payload": empty_payload, "finite": all_finite,
                "nan_count": total_nan, "inf_count": total_inf, "null_numeric_count": 0,
                "non_finite_paths": nf_npz[:5],
            }
        except Exception:  # noqa: BLE001
            return {
                "ext": ext, "size_bytes": size, "sha256": sha,
                "empty_payload": False, "finite": False, "nan_count": 0, "inf_count": 0, "null_numeric_count": 0,
                "non_finite_paths": ["<corrupted_binary>"],
            }
    return None


verify_payload = inspect_payload_file


def verify_file_entry(path: Path, artifact_id: str = "") -> dict | None:
    """Build a canonical checked_files entry for execution_evidence.integrity across any file format."""
    try:
        size = path.stat().st_size
    except OSError:
        return None
    insp = inspect_payload_file(path)
    if insp is not None:
        return {
            "path": str(path),
            "artifact_id": artifact_id,
            "ext": insp.get("ext") or path.suffix.lstrip(".").lower(),
            "size_bytes": int(insp.get("size_bytes", size)),
            "sha256": insp.get("sha256") or sha256_of_file(path),
            "finite": bool(insp.get("finite", True)),
            "empty_payload": bool(insp.get("empty_payload", size == 0)),
            "nan_count": int(insp.get("nan_count", 0)),
            "inf_count": int(insp.get("inf_count", 0)),
            "null_numeric_count": int(insp.get("null_numeric_count", 0)),
            "non_finite_paths": [str(p) for p in (insp.get("non_finite_paths") or [])][:5],
        }
    try:
        sha = sha256_of_file(path)
    except OSError:
        sha = ""
    return {
        "path": str(path),
        "artifact_id": artifact_id,
        "ext": path.suffix.lstrip(".").lower(),
        "size_bytes": size,
        "sha256": sha,
        "finite": size > 0,
        "empty_payload": size == 0,
        "nan_count": 0,
        "inf_count": 0,
        "null_numeric_count": 0,
        "non_finite_paths": ["<empty_file>"] if size == 0 else [],
    }


def _deliver_files(result: dict, files: list[str], scratch: Path, session_id: str, run_id: str, code_sha: str) -> list[dict]:
    """Register real script outputs so ordinary file writes have the same delivery path as eeg.save_* outputs."""
    artifacts = list(result.get("artifacts", []))
    known = {Path(record["uri"]).resolve() for record in artifacts}
    manifests = sorted(set(result.get("source_manifest_ids", [])) |
                       {record["manifest_id"] for record in result.get("manifests", [])} |
                       {identifier for record in artifacts for identifier in record.get("source_manifest_ids", [])})
    parents = sorted(set(result.get("parent_artifact_ids", [])) | {record["artifact_id"] for record in artifacts})
    from eegagent.worker.processing import _public
    for relative in files:
        source = scratch / relative
        if (source.suffix.lower() not in DELIVERY_FORMATS or any(part.startswith(".") for part in Path(relative).parts)
                or re.fullmatch(r"run_\d+\.(py|out|err)", source.name) or source.resolve() in known):
            continue
        kind, media = DELIVERY_FORMATS[source.suffix.lower()]
        identifier = make_artifact_id("run_python_file", VERSION, {"session_id": session_id, "run_id": run_id,
                                                                     "code_sha": code_sha, "path": relative})
        target = artifact_payload_path(identifier, source.suffix)
        shutil.copyfile(source, target)
        summary_meta: dict = {"title": source.name, "format": source.suffix[1:].lower(), "source_path": relative}
        inspection = inspect_payload_file(target)
        if inspection is not None:
            summary_meta["inspection"] = inspection
        record = save_artifact({"artifact_id": identifier, "kind": kind, "uri": str(target), "media_type": media,
                                "source_manifest_ids": manifests, "parent_artifact_ids": parents,
                                "summary": summary_meta,
                                "provenance": {"created_by": f"run_python@{VERSION}",
                                               "params": {"session_id": session_id, "run_id": run_id, "code_sha": code_sha,
                                                          "path": relative}, "steps": ["script", "save_script_file"]}})
        artifacts.append(_public(record))
    return artifacts


def _preexec():  # POSIX only: cap address space
    try:
        import resource

        mb = int(os.environ.get("EEGAGENT_SANDBOX_MEM_MB", "2048"))
        resource.setrlimit(resource.RLIMIT_AS, (mb << 20, mb << 20))
    except Exception:  # noqa: BLE001
        pass


_PRIVATE_ENV = re.compile(r'(?:^|_)(?:KEY|TOKEN|SECRET|PASSWORD|PASSWD|CREDENTIALS?)(?:_|$)', re.I)


def child_environment() -> dict[str, str]:
    return {k: v for k, v in os.environ.items()
            if not k.startswith(('EEGAGENT_LLM', 'EFAGENT_LLM', 'EEGAGENT_EMBED', 'EFAGENT_EMBED',
                                 'EEGAGENT_RERANK', 'EFAGENT_RERANK'))
            and not _PRIVATE_ENV.search(k)
            and k not in ('SSH_AUTH_SOCK', 'SSH_ASKPASS', 'GIT_ASKPASS')}


def run_python(code: str, session_id: str | None, timeout_s: float | None = None, label: str | None = None,
               workspace_id: str | None = None) -> dict:
    from eegagent.worker import script_jobs
    sid = session_id or "anon"
    job = script_jobs.ScriptJob()
    with script_jobs.lock:
        if sid in script_jobs.active:
            raise ValueError("本会话已有脚本正在执行，请先停止或等待完成")
        script_jobs.active[sid] = job
    try:
        return _run_python(code, sid, timeout_s, label, job, workspace_id)
    finally:
        with script_jobs.lock:
            script_jobs.active.pop(sid)
        job.done.set()


def _run_python(code: str, session_id: str, timeout_s: float | None, label: str | None, job,
                workspace_id: str | None = None) -> dict:
    if not code or not code.strip():
        raise ValueError("code 为空")
    timeout_s = float(timeout_s or DEFAULT_TIMEOUT_S)
    timeout_s = max(1.0, min(timeout_s, MAX_TIMEOUT_S))
    sid = session_id or "anon"
    scratch = scratch_dir(sid)
    ensure_layout()
    from eegagent.knowledge.documents import document_dir
    from eegagent.worker.registry import registry_path
    documents = document_dir(sid)
    documents.mkdir(parents=True, exist_ok=True)
    model_registry = registry_path().resolve()
    workspace_root = None
    if workspace_id:
        from eegagent.worker.workspaces import load as load_workspace
        workspace_root = load_workspace(workspace_id)["root"]
    n = _next_index(scratch)
    run_id = f"run_{n:03d}"
    code_path = scratch / f"{run_id}.py"
    header = f"# {label}\n" if label else ""
    code_path.write_text(header + code, encoding="utf-8")
    code_sha = hashlib.sha256(code.encode("utf-8")).hexdigest()[:16]
    cfg_path = scratch / f".{run_id}.cfg.json"
    result_path = scratch / f".{run_id}.result.json"
    out_path = scratch / f"{run_id}.out"
    progress_path = scratch / f".{run_id}.events.jsonl"
    progress_path.touch()
    src_dir = str(Path(__file__).resolve().parents[2])
    cfg = {
        "session_id": sid, "storage_dir": str(storage_dir()), "scratch": str(scratch), "run_id": run_id, "code_sha": code_sha,
        "code_path": str(code_path), "result_path": str(result_path), "src_dir": src_dir,
        "workspace_id": workspace_id, "workspace_root": workspace_root,
        "progress_path": str(progress_path),
        "read_roots": [str(path) for path in readable_roots(sid, workspace_id)] + [str(model_registry), str(storage_dir() / "sessions" / (sid + ".json"))] + ([str(storage_dir() / "workspaces" / (workspace_id + ".json"))] if workspace_id else []),
        "write_roots": [str(scratch), str(ensure_layout() / "artifacts")],
        "tool_write_roots": [str(storage_dir() / "manifests"), str(documents)],
    }
    cfg_path.write_text(json.dumps(cfg, ensure_ascii=False), encoding="utf-8")
    before = _snapshot(scratch)

    env = child_environment()
    tmp_dir = scratch / ".tmp"
    tmp_dir.mkdir(exist_ok=True)
    home = scratch / ".home"
    home.mkdir(exist_ok=True)
    env.update({
        "PYTHONPATH": src_dir + os.pathsep + env.get("PYTHONPATH", ""),
        "PYTHONIOENCODING": "utf-8", "PYTHONUNBUFFERED": "1", "MPLBACKEND": "Agg",
        "EEGAGENT_STORAGE_DIR": str(storage_dir()), "EEGAGENT_SANDBOX": "1",
        "EEGAGENT_MODEL_REGISTRY": str(model_registry),
        "TMPDIR": str(tmp_dir), "TEMP": str(tmp_dir), "TMP": str(tmp_dir),
        # MNE keeps its config under a fake home inside scratch; numba caches there too; joblib stays in-process
        # (subprocesses are blocked), so n_jobs>1 degrades to sequential instead of failing. MNE's INFO log and
        # library deprecation notices would otherwise fill the 50 KB stdout budget the model reads.
        "_MNE_FAKE_HOME_DIR": str(home), "MNE_DATA": str(home / "mne_data"), "NUMBA_CACHE_DIR": str(tmp_dir / "numba"),
        "JOBLIB_MULTIPROCESSING": "0", "TORCH_HOME": str(home / "torch"), "MNE_LOGGING_LEVEL": "WARNING",
        "PYTHONWARNINGS": "ignore::DeprecationWarning",
    })
    runner = str(Path(__file__).with_name("sandbox_runner.py"))
    cmd = [sys.executable, "-u", runner, str(cfg_path)]
    kwargs: dict = {}
    if os.name == "nt":
        kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    else:
        kwargs["preexec_fn"] = _preexec
    t0 = time.monotonic()
    timed_out = False
    from eegagent.worker import script_jobs
    with script_jobs.lock:
        if job.cancelled:
            job.result = {"status": "error", "error": {"code": "Cancelled", "message": "用户已停止脚本", "recoverable": True}}
            return job.result
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=env,
                                cwd=str(scratch), text=True, encoding="utf-8", errors="replace", **kwargs)
        job.process = proc
    from eegagent.worker.progress import forward
    pending = ""
    with progress_path.open(encoding="utf-8") as stages:
        while True:
            pending += stages.read()
            lines = pending.split("\n")
            pending = lines.pop()
            for line in lines:
                forward(json.loads(line))
            remaining = t0 + timeout_s - time.monotonic()
            if remaining <= 0:
                timed_out = True
                proc.kill()
                output, _ = proc.communicate()
                break
            try:
                output, _ = proc.communicate(timeout=min(.2, remaining))
                break
            except subprocess.TimeoutExpired:
                continue
        for line in (pending + stages.read()).splitlines():
            forward(json.loads(line))
    exit_code = proc.returncode
    elapsed = round(time.monotonic() - t0, 3)
    out_path.write_text(output, encoding="utf-8")
    tail, truncated = tail_truncate(output)

    result: dict = {"ok": False, "artifacts": [], "error": None}
    if result_path.exists():
        try:
            result = json.loads(result_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            pass
    if job.cancelled:
        result["ok"] = False
        result["error"] = {"type": "Cancelled", "message": "用户已停止脚本"}
    elif timed_out:
        result["ok"] = False
        result["error"] = {"type": "Timeout", "message": f"脚本超过 {timeout_s:g} s 被终止；缩小数据范围或用 max_windows 限制预算"}
    elif not result_path.exists():
        result["error"] = {"type": "RunnerCrashed", "message": f"exit code {exit_code}", "traceback": tail[-1500:]}

    after = _snapshot(scratch)
    files = sorted(rel for rel, mt in after.items() if rel not in before or before[rel] != mt)
    files = [f for f in files if f != f"{run_id}.py"]

    status = "ok" if result.get("ok") else "error"
    out = {
        "status": status, "run_id": run_id, "code_path": str(code_path), "elapsed_s": elapsed,
        "stdout": tail, "stdout_truncated": truncated, "full_output_path": str(out_path),
        "artifacts": _deliver_files(result, files, scratch, sid, run_id, code_sha), "files": files, "scratch": str(scratch),
        "manifests": result.get("manifests", []), "workspace_files": result.get("workspace_files", []),
    }
    if result.get("source_manifest_ids"):
        out["_source_manifest_ids"] = result["source_manifest_ids"]
    if result.get("parent_artifact_ids"):
        out["_parent_artifact_ids"] = result["parent_artifact_ids"]
    if result.get("observations"):
        out["_observations"] = result["observations"]
    if result.get("sub_evidences"):
        out["_sub_evidences"] = result["sub_evidences"]
    if status == "error":
        err = result.get("error") or {"type": "Error", "message": "unknown"}
        out["error"] = {"code": err.get("type", "Error"), "message": err.get("message", ""), "traceback": err.get("traceback", ""),
                        "recoverable": True}
    job.result = out
    return out
