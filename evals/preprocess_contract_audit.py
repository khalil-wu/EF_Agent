"""Post-hoc development audit of explicit constraint retention and recorded costs.

This diagnostic does not rewrite checks.json or replace the independent array verdict.
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path


EXPECTED = {
    "selection": [
        {"op": "pick_channels", "channels": ["C4", "C3"]},
        {"op": "rereference", "method": "car"},
        {"op": "bandpass", "low": 2, "high": 32, "method": "iir", "order": 3, "phase": "zero"},
        {"op": "resample", "target_hz": 100},
    ],
    "line60": [
        {"op": "notch", "freq": 60, "q": 35},
        {"op": "bandpass", "low": .8, "high": 35, "method": "iir", "order": 5, "phase": "zero"},
        {"op": "resample", "target_hz": 120},
    ],
    "open_order": [{"op": "bandpass", "low": 3, "high": 25, "method": "iir", "phase": "zero"}],
    "fir": [
        {"op": "bandpass", "low": 1, "high": 30, "method": "fir", "phase": "zero"},
        {"op": "resample", "target_hz": 80},
    ],
}


def constraint_issues(name: str, requirements: dict) -> list[str]:
    issues = []
    if not requirements.get("full_record"):
        issues.append("explicit full_record requirement not recorded")
    if not requirements.get("exact_steps"):
        issues.append("explicit no-extra-operations requirement not recorded")
    actual = requirements.get("steps") or []
    expected = EXPECTED[name]
    if len(actual) != len(expected):
        issues.append(f"required operation count: {len(actual)} != {len(expected)}")
    for index, (given, wanted) in enumerate(zip(actual, expected)):
        for key, value in wanted.items():
            observed = given.get(key)
            if key == "method" and observed == "average":
                observed = "car"
            if observed != value:
                issues.append(f"step {index + 1} {key}: {observed!r} != {value!r}")
        for key in set(given) - set(wanted):
            issues.append(f"step {index + 1} non-user parameter locked: {key}")
    return issues


def api_usage(directory: Path) -> dict:
    """Count all attempted calls, including canceled/failed requests with unknown usage."""
    statuses, records = Counter(), []
    missing_usage = 0
    for request in sorted(directory.glob("*.request.json")):
        stem = request.name.removesuffix(".request.json")
        meta_path = directory / f"{stem}.meta.json"
        meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
        statuses[str(meta.get("http_status", "unknown"))] += 1
        usage = None
        response = directory / f"{stem}.response"
        if response.exists():
            for line in response.read_text(encoding="utf-8", errors="replace").splitlines():
                if not line.startswith("data:"):
                    continue
                try:
                    body = json.loads(line[5:].strip())
                except json.JSONDecodeError:
                    continue
                if isinstance(body.get("usage"), dict):
                    usage = body["usage"]
        if usage is not None:
            records.append(usage)
        elif meta.get("http_status") != 429:
            missing_usage += 1
    return {
        "requests": sum(statuses.values()), "http_statuses": dict(statuses),
        "reported_prompt_tokens": sum(record.get("prompt_tokens", 0) for record in records),
        "reported_completion_tokens": sum(record.get("completion_tokens", 0) for record in records),
        "calls_without_complete_usage": missing_usage,
        "billing_amount": None, "billing_note": "No provider billing amount returned; token totals are not an invoice.",
    }


def audit_run(root: Path, name: str) -> dict:
    directory = root / name
    sessions = [p for p in (directory / "storage/sessions").glob("*.json") if not p.name.endswith(".meta.json")]
    state = json.loads(sessions[0].read_text(encoding="utf-8")) if sessions else {}
    goals = state.get("preprocessing", [])
    requirements = goals[0].get("requirements", {}) if len(goals) == 1 else {}
    issues = constraint_issues(name, requirements)
    checks_path = directory / "checks.json"
    checks = json.loads(checks_path.read_text()) if checks_path.exists() else {}
    native_path = directory / "native_result.json"
    native = json.loads(native_path.read_text()) if native_path.exists() else {}
    errors = Counter()
    for message in state.get("messages", []):
        if message.get("role") != "tool":
            continue
        try:
            result = json.loads(message.get("content", ""))
        except (TypeError, json.JSONDecodeError):
            continue
        if isinstance(result, dict) and isinstance(result.get("error"), dict):
            errors[result["error"].get("code", "unknown")] += 1
    return {
        "case": name, "array_passed": checks.get("array_passed"),
        "original_development_verdict": checks.get("passed"),
        "explicit_constraint_record_complete": not issues, "retention_issues": issues,
        "runtime_error": checks.get("native_error") or checks.get("error"),
        "seconds": native.get("seconds"), "tool_errors": dict(errors),
        "usage": api_usage(root / "api" / name),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--roots", nargs="+", type=Path, required=True)
    args = parser.parse_args()
    for root in args.roots:
        results = [audit_run(root, name) for name in EXPECTED if (root / name).is_dir()]
        (root / "retention_and_cost_audit.json").write_text(
            json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
        print(root.name, json.dumps(results, ensure_ascii=False))


if __name__ == "__main__":
    main()
