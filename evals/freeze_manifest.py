"""Record everything that defines a frozen evaluation condition, as hashes, before the held-out run."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import urllib.request

REPO = Path(__file__).resolve().parents[1]


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_tree(root: Path, pattern: str = "**/*") -> str:
    digest = hashlib.sha256()
    for path in sorted(p for p in root.glob(pattern) if p.is_file() and "__pycache__" not in p.parts):
        digest.update(path.relative_to(root).as_posix().encode() + b"\0" + path.read_bytes() + b"\0")
    return digest.hexdigest()


def git(*args: str) -> bytes:
    return subprocess.run(["git", *args], cwd=REPO, check=True, capture_output=True,
                          env={"PATH": "/usr/bin:/bin:/usr/local/bin:/opt/homebrew/bin"}).stdout


def first_request(path: Path) -> dict:
    body = json.loads(path.read_text(encoding="utf-8"))
    body = body.get("body", body)
    return {"system_prompt_sha256": sha256_bytes(body["messages"][0]["content"].encode()),
            "tool_specs_sha256": sha256_bytes(json.dumps(body["tools"], sort_keys=True).encode()),
            "tool_names": sorted(t["function"]["name"] for t in body["tools"]),
            "decoding": {k: body.get(k) for k in ("model", "temperature", "max_tokens", "enable_thinking")}}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--condition", required=True)
    parser.add_argument("--gateway-binary", type=Path)
    parser.add_argument("--worker-url", help="running worker whose /tools schema is frozen")
    parser.add_argument("--first-request", type=Path, help="a recorded first model request of this condition")
    parser.add_argument("--seed-sha256", required=True, help="output of `evals.seal_testset seal`")
    parser.add_argument("--config", type=Path, required=True, help="JSON: model, provider, budgets, retries, ablation")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        msg = f"{args.output} exists; a frozen manifest is never overwritten"
        raise SystemExit(msg)
    manifest = {
        "condition": args.condition,
        "git_head": git("rev-parse", "HEAD").decode().strip(),
        "worktree_diff_sha256": sha256_bytes(git("diff", "HEAD", "--binary")),
        "untracked_files_sha256": sha256_bytes(git("ls-files", "--others", "--exclude-standard")),
        "skills_sha256": sha256_tree(REPO / "skills"),
        "graders_sha256": sha256_tree(REPO / "evals", "*.py"),
        "test_seed_sha256": args.seed_sha256,
        "config": json.loads(args.config.read_text(encoding="utf-8")),
    }
    if args.gateway_binary:
        manifest["gateway_binary_sha256"] = sha256_bytes(args.gateway_binary.read_bytes())
    if args.worker_url:
        with urllib.request.urlopen(args.worker_url.rstrip("/") + "/tools", timeout=30) as response:
            manifest["worker_tools_sha256"] = sha256_bytes(json.dumps(json.load(response), sort_keys=True).encode())
    if args.first_request:
        manifest.update(first_request(args.first_request))
    args.output.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
