"""Commit-reveal sealing for held-out instance generation.

`seal` draws a secret seed, stores it outside the repository with owner-only permissions, and
prints its SHA-256 to commit before the system freeze. `reveal` checks the stored seed against the
committed hash; only after freezing may a generator use that seed.
"""

from __future__ import annotations

import argparse
import hashlib
import os
from pathlib import Path
import secrets


def digest(seed: str) -> str:
    return hashlib.sha256(seed.encode()).hexdigest()


def seal(path: Path) -> None:
    if path.exists():
        msg = f"{path} already exists; refusing to replace a sealed seed"
        raise SystemExit(msg)
    seed = secrets.token_hex(32)
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(descriptor, "w") as output:
        output.write(seed)
    print(digest(seed))


def reveal(path: Path, committed: str) -> None:
    seed = path.read_text().strip()
    if digest(seed) != committed:
        msg = "stored seed does not match the committed hash"
        raise SystemExit(msg)
    print(seed)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["seal", "reveal"])
    parser.add_argument("--path", type=Path, required=True)
    parser.add_argument("--committed")
    args = parser.parse_args()
    if args.command == "seal":
        seal(args.path)
    else:
        reveal(args.path, args.committed or "")


if __name__ == "__main__":
    main()
