"""Verify recorded artifacts and recreate safe legacy symlinks."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "configs/artifact_manifest.json"


def contained(relative: str) -> Path:
    path = (ROOT / relative).resolve(strict=False)
    if not path.is_relative_to(ROOT):
        raise ValueError(f"path escapes repository: {relative}")
    return path


def digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("verify", "restore-links"))
    args = parser.parse_args()
    entries = json.loads(MANIFEST.read_text())["artifacts"]
    failed = []
    restored = 0
    for item in entries:
        source = contained(item["path"])
        if not source.is_file() or source.stat().st_size != item["bytes"] or digest(source) != item["sha256"]:
            failed.append(item["path"])
            continue
        if args.action == "restore-links":
            legacy = contained(item["legacy_path"])
            if legacy.exists() or legacy.is_symlink():
                if legacy.resolve() != source:
                    failed.append(item["legacy_path"])
                continue
            legacy.parent.mkdir(parents=True, exist_ok=True)
            legacy.symlink_to(source)
            restored += 1
    print(f"checked={len(entries)} restored={restored} failed={len(failed)}")
    if failed:
        for path in failed[:20]:
            print(f"failed: {path}")
        raise SystemExit(1)


if __name__ == "__main__":
    main()
