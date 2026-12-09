"""Verify local model files; opt-in fetching only for missing entries."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def ok(path, spec):
    if path.stat().st_size != spec["bytes"]:
        return False
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest() == spec["sha256"]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--fetch", action="store_true", help="Download missing files only; never replace an existing weight.")
    args = ap.parse_args()
    files = json.loads((ROOT/"models.lock.json").read_text(encoding="utf-8"))
    for spec in files:
        dest = ROOT/"models"/spec["path"]
        if not dest.exists() and args.fetch:
            dest.parent.mkdir(parents=True, exist_ok=True)
            part = dest.with_suffix(dest.suffix + ".part")
            subprocess.run(["curl.exe" if os.name=="nt" else "curl", "-fLsS", "--retry","3",
                            "--connect-timeout","15", "-C","-", "-o",str(part),spec["url"]],check=True)
            if not ok(part,spec):
                raise SystemExit(f"Checksum failed; kept partial file: {part.name}")
            part.rename(dest)
        if not dest.is_file():
            raise SystemExit(f"Missing: {spec['path']} (use --fetch)")
        if not ok(dest, spec):
            raise SystemExit(f"SHA256/size mismatch for {spec['path']}; existing file was not changed.")
    print(f"MODELS PASS: {len(files)} sizes and SHA256 digests verified.")


if __name__ == "__main__":
    main()
