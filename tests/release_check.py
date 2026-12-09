"""Replay saved release checks; the live GPU/UI smoke is in ui_smoke.py."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
DEMO = ROOT/"outputs/runs/20261208-102823-f12a9b36"
OLD = ROOT/"history/pre-multiselect"


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def pixels(p):
    with Image.open(p) as im:
        assert im.size == (512,512)
        return im.convert("RGB").tobytes()


def baseline():
    src = ROOT/"upstream/assets/examples/sketch_input.png"
    fixed = ROOT/"outputs/sketch_input.png"
    assert digest(src) == "ccaadbcdb23f073024b41f277738f6384240ea48285565986c8730395f8264e4"
    assert digest(ROOT/"upstream/src/inference_paired.py") == "0d016e4e986b1305afb72e033329ae749bf78345d5be324c533e4c1ac617615a"
    assert digest(fixed) == "f3aa992f56da1d1e898c1164fb87e1c661ce3f820a83871bb03bd4262340b982"
    pixels(fixed)
    print("BASELINE PASS: seed42, 1x512x512")


def modified():
    import numpy as np
    from s2r.palette import recolor
    from s2r.ranking import best, fuse
    assert pixels(ROOT/"outputs/sketch_input.png") == pixels(ROOT/"outputs/four-pick-baseline/loader-seed42.png")
    data = json.loads((DEMO/"scores.json").read_text(encoding="utf-8"))
    rows = data["candidates"]
    assert len({pixels(DEMO/c["file"]) for c in rows}) == 4
    assert [c["seed"] for c in rows] == [42,43,44,45]
    scores = fuse([r["structure"] for r in rows],[r["semantic_cosine"] for r in rows])
    np.testing.assert_allclose(scores,[r["joint"] for r in rows])
    assert best(scores)+1 == data["recommended"] == 4
    rec = DEMO/"palettes/slot-4-c1c6340e"
    with Image.open(DEMO/rows[3]["file"]) as raw, Image.open(rec/"reference.png") as ref:
        result = pixels(rec/"colored.png")
        assert result == recolor(raw,ref,.70).tobytes() != raw.tobytes()
    print("MODIFIED PASS: four=4, pick=4, palette=changed")


def rollback():
    bash = Path(os.environ.get("ProgramFiles","C:/Program Files"))/"Git/bin/bash.exe"
    sh = str(bash) if bash.is_file() else shutil.which("bash")
    if not sh:
        raise SystemExit("Install Git Bash to test rollback.")
    entries = [line.split() for line in (OLD/"entry-hashes.txt").read_text().splitlines()]
    with tempfile.TemporaryDirectory(prefix="s2r-rollback-",dir=ROOT/"outputs") as tmp:
        copy = Path(tmp)
        for name,old,new in entries:
            assert digest(ROOT/name) == new
            shutil.copyfile(ROOT/name, copy/name)
        r = subprocess.run([sh,"./ROLLBACK.sh",copy.relative_to(ROOT).as_posix()],
                           cwd=ROOT,check=True,capture_output=True)
        assert b"Restored original launcher, setup and README." in r.stdout
        for name,old,new in entries:
            assert digest(copy/name) == old == digest(OLD/name)
            assert digest(ROOT/name) == new
        old_entry = (copy/"start.ps1").read_text(encoding="utf-8-sig")
        assert ".venv-conda" in old_entry and "sketch2reality.py" in old_entry
    print("ROLLBACK PASS: 3 restored on copy, new entry intact")


if __name__ == "__main__":
    {"baseline":baseline,"modified":modified,"rollback":rollback}[sys.argv[1]]()
