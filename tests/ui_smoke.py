"""Exercise the actual localhost Gradio events (no browser clicks simulated)."""
import argparse
import base64
import hashlib
import io
import uuid
from pathlib import Path

import requests
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]


def encoded(path):
    return "data:image/png;base64," + base64.b64encode(path.read_bytes()).decode("ascii")


def rgb(data):
    with Image.open(io.BytesIO(base64.b64decode(data.split(",", 1)[1]))) as im:
        return im.convert("RGB").tobytes()


def check(url):
    session = requests.Session()
    session.trust_env = False
    assert session.get(url, timeout=5).status_code == 200
    config = session.get(url+"/config", timeout=10).json()
    events = {d["api_name"]: i for i, d in enumerate(config["dependencies"]) if d.get("api_name")}
    token = uuid.uuid4().hex
    def post(name, data):
        res = session.post(url+"/api/"+name, json={"data": data, "fn_index": events[name], "session_hash": token}, timeout=180)
        if not res.ok:
            raise AssertionError(f"{name}: HTTP {res.status_code}: {res.text[:400]}")
        return res.json()["data"]

    sketch = encoded(ROOT/"examples/cottage.png")
    ref = encoded(ROOT/"examples/blue-hour.png")
    # GUI handles its own images; session state is a server-side run ID.
    data = post("four", ["在线手绘", None, sketch,
                         "a cozy wooden cottage with a steep roof and a front door, in a pine forest",
                         "写实摄影", 42, .45])
    assert len(data[1]) == 4 and "★" in data[2]
    top = int(data[3])
    assert data[5] is None and len(rgb(data[4])) == 512*512*3
    run = ROOT / data[6].split("`")[1]
    paths = sorted(run.glob("candidate-*.png")) + [run/"scores.json"]
    assert len(paths) == 5
    def hashes():
        return [hashlib.sha256(p.read_bytes()).digest() for p in paths]
    prev = hashes()
    other = str(top % 4 + 1)
    chosen, cleared, _ = post("choose", [None, other])
    assert cleared is None
    with Image.open(paths[int(other)-1]) as raw:
        assert rgb(chosen) == raw.convert("RGB").tobytes()
    zero, _ = post("palette", [None, other, ref, 0, 0])
    full, _ = post("palette", [None, other, ref, .70, 0])
    assert rgb(zero) == rgb(chosen) and rgb(full) != rgb(chosen)
    assert hashes() == prev
    print(f"UI PASS: HTTP 200; four=4; recommended={top}; manual={other}; palette0=identity; palette70=changed; originals+scores=unchanged")
    return run


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:7860")
    check(ap.parse_args().url)
