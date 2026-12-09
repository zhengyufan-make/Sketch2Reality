"""End-to-end local event test, including independently controlled brightness."""
import hashlib, json, sys, uuid
from pathlib import Path
import requests
import numpy as np
from PIL import Image
import base64, io
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from tests.ui_smoke import encoded
url=sys.argv[1] if len(sys.argv)>1 else "http://127.0.0.1:7865"
s=requests.Session();s.trust_env=False
config=s.get(url+"/config",timeout=5).json()
fns={d["api_name"]:i for i,d in enumerate(config["dependencies"]) if d.get("api_name")}
sid=uuid.uuid4().hex
def post(name,data):
    r=s.post(url+"/api/"+name,json={"data":data,"fn_index":fns[name],"session_hash":sid},timeout=180)
    r.raise_for_status();return r.json()["data"]
def luma(data):
    with Image.open(io.BytesIO(base64.b64decode(data.split(",",1)[1]))) as im:
        return np.asarray(im.convert("RGB"),dtype=np.float32)@np.array([.299,.587,.114])

img=encoded(ROOT/"examples/cottage.png")
out=post("four",["示例 / 上传",img,None,"a cozy wooden cottage in a forest","写实摄影",42,.45])
run=ROOT/out[6].split("`")[1]
slot=out[3]
report=json.loads((run/"scores.json").read_text(encoding="utf-8"))
candidate=run/report["candidates"][int(slot)-1]["file"]
before=hashlib.sha256(candidate.read_bytes()).hexdigest()
ref=post("choose_palette",["雪境冰晶"])[0]
unchanged=post("palette",[None,slot,ref,.7,0])[0]
bright=post("palette",[None,slot,ref,.7,.55])[0]
assert luma(bright).mean()>luma(unchanged).mean()+5
assert hashlib.sha256(candidate.read_bytes()).hexdigest()==before
print("UI BRIGHTNESS PASS: 18-card preset; +0.55 brighter than 0; candidate unchanged")
