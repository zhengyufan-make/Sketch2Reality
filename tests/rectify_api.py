"""Exercise detection/apply/state isolation via actual Gradio events."""
import base64, io, sys, uuid
from pathlib import Path
import requests
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
url = sys.argv[1] if len(sys.argv)>1 else "http://127.0.0.1:7861"
session = requests.Session()
session.trust_env = False
cfg = session.get(url+"/config",timeout=5).json()
events = {d["api_name"]: i for i,d in enumerate(cfg["dependencies"]) if d.get("api_name")}
sid = uuid.uuid4().hex

def png(path):
    with Image.open(path) as im:
        buf = io.BytesIO()
        im.convert("RGB").save(buf,format="PNG")
        return "data:image/png;base64,"+base64.b64encode(buf.getvalue()).decode("ascii")

def post(name, data):
    return session.post(url+"/api/"+name,json={"data":data,"fn_index":events[name],"session_hash":sid},timeout=30)

synthetic = png(ROOT.parent/"实验5"/"合成测试图.png")
cottage = png(ROOT/"examples/cottage.png")
out = post("retry_rectify",[synthetic])
out.raise_for_status()
data = out.json()["data"]
assert "自动识别完成" in data[-1] and data[0] and data[1]
bad = post("apply_rectify",[cottage,None])
assert not bad.ok
ok = post("apply_rectify",[synthetic,None])
ok.raise_for_status()
assert "已将摆正结果用于生成" in ok.json()["data"][-1]
print("RECTIFY API PASS: synthetic auto=detected; stale-input=rejected; original-input=applied")
