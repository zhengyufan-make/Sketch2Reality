"""Exercise all three course modules through real Gradio callbacks."""
import json,sys,uuid,base64,io
from pathlib import Path
import requests
from PIL import Image
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from tests.ui_smoke import encoded
url=sys.argv[1] if len(sys.argv)>1 else "http://127.0.0.1:7866"
s=requests.Session();s.trust_env=False
c=s.get(url+"/config",timeout=5).json()
fns={d["api_name"]:i for i,d in enumerate(c["dependencies"]) if d.get("api_name")}
sid=uuid.uuid4().hex
def post(name,data):
    r=s.post(url+"/api/"+name,json={"data":data,"fn_index":fns[name],"session_hash":sid},timeout=180)
    r.raise_for_status();return r.json()["data"]
def rgb(data):
    with Image.open(io.BytesIO(base64.b64decode(data.split(",",1)[1]))) as im:return im.convert("RGB")
deer=encoded(ROOT/"outputs/deer-auto-rectified.png")
preview=post("preview_ink",[deer,.55])
assert len(preview)==4 and len(preview[3])==4
assert "系统不会自动删除" in preview[2]
out=post("four",["示例 / 上传",preview[0],None,"a white deer with antlers in the forest","写实摄影",42,.45])
run=ROOT/out[6].split("`")[1];slot=out[3]
report=json.loads((run/"scores.json").read_text(encoding="utf-8"))
assert len(report["structure_components"])==4
assert report["structure_method"]=="spatial-multiscale-v1"
idx=int(slot)-1
assert abs(report["candidates"][idx]["structure"]-report["structure_components"][idx]["total"])<1e-10
detail=post("inspect_structure",[None,slot])
assert len(detail)==3 and "整体尺度" in detail[2] and rgb(detail[0]).size==(512,512)
ref=encoded(ROOT/"examples/blue-hour.png")
colored=post("palette",[None,slot,ref,.7,.35])[0]
hist=post("inspect_histogram",[None,slot,colored])
assert rgb(hist[0]).size==(768,360)
print(f"COURSE UI PASS: 4 stages; 4 candidates; saved multiscale scores; edge map; luminance histogram; run={run.name}")
