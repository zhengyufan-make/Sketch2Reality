"""Run UI callbacks using local Gradio HTTP events, including state guards."""
import sys,uuid
from pathlib import Path
import requests

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from tests.ui_smoke import encoded, rgb
url=sys.argv[1] if len(sys.argv)>1 else "http://127.0.0.1:7864"
s=requests.Session();s.trust_env=False
cfg=s.get(url+"/config",timeout=5).json()
events={d["api_name"]:i for i,d in enumerate(cfg["dependencies"]) if d.get("api_name")}
sid=uuid.uuid4().hex
def post(name,data):
    return s.post(url+"/api/"+name,json={"data":data,"fn_index":events[name],"session_hash":sid},timeout=45)

img=encoded(ROOT/"outputs/deer-auto-rectified.png")
other=encoded(ROOT/"examples/cottage.png")
response=post("preview_ink",[img,.55]); response.raise_for_status()
data=response.json()["data"]
assert data[0] is not None and "已提取线稿" in data[2]
bad=post("apply_ink",[other,None])
assert not bad.ok
ok=post("apply_ink",[img,None]);ok.raise_for_status()
assert "已将线稿用于生成" in ok.json()["data"][1]
cards=[]
for name in ("月夜冷蓝","日落暖金","森林自然","梦幻紫粉","电影青橙","黑白银灰"):
    r=post("choose_palette",[name]);r.raise_for_status()
    d=r.json()["data"]; assert d[0] and d[2] is None
    cards.append(rgb(d[0]))
assert len(set(cards))==6
custom=post("choose_palette",["自定义参考图"]);custom.raise_for_status()
assert custom.json()["data"][0]["value"] is None
print("UI PASS: deer ink preview+apply; changed-input rejected; 6 distinct cards; custom mode")
