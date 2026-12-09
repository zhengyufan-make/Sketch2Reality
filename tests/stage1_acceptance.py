"""Exercise styles, control strengths and invalid inputs against the running GUI."""
import hashlib
import json
import sys
import uuid
from pathlib import Path
import requests

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tests.ui_smoke import encoded

URL = "http://127.0.0.1:7860"
session = requests.Session()
session.trust_env = False
config = session.get(URL+"/config", timeout=10).json()
events = {d["api_name"]: i for i, d in enumerate(config["dependencies"]) if d.get("api_name")}
image = encoded(ROOT/"examples/cottage.png")
prompt = "a cozy wooden cottage with a steep roof and a front door, in a pine forest"

def post(name, values):
    return session.post(URL+"/api/"+name, json={"data": values, "fn_index": events[name],
                        "session_hash":uuid.uuid4().hex}, timeout=180)

reports = []
for style, gamma in [("写实摄影",.45), ("电影质感",.45), ("3D 渲染",.45),
                     ("油画",.45), ("写实摄影",.2), ("写实摄影",.8)]:
    response = post("four", ["示例 / 上传",image,None,prompt,style,42,gamma])
    response.raise_for_status()
    data = response.json()["data"]
    assert len(data[1]) == 4 and "★" in data[2] and int(data[3]) in range(1,5)
    directory = ROOT/data[6].split("`")[1]
    scores = json.loads((directory/"scores.json").read_text(encoding="utf-8"))
    assert scores["style"] == style and scores["gamma"] == gamma
    assert [r["seed"] for r in scores["candidates"]] == [42,43,44,45]
    hashes = [hashlib.sha256((directory/r["file"]).read_bytes()).hexdigest() for r in scores["candidates"]]
    assert len(set(hashes)) == 4
    reports.append({"style":style,"gamma":gamma,"run":directory.relative_to(ROOT).as_posix(),
                    "pick":scores["recommended"],"hashes":hashes})
    print(f"PASS style={style} gamma={gamma} four=4 recommended={scores['recommended']} run={directory.name}",flush=True)

assert reports[4]["hashes"] != reports[5]["hashes"]
for args in [["在线手绘",None,None,prompt,"写实摄影",42,.45],
             ["示例 / 上传",image,None,"","写实摄影",42,.45]]:
    response = post("four",args)
    assert not response.ok
    print("PASS invalid_input rejected",flush=True)
out = ROOT/"outputs"/"stage1-acceptance.json"
out.write_text(json.dumps(reports,ensure_ascii=False,indent=2),encoding="utf-8")
print("PASS gamma .2 vs .8 candidates differ; saved outputs/stage1-acceptance.json")
