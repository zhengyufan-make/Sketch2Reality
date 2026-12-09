"""Make unscored, blinded comparison sheets for real human evaluators."""
import csv,json,random,sys
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
ROOT=Path(__file__).resolve().parents[1]
run_dir=ROOT/("outputs/course-replay-v2" if "--extended" in sys.argv[1:] else "outputs/course-replay-v1")
src=run_dir/"ablation.json"
out=run_dir/"blind-review";out.mkdir(parents=True,exist_ok=True)
existing=out/"ratings_template.csv"
if existing.exists():
    with existing.open(encoding="utf-8-sig",newline="") as f:
        previous=list(csv.DictReader(f))
    answer_fields=("structure_best_A_to_D","semantic_best_A_to_D","visual_preference_A_to_D","notes")
    if any(any(row.get(k,"").strip() for k in answer_fields) for row in previous):
        raise SystemExit("评价表已有填写内容，为保护数据不会覆盖。请复制到新目录后再生成。")
rows=json.loads(src.read_text(encoding="utf-8"))
rng=random.Random(19421109);rng.shuffle(rows)
key={};form=[]
try: font=ImageFont.truetype("arial.ttf",18)
except OSError: font=ImageFont.load_default()
for i,row in enumerate(rows,1):
    run=ROOT/"outputs/runs"/row["run"]
    report=json.loads((run/"scores.json").read_text(encoding="utf-8"))
    choices=list(range(1,5));rng.shuffle(choices)
    labels="ABCD";case=f"Q{i:02}"
    canvas=Image.new("RGB",(1140,290),"white");d=ImageDraw.Draw(canvas)
    files=[run/"sketch.png"]+[run/report["candidates"][slot-1]["file"] for slot in choices]
    for j,p in enumerate(files):
        with Image.open(p) as im:
            im=im.convert("RGB");im.thumbnail((210,235),Image.Resampling.LANCZOS)
            x=10+j*225;canvas.paste(im,(x+(210-im.width)//2,30))
        d.text((10+j*225,5),"Sketch" if j==0 else labels[j-1],fill="black",font=font)
    canvas.save(out/(case+".jpg"),quality=94)
    key[case]={"run":row["run"],"label":row["case"],"A_B_C_D_slots":choices,
               "policies":{k:labels[choices.index(row[k])] for k in ("fixed","semantic","legacy","multiscale")}}
    form.append({"case":case,"description":report["text"],"style":report["style"],
                 "structure_best_A_to_D":"","semantic_best_A_to_D":"",
                 "visual_preference_A_to_D":"","notes":""})
with (out/"ratings_template.csv").open("w",newline="",encoding="utf-8-sig") as f:
    writer=csv.DictWriter(f,fieldnames=list(form[0]));writer.writeheader();writer.writerows(form)
(out/"blind_key.json").write_text(json.dumps(key,ensure_ascii=False,indent=2),encoding="utf-8")
print(f"BLIND REVIEW READY: {len(form)} sheets; empty ratings; private policy key separate")
