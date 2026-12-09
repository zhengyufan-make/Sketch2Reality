"""Orientation diagnostic on synthetic and saved real candidates; research only."""
import json,sys
from pathlib import Path
from PIL import Image,ImageDraw
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from s2r.ranking import prepare,sample_strokes,structure_details
from s2r.orientation_experimental import orientation_diagnostic

out=ROOT/"outputs/course-stress-v1";out.mkdir(parents=True,exist_ok=True)
sketch=Image.new("RGB",(512,512),"white")
ImageDraw.Draw(sketch).line((110,256,400,256),fill="black",width=3)
aligned=sketch.copy()
perp=Image.new("RGB",sketch.size,"white");d=ImageDraw.Draw(perp)
for x in range(110,401,6): d.line((x,240,x,272),fill="black",width=2)
_,ink=prepare(sketch);samples=sample_strokes(ink)
data={}
for label,im in [("aligned",aligned),("perpendicular",perp)]:
    distance=structure_details(im,samples)
    orient=orientation_diagnostic(sketch,im,samples)
    data[label]={"distance":distance,"orientation":orient}
    im.save(out/("orientation_"+label+".png"))
    print(f"{label}: distance_total={distance['total']:.4f}; fine={distance['fine']:.4f}; orientation={orient['score']:.4f}; coverage={orient['coverage']:.3f}")
sketch.save(out/"orientation_sketch.png")
assert data["aligned"]["orientation"]["score"]>data["perpendicular"]["orientation"]["score"]
real={}
for label,rid in [("house","20261209-202930-98771782"),("cat","20261209-203328-a60d2261"),
                  ("deer","20261209-200601-c4556c1b"),("car","20261209-205904-79090540"),
                  ("sailboat","20261209-205950-331b2b57"),("flower","20261209-210032-5b359cd9"),
                  ("mug","20261209-210104-79bdd118")]:
    run=ROOT/"outputs/runs"/rid
    report=json.loads((run/"scores.json").read_text(encoding="utf-8"))
    with Image.open(run/"sketch.png") as f: source=f.convert("RGB")
    with Image.open(run/report["candidates"][report["recommended"]-1]["file"]) as f: candidate=f.convert("RGB")
    paper, ink=prepare(source)
    record=orientation_diagnostic(paper,candidate,sample_strokes(ink))
    real[label]=record
    print(f"real {label}: orientation={record['score']:.4f}; coverage={record['coverage']:.3f}")
data["real_candidate_diagnostics"]=real
(out/"orientation_probe.json").write_text(json.dumps(data,indent=2),encoding="utf-8")
print("ORIENTATION PROBE PASS: diagnostic only; production ranking unchanged")
