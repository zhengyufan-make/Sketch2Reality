"""Synthetic, known-ground-truth illumination test. Not real photo validation."""
import csv,json,sys
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw,ImageFont
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from s2r.ranking import prepare
from s2r.sketch_clean import clean_sketch

CASES=[("house","20261209-202930-98771782"),("cat","20261209-203328-a60d2261"),
       ("car","20261209-205904-79090540"),("sailboat","20261209-205950-331b2b57"),
       ("flower","20261209-210032-5b359cd9"),("mug","20261209-210104-79bdd118")]
def metrics(pred,truth):
    tp=int((pred & truth).sum());fp=int((pred & ~truth).sum());fn=int((~pred & truth).sum())
    precision=tp/max(1,tp+fp);recall=tp/max(1,tp+fn)
    return {"precision":precision,"recall":recall,"f1":2*precision*recall/max(1e-9,precision+recall),"fp":fp,"fn":fn}
def main():
    out=ROOT/"outputs/course-preprocess-controls";out.mkdir(parents=True,exist_ok=True)
    data=[];font=ImageFont.truetype("arial.ttf",16)
    cases=[(label,rid,tone) for label,rid in CASES for tone in ("dark","faint")]
    board=Image.new("RGB",(4*220+20,len(cases)*250+20),"white");d=ImageDraw.Draw(board)
    for i,(label,rid,tone) in enumerate(cases):
        path=ROOT/"outputs/runs"/rid/"sketch.png"
        with Image.open(path) as im:paper,ink=prepare(im.convert("RGB"))
        mask=ink.astype(bool);h,w=mask.shape
        # Known deterministic shadow and faint graphite; original ink is reference.
        x=np.linspace(75,230,w,dtype=np.float32)
        bg=np.tile(x,(h,1))
        rng=np.random.default_rng(100+i)
        values=np.clip(bg+rng.normal(0,1.5,(h,w)),0,255)
        graphite=.52 if tone=="dark" else .94
        values[mask]*=graphite
        photo=Image.fromarray(values.astype(np.uint8),"L").convert("RGB")
        baseline=np.asarray(photo.convert("L"))<128
        clean=clean_sketch(photo,.55);actual=np.asarray(clean.convert("L"))<128
        stronger=np.asarray(clean_sketch(photo,.80).convert("L"))<128
        old,new,high=metrics(baseline,mask),metrics(actual,mask),metrics(stronger,mask)
        data.append({"case":label,"tone":tone,"run":rid,"baseline":old,"normalized":new,"sensitivity_0_8":high,
                     "construction":f"synthetic gradient 75..230, ink*{graphite}, noise sigma 1.5, seed 100+i"})
        y=10+i*250;d.text((10,y),label+" / "+tone,fill="black",font=font)
        for j,(im,name) in enumerate([(paper,"Known sketch"),(photo,"Synthetic shadow"),(Image.fromarray((~baseline*255).astype(np.uint8)),"Fixed threshold"),(clean,"Normalized")]):
            x0=10+j*220;board.paste(im.convert("RGB").resize((210,210)),(x0,y+20));d.text((x0,y+232),name,fill="black",font=font)
        print(f"{label}/{tone}: fixed_f1={old['f1']:.4f}, normal_f1={new['f1']:.4f}, high_f1={high['f1']:.4f}; recall normal/high={new['recall']:.4f}/{high['recall']:.4f}")
    board.save(out/"comparison.jpg",quality=92)
    (out/"metrics.json").write_text(json.dumps(data,indent=2,ensure_ascii=False),encoding="utf-8")
    with (out/"metrics.csv").open("w",encoding="utf-8-sig",newline="") as f:
        wr=csv.DictWriter(f,fieldnames=["case","tone","fixed_f1","normalized_f1","high_f1","fixed_recall","normalized_recall","high_recall","fixed_precision","normalized_precision","high_precision"]);wr.writeheader()
        for r in data:wr.writerow({"case":r["case"],"tone":r["tone"],"fixed_f1":r["baseline"]["f1"],"normalized_f1":r["normalized"]["f1"],"high_f1":r["sensitivity_0_8"]["f1"],"fixed_recall":r["baseline"]["recall"],"normalized_recall":r["normalized"]["recall"],"high_recall":r["sensitivity_0_8"]["recall"],"fixed_precision":r["baseline"]["precision"],"normalized_precision":r["normalized"]["precision"],"high_precision":r["sensitivity_0_8"]["precision"]})
    print("PREPROCESS CONTROL: 12 synthetic shadows (6 sketches x 2 darkness); original sketch threshold as ground truth; no real-photo claim")
if __name__=="__main__":main()
