"""Reference-palette/brightness controls on existing generated results."""
import csv,json,sys,hashlib
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw,ImageFont
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from s2r.palette import recolor
from s2r.presets import color_card
CASES=[("car","20261209-205904-79090540"),("sailboat","20261209-205950-331b2b57"),
       ("flower","20261209-210032-5b359cd9"),("mug","20261209-210104-79bdd118")]
OPTIONS=[("Original",0.,0.),("Warm 0.35",.35,0.),("Warm 0.70",.7,0.),
         ("Warm 1.00",1.,0.),("Warm 0.70 / light +0.35",.7,.35)]
def ycc(im):
    a=np.asarray(im.convert("RGB"),dtype=np.float32)
    y=a@np.array([.299,.587,.114],np.float32)
    return y,np.stack(((a[:,:,2]-y)/1.772,(a[:,:,0]-y)/1.402),axis=2)
def main():
    out=ROOT/"outputs/course-color-controls";out.mkdir(parents=True,exist_ok=True)
    ref=color_card("日落暖金");_,refc=ycc(ref);refmean=refc.mean((0,1))
    font=ImageFont.truetype("arial.ttf",15);board=Image.new("RGB",(5*220+20,len(CASES)*250+20),"white");draw=ImageDraw.Draw(board)
    rows=[]
    for i,(name,rid) in enumerate(CASES):
        run=ROOT/"outputs/runs"/rid;r=json.loads((run/"scores.json").read_text(encoding="utf-8"))
        slot=r["recommended"];p=run/r["candidates"][slot-1]["file"];digest=hashlib.sha256(p.read_bytes()).hexdigest()
        with Image.open(p) as im:source=im.convert("RGB")
        y0,_=ycc(source);folder=out/name;folder.mkdir(exist_ok=True)
        for j,(label,strength,brightness) in enumerate(OPTIONS):
            image=recolor(source,ref,strength,brightness);image.save(folder/f"variant-{j}.png")
            y,c=ycc(image);drift=float(np.abs(y-y0).mean())
            chroma_distance=float(np.linalg.norm(c.mean((0,1))-refmean))
            if strength==0 and brightness==0:assert image.tobytes()==source.tobytes()
            if brightness==0:assert np.abs(y-y0).max()<=.51
            row={"case":name,"run":rid,"slot":slot,"strength":strength,"brightness":brightness,
                 "mean_y":float(y.mean()),"mean_y_abs_change":drift,"mean_chroma_distance":chroma_distance}
            rows.append(row)
            x=10+j*220;yy=10+i*250
            draw.text((x,yy),name+" / "+label,fill="black",font=font)
            board.paste(image.resize((210,210)),(x,yy+22))
        assert hashlib.sha256(p.read_bytes()).hexdigest()==digest
        print(name,"source slot",slot,"variants",len(OPTIONS),"source unchanged")
    board.save(out/"comparison.jpg",quality=92)
    with (out/"metrics.csv").open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    (out/"metrics.json").write_text(json.dumps(rows,ensure_ascii=False,indent=2),encoding="utf-8")
    print("COLOR CONTROL: 4 real candidates x 5 settings; brightness-zero Y preserved; originals unchanged")
if __name__=="__main__":main()
