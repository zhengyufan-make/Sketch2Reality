"""Controlled scoring stress test. Candidates are manipulated sketch copies,
not model outputs. Never overwrite source runs or label estimates human scores."""
import csv,json,hashlib,sys
from pathlib import Path
import cv2,numpy as np
from PIL import Image,ImageDraw,ImageFont
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from s2r.ranking import prepare,sample_strokes,structure_details,structure_score

CASES=[
 ("house","20261209-202930-98771782"),
 ("cat","20261209-203328-a60d2261"),
 ("deer","20261209-200601-c4556c1b"),
 ("car","20261209-205904-79090540"),
 ("sailboat","20261209-205950-331b2b57"),
 ("flower","20261209-210032-5b359cd9"),
 ("mug","20261209-210104-79bdd118")]

def translate(a,dx,dy):
    h,w=a.shape[:2]
    return cv2.warpAffine(a,np.float32([[1,0,dx],[0,1,dy]]),(w,h),
                          flags=cv2.INTER_NEAREST,borderValue=(255,255,255))

def erase_dense_ink(a,stroke):
    # Pick a 72x72 interior patch with the most sketch-skeleton pixels.
    n=72
    count=cv2.boxFilter(stroke.astype(np.float32),-1,(n,n),normalize=False)
    count[:n,:]=0;count[-n:,:]=0;count[:,:n]=0;count[:,-n:]=0
    y,x=np.unravel_index(int(count.argmax()),count.shape)
    y0,y1=y-n//2,y+n//2;x0,x1=x-n//2,x+n//2
    result=a.copy();result[y0:y1,x0:x1]=255
    removed=float(stroke[y0:y1,x0:x1].sum()/max(1,stroke.sum()))
    return result,(int(x0),int(y0),int(x1),int(y1)),removed

def grid_texture(a,stroke):
    # Black grid is added only where sketch skeleton is >18px away.
    far=cv2.distanceTransform((~stroke).astype(np.uint8),cv2.DIST_L2,5)>18
    yy,xx=np.indices(stroke.shape)
    grid=((xx%9==0)|(yy%9==0)) & far
    # Contrast against existing background: black lines on bright areas and
    # white lines on dark areas, otherwise black-on-black would do nothing.
    result=a.copy()
    gray=cv2.cvtColor(a,cv2.COLOR_RGB2GRAY)
    result[grid]=np.where(gray[grid,None] < 128, 255, 0)
    return result

def record(out,name,case,im,samples):
    p=out/case/name;p.parent.mkdir(parents=True,exist_ok=True)
    Image.fromarray(im).save(p)
    detail=structure_details(Image.fromarray(im),samples)
    return {"total":detail["total"],"coarse":detail["coarse"],"fine":detail["fine"],
            "coarse_clutter":detail["coarse_clutter"],"fine_clutter":detail["fine_clutter"],
            "legacy":structure_score(Image.fromarray(im),samples),"image":p.relative_to(ROOT).as_posix()}

def main():
    out=ROOT/"outputs/course-stress-v1";out.mkdir(parents=True,exist_ok=True)
    rows=[];result=[]
    for label,rid in CASES:
        run=ROOT/"outputs/runs"/rid
        path=run/"sketch.png";saved_hash=hashlib.sha256(path.read_bytes()).hexdigest()
        with Image.open(path) as im: paper,ink=prepare(im.convert("RGB"))
        samples=sample_strokes(ink);stroke=samples[0]
        src=np.repeat((255-ink*255)[:,:,None],3,axis=2).astype(np.uint8)
        erased,box,frac=erase_dense_ink(src,stroke)
        variants={"aligned.png":src, "shifted.png":translate(src,24,16),
                  "erased.png":erased,"background_grid.png":grid_texture(src,stroke)}
        measures={n.replace(".png",""):record(out,n,label,a,samples) for n,a in variants.items()}
        report=json.loads((run/"scores.json").read_text(encoding="utf-8"))
        chosen=report["recommended"]
        realpath=run/report["candidates"][chosen-1]["file"]
        with Image.open(realpath) as im: real=np.asarray(im.convert("RGB")).copy()
        real_before=hashlib.sha256(realpath.read_bytes()).hexdigest()
        erased_real,_,_=erase_dense_ink(real,stroke)
        real_variants={"real_original.png":real,"real_shifted.png":translate(real,24,16),
                       "real_erased.png":erased_real,"real_background_grid.png":grid_texture(real,stroke)}
        real_measures={n.replace(".png",""):record(out,n,label,a,samples) for n,a in real_variants.items()}
        baseline=measures["aligned"]["total"]
        row={"case":label,"run":rid,"aligned":baseline,
             "shifted":measures["shifted"]["total"],
             "erased":measures["erased"]["total"],
             "background_grid":measures["background_grid"]["total"],
             "erased_stroke_fraction":frac, "real_slot":chosen,
             "real_original":real_measures["real_original"]["total"],
             "real_shifted":real_measures["real_shifted"]["total"],
             "real_erased":real_measures["real_erased"]["total"],
             "real_background_grid":real_measures["real_background_grid"]["total"]}
        rows.append(row);result.append(dict(row,erasure_xyxy=box,measures=measures,real_measures=real_measures))
        assert hashlib.sha256(path.read_bytes()).hexdigest()==saved_hash
        assert hashlib.sha256(realpath.read_bytes()).hexdigest()==real_before
    with (out/"summary.csv").open("w",newline="",encoding="utf-8-sig") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    (out/"results.json").write_text(json.dumps(result,indent=2,ensure_ascii=False),encoding="utf-8")
    for r in rows:
        print("{case}: aligned={aligned:.3f} shifted={shifted:.3f} erased={erased:.3f} texture={background_grid:.3f} erased_fraction={erased_stroke_fraction:.3f}".format(**r))
        print("  generated: original={real_original:.3f} shifted={real_shifted:.3f} erased={real_erased:.3f} texture={real_background_grid:.3f}".format(**r))
    print("STRESS COMPLETE: seven drawn sketches; original source files unchanged; visual results saved")

if __name__=="__main__":main()
