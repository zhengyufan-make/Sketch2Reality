"""Re-score saved identical candidates, without generation or claiming human evaluation."""
import csv,hashlib,json,sys
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from s2r.ranking import prepare,sample_strokes,structure_score,structure_details,structure_visuals,fuse,best
from s2r.sketch_clean import sketch_steps
from s2r.diagnostics import luminance_histogram
from s2r.palette import recolor
from s2r.presets import color_card

RUNS=[
("house_photo","20261209-202930-98771782"),
("house_cinema","20261209-202944-b09aed05"),
("house_3d","20261209-202958-5ea43fa2"),
("house_oil","20261209-203011-c8afa91a"),
("house_low","20261209-203031-f128e6f6"),
("house_high","20261209-203043-9fa123aa"),
("house_prompt","20261209-203057-2e98f864"),
("cat_photo","20261209-203140-6456c331"),
("cat_3d","20261209-203156-f272f73f"),
("cat_oil","20261209-203209-46b6f6ff"),
("cat_neutral_photo","20261209-203328-a60d2261"),
("cat_neutral_3d","20261209-203345-a94c68f8"),
("cat_neutral_oil","20261209-203409-7e9ee888"),
("deer_raw","20261209-200559-a4f8b193"),
("deer_clean","20261209-200601-c4556c1b")]

def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()

def main():
    extended = "--extended" in sys.argv[1:]
    cases=RUNS + ([("car","20261209-205904-79090540"),
                   ("sailboat","20261209-205950-331b2b57"),
                   ("flower","20261209-210032-5b359cd9"),
                   ("mug","20261209-210104-79bdd118")] if extended else [])
    out=ROOT/("outputs/course-replay-v2" if extended else "outputs/course-replay-v1")
    out.mkdir(parents=True,exist_ok=True)
    allrows=[]; jsonrows=[]
    for label,rid in cases:
        run=ROOT/"outputs/runs"/rid
        report=json.loads((run/"scores.json").read_text(encoding="utf-8"))
        paper=Image.open(run/"sketch.png").convert("RGB")
        _,ink=prepare(paper);samples=sample_strokes(ink)
        paths=[run/r["file"] for r in report["candidates"]]
        before=[sha(p) for p in paths]+[sha(run/"scores.json")]
        imgs=[Image.open(p).convert("RGB") for p in paths]
        old=[structure_score(im,samples) for im in imgs]
        detail=[structure_details(im,samples) for im in imgs]
        new=[x["total"] for x in detail]
        cos=[r["semantic_cosine"] for r in report["candidates"]]
        old_pick=best(fuse(old,cos))+1
        new_pick=best(fuse(new,cos))+1
        semantic=best(cos)+1
        row={"case":label,"run":rid,"fixed":1,"semantic":semantic,"legacy":old_pick,"multiscale":new_pick}
        allrows.append(row)
        jsonrows.append(dict(row,legacy_scores=old,multiscale_details=detail,cosine=cos))
        if label in ("house_photo","house_low","cat_neutral_photo","deer_clean"):
            folder=out/label;folder.mkdir(exist_ok=True)
            paper.save(folder/"input.png")
            imgs[old_pick-1].save(folder/"old_pick.png")
            imgs[new_pick-1].save(folder/"new_pick.png")
            edge,overlay=structure_visuals(imgs[new_pick-1],samples)
            edge.save(folder/"candidate_edges.png");overlay.save(folder/"stroke_match.png")
        assert before==[sha(p) for p in paths]+[sha(run/"scores.json")]
    with (out/"ablation.csv").open("w",newline="",encoding="utf-8-sig") as f:
        writer=csv.DictWriter(f,fieldnames=list(allrows[0]));writer.writeheader();writer.writerows(allrows)
    (out/"ablation.json").write_text(json.dumps(jsonrows,ensure_ascii=False,indent=2),encoding="utf-8")
    # Preview actual intermediate processing for the previously rectified deer.
    deer=Image.open(ROOT/"outputs/deer-auto-rectified.png").convert("RGB")
    stages=sketch_steps(deer,.55)
    folder=out/"deer_preprocessing";folder.mkdir(exist_ok=True)
    for name,im in stages.items(): im.save(folder/(name+".png"))
    # Reference and color statistics use one raw candidate; preserve originals.
    deer_run=ROOT/"outputs/runs/20261209-200601-c4556c1b"
    with Image.open(deer_run/"candidate-3-seed-44.png") as f: source=f.convert("RGB")
    ref=color_card("日落暖金");colored=recolor(source,ref,.7,.35)
    luminance_histogram(source,colored).save(out/"deer_palette_histogram.png")
    changed=sum(r["legacy"]!=r["multiscale"] for r in allrows)
    print(f"REPLAY PASS: {len(allrows)} runs; {len(allrows)*4} existing candidates; old_vs_new_different={changed}; originals unchanged")
    print("OUTPUT",out.relative_to(ROOT).as_posix()+"/ablation.csv")

if __name__=="__main__":main()
