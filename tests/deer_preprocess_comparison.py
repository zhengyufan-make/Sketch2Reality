"""Real GPU A/B: same perspective-rectified sketch, prompt and seeds."""
import sys, json
from pathlib import Path
from PIL import Image
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from s2r.sketch_clean import clean_sketch
from s2r.workflow import generate, read_report, select_raw, sheet

PROMPT=("a majestic white stag with large branching antlers, softly glowing white fur and ethereal divine light, "
        "standing in a misty moonlit enchanted forest, magical luminous aura, realistic wildlife photography")
if __name__ == "__main__":
    photo=Image.open(ROOT/"outputs/deer-auto-rectified.png").convert("RGB")
    cleaned=clean_sketch(photo,.55)
    results=[]
    for name, image in [("raw",photo),("clean",cleaned)]:
        path=generate(image,PROMPT,"写实摄影",42,.45)
        scores=read_report(path)
        results.append((name,path,scores))
        print(name, path.relative_to(ROOT).as_posix(), "recommended",scores["recommended"],flush=True)
    # Same seeds and candidate slots; selected examples remain separately recorded.
    _,a,ar=results[0]; _,b,br=results[1]
    assert [x["seed"] for x in ar["candidates"]] == [x["seed"] for x in br["candidates"]] == [42,43,44,45]
    image=sheet([photo,cleaned,select_raw(a,1),select_raw(b,1)],
                ["Raw input","Cleaned input","Raw generation seed 42","Clean generation seed 42"],
                columns=4,size=256)
    output=ROOT/"outputs/deer-preprocess-comparison.jpg"
    image.save(output,quality=94)
    (ROOT/"outputs/deer-preprocess-comparison.json").write_text(json.dumps({
       "raw":str(a.relative_to(ROOT)),"clean":str(b.relative_to(ROOT)), "seed":42,
       "gamma":.45,"sensitivity":.55,"text":PROMPT},ensure_ascii=False,indent=2),encoding="utf-8")
    print("AB PASS: same prompt, style, gamma and seeds; saved outputs/deer-preprocess-comparison.jpg",flush=True)
