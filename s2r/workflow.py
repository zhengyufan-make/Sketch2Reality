import json
import threading
import time
from datetime import datetime
from pathlib import Path
from uuid import uuid4

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .palette import recolor
from .ranking import WEIGHT, STRUCTURE_BAND, TEXT_BAND, best, fuse, prepare, sample_strokes, structure_score, structure_details

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "outputs" / "runs"
STYLES = {"原提示词": "{}", "写实摄影": "a realistic photograph of {}, natural lighting, detailed textures",
          "电影质感": "a cinematic film still of {}, atmospheric lighting, film grain",
          "3D 渲染": "a detailed 3D render of {}, realistic materials, studio lighting",
          "油画": "an oil painting of {}, expressive brushwork, rich pigments"}
DEFAULT_TEXT = "a cozy wooden cottage with a steep roof and a front door, in a pine forest"
GPU_LOCK = threading.Lock()


def read_report(run):
    return json.loads((Path(run) / "scores.json").read_text(encoding="utf-8"))


def _json(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")


def sheet(images, labels, columns=2, size=256):
    rows = (len(images) + columns - 1) // columns
    stride, dy = size + 12, size + 39
    board = Image.new("RGB", (stride*columns + 12, dy*rows + 12), "#f2f1ec")
    draw = ImageDraw.Draw(board)
    try:
        font = ImageFont.truetype("arial.ttf", 15)
    except OSError:
        font = ImageFont.load_default()
    for i, (im, label) in enumerate(zip(images, labels)):
        x, y = 12 + i % columns*stride, 12 + i // columns*dy
        thumb = im.convert("RGB").copy()
        thumb.thumbnail((size, size), Image.Resampling.LANCZOS)
        board.paste(thumb, (x + (size-thumb.width)//2, y + (size-thumb.height)//2))
        draw.text((x, y+size+5), label, fill="#222222", font=font)
    return board


def generate(image, text, style="写实摄影", base_seed=42, gamma=.45, root=RUNS):
    from .engine import generator, render, semantic_scores
    import torch

    text = (text or "").strip()
    if not text:
        raise ValueError("请填写内容描述，例如 a wooden cottage in a pine forest。")
    if style not in STYLES or not 0 <= float(gamma) <= 1:
        raise ValueError("请检查风格或结构强度。")
    seed = int(base_seed)
    if seed != float(base_seed) or not 0 <= seed <= 2**32 - 1:
        raise ValueError("起始种子须为 0 到 4294967295 的整数。")
    seeds = [(seed+i) % 2**32 for i in range(4)]
    paper, ink = prepare(image)
    prompt = STYLES[style].format(text)
    samples = sample_strokes(ink)
    with GPU_LOCK:
        start = time.perf_counter()
        gen = generator()
        torch.cuda.synchronize()
        load = time.perf_counter() - start
        images, gen_times = [], []
        for s in seeds:
            t = time.perf_counter()
            images.append(render(gen, ink, prompt, s, float(gamma)))
            torch.cuda.synchronize()
            gen_times.append(time.perf_counter() - t)
        t = time.perf_counter()
        legacy = [structure_score(im, samples) for im in images]
        details = [structure_details(im, samples) for im in images]
        ss = [d["total"] for d in details]
        cs = semantic_scores(images, text)  # Match subject, not the appended style template.
        combined = fuse(ss, cs)
        rank_time = time.perf_counter() - t
    return save_run(root, paper, images, seeds, ss, cs, combined, {
        "text": text, "style": style, "generation_prompt": prompt, "gamma": float(gamma),
        "device": torch.cuda.get_device_name(), "model": "pix2pix-Turbo/sketch_to_image_stochastic",
        "scorer": "wkcn/TinyCLIP-ViT-8M-16-Text-3M-YFCC15M",
        "scorer_revision": "a2a8c6eaa2549ad66eb7c31b85022bf58273a26c",
        "structure_method": "spatial-multiscale-v1",
        "structure_components": details,
        "baseline_structure_method": "two-canny-v1",
        "baseline_structure_scores": legacy,
        "baseline_joint_choice": best(fuse(legacy,cs))+1,
        "timing_s": {"generator_init_or_cache_lookup": round(load, 4),
                     "each_generation": [round(x, 4) for x in gen_times],
                     "four_generations": round(sum(gen_times), 4),
                     "rank_including_scorer_init_if_cold": round(rank_time, 4)}
    })


def save_run(root, paper, images, seeds, ss, cs, combined, meta):
    out = Path(root) / (datetime.now().strftime("%Y%m%d-%H%M%S") + "-" + uuid4().hex[:8])
    out.mkdir(parents=True, exist_ok=False)
    top = best(combined) + 1
    records, labels = [], []
    paper.save(out / "sketch.png")
    for i, (im, seed, s, c, j) in enumerate(zip(images, seeds, ss, cs, combined), start=1):
        filename = f"candidate-{i}-seed-{seed}.png"
        im.save(out / filename)
        records.append({"slot": i, "seed": seed, "file": filename, "structure": float(s),
                        "semantic_cosine": float(c), "joint": float(j)})
        labels.append(f"#{i}   seed {seed}   score {j:.3f}" + ("   PICK" if i == top else ""))
    sheet(images, labels).save(out / "candidates.jpg", quality=92)
    meta = dict(meta, candidates=records, recommended=top,
                policies={"fixed_first": 1, "semantic_only": best(cs)+1, "joint": top},
                fusion={"structure_weight": WEIGHT, "structure_band": STRUCTURE_BAND,
                        "cosine_band": TEXT_BAND, "scope": "relative within this sketch only"})
    _json(out / "scores.json", meta)
    return out


def select_raw(run, slot):
    if not run:
        raise ValueError("请先生成四张候选。")
    report = read_report(run)
    index = int(slot)
    if not 1 <= index <= len(report["candidates"]):
        raise ValueError("候选编号无效。")
    with Image.open(Path(run) / report["candidates"][index-1]["file"]) as im:
        return im.convert("RGB")


def grade(run, slot, reference, strength, brightness=0.0):
    if reference is None:
        raise ValueError("请上传参考图或色卡，然后点应用配色。")
    raw = select_raw(run, slot)
    colored = recolor(raw, reference, strength, brightness)
    out = Path(run) / "palettes" / f"slot-{int(slot)}-{uuid4().hex[:8]}"
    out.mkdir(parents=True, exist_ok=False)
    reference.convert("RGB").save(out / "reference.png")
    colored.save(out / "colored.png")
    sheet([raw, reference, colored], ["Selected original", "Palette reference", "Color transferred"],
          columns=3, size=224).save(out / "comparison.jpg", quality=92)
    _json(out / "palette.json", {"source_slot": int(slot), "strength": float(strength), "brightness": float(brightness),
                                 "method": "luma-conditioned YCbCr chroma transfer v1"})
    return colored, out
