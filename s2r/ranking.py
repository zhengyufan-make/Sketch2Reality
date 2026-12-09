"""Input geometry, stroke-aware edge matching, and within-sketch score fusion."""
import cv2
import numpy as np
from PIL import Image, ImageOps

WEIGHT = 0.55
STRUCTURE_BAND, TEXT_BAND = 0.08, 0.025


def prepare(image, side=512):
    if image is None:
        raise ValueError("请先画一张草图或上传图片。")
    img = ImageOps.exif_transpose(image).convert("RGBA")
    paper = Image.new("RGBA", img.size, "white")
    paper.alpha_composite(img)
    gray = ImageOps.contain(paper.convert("L"), (side, side), Image.Resampling.LANCZOS)
    frame = Image.new("L", (side, side), 255)
    frame.paste(gray, ((side - gray.width) // 2, (side - gray.height) // 2))
    ink = (np.asarray(frame) < 128).astype(np.uint8)
    if np.count_nonzero(ink) < 16 or ink.mean() > 0.80:
        raise ValueError("需要白底深色线条；请检查是否空白或底色反了。")
    return frame.convert("RGB"), ink


def sample_strokes(ink):
    # Morphological skeleton: don't give a thick brush extra votes.
    cross = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
    remaining = np.pad(ink.astype(np.uint8), 1)
    thin = np.zeros_like(remaining)
    while np.any(remaining):
        eroded = cv2.erode(remaining, cross)
        thin |= remaining & (1 - cv2.dilate(eroded, cross))
        remaining = eroded
    far = cv2.distanceTransform(1 - ink, cv2.DIST_L2, 5) > 12
    return thin[1:-1, 1:-1].astype(bool), far


def structure_score(image, samples):
    """Original fixed two-Canny metric; retained for controlled ablations."""
    stroke, far = samples
    gray = np.asarray(image.convert("L").resize(stroke.shape[::-1], Image.Resampling.LANCZOS))
    parts = []
    for blur, lo, hi, tolerance in [(1.4, 35, 90, 4.), (2.8, 20, 55, 6.)]:
        edges = cv2.Canny(cv2.GaussianBlur(gray, (0, 0), blur), lo, hi)
        if not edges.any():
            parts.append(0.)
            continue
        dist = cv2.distanceTransform((edges == 0).astype(np.uint8), cv2.DIST_L2, 5)
        near = np.exp(-0.5 * (dist / tolerance) ** 2)
        # A busy texture has edges nearly everywhere; discount chance hits gently.
        clutter = max(0., float(near[far].mean()) - 0.25) if far.any() else 0.
        parts.append(np.clip(near[stroke].mean() - 0.25 * clutter, 0., 1.))
    return float(np.mean(parts))


def structure_details(image, samples):
    """Two actual spatial resolutions, with one-sided edge recall and clutter.

    The sketch is sparse: generated details outside it are legal, so this is
    a gentle background penalty rather than a symmetric edge F-score.
    """
    stroke, _ = samples
    h, w = stroke.shape
    gray = np.asarray(image.convert("L").resize((w,h), Image.Resampling.LANCZOS))
    results = []
    for factor, blur, lo, hi, tolerance in [(0.5, 1.4, 25, 65, 4.), (1.0, 1.0, 45, 110, 4.)]:
        sw, sh = max(16,round(w*factor)), max(16,round(h*factor))
        small = cv2.resize(gray,(sw,sh),interpolation=cv2.INTER_AREA) if factor != 1 else gray
        ink = cv2.resize(stroke.astype(np.float32),(sw,sh),interpolation=cv2.INTER_AREA) if factor != 1 else stroke.astype(np.float32)
        ink = ink > 0
        # Include even very thin one-pixel strokes at the coarser resolution.
        if not ink.any():
            ink = cv2.resize(stroke.astype(np.uint8),(sw,sh),interpolation=cv2.INTER_NEAREST).astype(bool)
        edge = cv2.Canny(cv2.GaussianBlur(small,(0,0),blur),lo,hi)
        if not edge.any() or not ink.any():
            results.append((0.,0.,0.,edge,ink,None))
            continue
        dist = cv2.distanceTransform((edge==0).astype(np.uint8),cv2.DIST_L2,5)
        near = np.exp(-.5*(dist/tolerance)**2)
        far = cv2.distanceTransform((~ink).astype(np.uint8),cv2.DIST_L2,5) > max(5,round(12*factor))
        match = float(near[ink].mean())
        clutter = max(0., float(near[far].mean())-.25) if far.any() else 0.
        score = float(np.clip(match-.25*clutter,0,1))
        results.append((score,match,clutter,edge,ink,near))
    coarse,fine = results
    return {"coarse":coarse[0],"fine":fine[0],"coarse_match":coarse[1],"fine_match":fine[1],
            "coarse_clutter":coarse[2],"fine_clutter":fine[2],
            "total":.5*coarse[0]+.5*fine[0]}


def structure_visuals(image, samples):
    """Candidate edges and a sketch-on-image distance visualization (not segmentation)."""
    stroke, _ = samples
    h,w = stroke.shape
    rgb = np.asarray(image.convert("RGB").resize((w,h),Image.Resampling.LANCZOS)).copy()
    gray = cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY)
    edge = cv2.Canny(cv2.GaussianBlur(gray,(0,0),1.0),45,110)
    if edge.any():
        dist = cv2.distanceTransform((edge==0).astype(np.uint8),cv2.DIST_L2,5)
        strength = np.exp(-.5*(dist/4.)**2)
    else:
        strength = np.zeros((h,w),np.float32)
    # Red means low local edge proximity, green means high, blue has no score.
    overlay = (rgb.astype(np.float32)*.5 + 127.5*.5).astype(np.uint8)
    ys,xs = np.where(stroke)
    overlay[ys,xs,0] = np.uint8(255*(1-strength[ys,xs]))
    overlay[ys,xs,1] = np.uint8(220*strength[ys,xs])
    overlay[ys,xs,2] = 20
    return Image.fromarray(edge), Image.fromarray(overlay)


def _relative(values, band):
    x = np.asarray(values, dtype=np.float64)
    if x.ndim != 1 or len(x) < 1 or not np.isfinite(x).all():
        raise ValueError("invalid score vector")
    if len(x) == 1:
        return np.array([0.5])
    votes = 0.5 + 0.5 * np.tanh((x[:, None] - x[None, :]) / band)
    return (votes.sum(axis=1) - 0.5) / (len(x) - 1)


def fuse(structure, cosine):
    if len(structure) != len(cosine):
        raise ValueError("score count mismatch")
    # Points are relative to this set, never a beauty probability.
    return WEIGHT * _relative(structure, STRUCTURE_BAND) + (1 - WEIGHT) * _relative(cosine, TEXT_BAND)


def best(values):
    return int(np.argmax(values))  # Stable: first slot wins an exact tie.
