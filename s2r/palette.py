"""Brightness-conditioned chroma transfer. Always start from the chosen raw RGB."""
import numpy as np
from PIL import Image, ImageOps


def recolor(image, reference, strength=0.65, brightness=0.0):
    alpha = float(np.clip(strength, 0, 1))
    brightness = float(brightness)
    if not np.isfinite(brightness) or not -1 <= brightness <= 1:
        raise ValueError("亮度调整需在 -1 到 1 之间。")
    if (reference is None or alpha == 0) and brightness == 0:
        return image.copy()
    if reference is None:
        alpha = 0.
        reference = image
    # Floating-point YCbCr avoids two 8-bit color-space round trips.
    def split(im):
        x = np.asarray(im.convert("RGB"), dtype=np.float32)
        y = x @ np.array([.299, .587, .114], np.float32)
        return y, np.stack(((x[..., 2] - y) / 1.772, (x[..., 0] - y) / 1.402), axis=-1)

    def moments(c, mask=None):
        vals = c.reshape(-1, 2) if mask is None else c[mask]
        return vals.mean(0), vals.std(0)

    sy, sc = split(image)
    ref = ImageOps.exif_transpose(reference).convert("RGB")
    ref.thumbnail((512, 512), Image.Resampling.LANCZOS)
    ry, rc = split(ref)
    src_all, ref_all = moments(sc), moments(rc)
    target = np.zeros_like(sc)
    weights = np.zeros_like(sy)
    for center in (0., 127.5, 255.):
        # Dark/mid/light zones overlap. Rare zones fall back to global statistics.
        sm, rm = abs(sy - center) < 76, abs(ry - center) < 76
        ms, ss = moments(sc, sm) if sm.sum() >= max(16, sy.size * .01) else src_all
        mr, sr = moments(rc, rm) if rm.sum() >= max(16, ry.size * .01) else ref_all
        local = (sc - ms) * np.clip(sr / np.maximum(ss, 3.), .5, 2.) + mr
        w = np.maximum(0., 1 - abs(sy - center) / 127.5)
        target += w[..., None] * local
        weights += w
    cb, cr = np.moveaxis((1-alpha)*sc + alpha*target/np.maximum(weights[..., None], 1.e-6), -1, 0)
    # Contract chroma toward gray if needed, so gamut clipping doesn't flatten highlights.
    dr, db = 1.402*cr, 1.772*cb
    dg = -(.299*dr + .114*db)/.587
    delta = np.stack((dr, dg, db), axis=-1)
    # Positive brightness lifts midtones without shifting absolute black/white.
    # This is an explicit second control; zero preserves the previous behavior.
    output_y = 255. * np.power(np.clip(sy / 255., 0., 1.), 2. ** (-brightness))
    y3 = output_y[..., None]
    bound = np.where(delta > 0, (255-y3)/np.maximum(delta, 1.e-6), y3/np.maximum(-delta, 1.e-6))
    gain = np.minimum(1., bound.min(axis=-1))[..., None]
    return Image.fromarray(np.uint8(np.clip(np.rint(y3 + gain*delta), 0, 255)))
