"""Classical photo-to-ink preview, without modifying the input file."""
import cv2
import numpy as np
from PIL import Image, ImageOps


def sketch_steps(image, sensitivity=.55):
    if image is None:
        raise ValueError("请先上传照片，或先应用摆正结果。")
    sensitivity = float(sensitivity)
    if not 0 <= sensitivity <= 1:
        raise ValueError("线稿灵敏度应在 0 到 1 之间。")
    im = ImageOps.exif_transpose(image).convert("RGBA")
    bg = Image.new("RGBA", im.size, "white")
    bg.alpha_composite(im)
    gray = cv2.cvtColor(np.asarray(bg.convert("RGB")), cv2.COLOR_RGB2GRAY)
    h, w = gray.shape
    if min(h, w) < 16:
        raise ValueError("图片过小，请使用更清晰的照片。")
    # Cap computation on huge phone images, keep exact input pixel dimensions.
    scale = min(1., 1600./max(h,w))
    small = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1 else gray
    k = max(15, round(min(small.shape)*.035) | 1)
    local_white = cv2.morphologyEx(small, cv2.MORPH_CLOSE,
                                   cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(k,k)))
    local_white = cv2.GaussianBlur(local_white,(0,0), max(2., k/6))
    normalized = cv2.divide(small, np.maximum(local_white, 25), scale=255)
    # Higher sensitivity admits lighter pencil marks, but may also expose paper texture.
    threshold = round(222 + 25*sensitivity)
    binary = np.where(normalized < threshold, 0, 255).astype(np.uint8)
    if scale < 1:
        binary = cv2.resize(binary, (w,h), interpolation=cv2.INTER_NEAREST)
        local_white = cv2.resize(local_white, (w,h), interpolation=cv2.INTER_LINEAR)
        normalized = cv2.resize(normalized, (w,h), interpolation=cv2.INTER_LINEAR)
    return {"gray":Image.fromarray(gray),
            "background":Image.fromarray(local_white),
            "normalized":Image.fromarray(normalized),
            "ink":Image.fromarray(binary).convert("RGB")}


def clean_sketch(image, sensitivity=.55):
    return sketch_steps(image,sensitivity)["ink"]


def border_ink_fraction(image):
    """A non-destructive warning, not a paper/background classifier."""
    a=np.asarray(image.convert("L")) < 128
    h,w=a.shape
    dy=max(1,round(h*.015))
    dx=max(1,round(w*.015))
    return max(float(a[:dy,:].mean()),float(a[-dy:,:].mean()),
               float(a[:,:dx].mean()),float(a[:,-dx:].mean()))
