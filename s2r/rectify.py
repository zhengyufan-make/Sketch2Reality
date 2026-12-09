"""Perspective correction adapted from ../实验5/scan.py, no GUI or filesystem I/O.

The detector is intentionally conservative: no candidate is applied without
showing it to the user. Incomplete or curved page boundaries may not be found.
"""
import hashlib
import cv2
import numpy as np
from PIL import Image, ImageOps, ImageDraw


def _rgb(image):
    if image is None:
        raise ValueError("请先上传照片。")
    im = ImageOps.exif_transpose(image).convert("RGBA")
    bg = Image.new("RGBA", im.size, "white")
    bg.alpha_composite(im)
    return bg.convert("RGB")


def fingerprint(image):
    im = _rgb(image)
    return hashlib.sha256(str(im.size).encode("ascii") + im.tobytes()).hexdigest()


def edges(image):
    rgb = np.asarray(_rgb(image))
    h, w = rgb.shape[:2]
    scale = min(1., 1000. / max(h, w))
    small = cv2.resize(rgb, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1 else rgb
    gray = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY)
    edges = cv2.Canny(cv2.GaussianBlur(gray, (5, 5), 0), 50, 150)
    return cv2.morphologyEx(edges, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8), iterations=2), scale


def order(points):
    pts = np.asarray(points, np.float32).reshape(4, 2)
    center = pts.mean(axis=0)
    pts = pts[np.argsort(np.arctan2(pts[:, 1] - center[1], pts[:, 0] - center[0]))]
    return np.roll(pts, -int(np.argmin(pts.sum(axis=1))), axis=0)


def valid(points, size):
    p = np.asarray(points, np.float32)
    if p.shape != (4, 2) or not np.isfinite(p).all():
        return False
    w, h = size
    if (p[:, 0] < 0).any() or (p[:, 0] >= w).any() or (p[:, 1] < 0).any() or (p[:, 1] >= h).any():
        return False
    contour = p.reshape(4, 1, 2)
    return bool(cv2.isContourConvex(contour) and
                cv2.contourArea(contour) >= max(100., w*h*.04) and
                np.linalg.norm(p - np.roll(p, -1, axis=0), axis=1).min() >= 10)


def _open_page_lines(image):
    """Estimate missing border intersections from four long peripheral lines.

    Accept only strong, roughly horizontal/vertical sides close to the image
    boundary. Extrapolation outside the photo is capped; return None instead
    of guessing when evidence is insufficient.
    """
    rgb = np.asarray(_rgb(image))
    h0, w0 = rgb.shape[:2]
    scale = min(1., 1000. / max(h0, w0))
    small = cv2.resize(rgb, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1 else rgb
    h, w = small.shape[:2]
    gray = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY)
    edge = cv2.Canny(cv2.GaussianBlur(gray, (5, 5), 0), 35, 100)
    lines = cv2.HoughLinesP(edge, 1, np.pi/180, threshold=max(30, round(min(h,w)*.085)),
                            minLineLength=max(60, round(min(h,w)*.16)),
                            maxLineGap=max(15, round(min(h,w)*.047)))
    if lines is None:
        return None
    sides = {"top": [], "bottom": [], "left": [], "right": []}
    for x1, y1, x2, y2 in lines[:, 0]:
        dx, dy = float(x2-x1), float(y2-y1)
        length = float(np.hypot(dx, dy))
        mx, my = (x1+x2)/2, (y1+y2)/2
        if abs(dx) > 1 and abs(dy) <= .15*abs(dx):
            if my < .15*h and length >= .38*w:
                sides["top"].append((length, (float(y1-dy/dx*x1), dy/dx)))
            if my > .80*h and length >= .25*w:
                sides["bottom"].append((length, (float(y1-dy/dx*x1), dy/dx), my))
        if abs(dy) > 1 and abs(dx) <= .15*abs(dy):
            if mx < .17*w and length >= .28*h:
                sides["left"].append((length, (float(x1-dx/dy*y1), dx/dy)))
            if mx > .80*w and length >= .25*h:
                sides["right"].append((length, (float(x1-dx/dy*y1), dx/dy)))
    if any(not x for x in sides.values()):
        return None
    # A keyboard can contain lines longer than the actual paper edge.
    # Prefer a top line that keeps the paper side brighter across much of
    # the full image, rather than selecting on segment length alone.
    xs = np.arange(round(w*.15), round(w*.9))
    def top_support(item):
        a, b = item[1]
        yy = np.rint(a+b*xs).astype(int)
        valid_samples = (yy >= 8) & (yy < h-8)
        if not valid_samples.any():
            return 0.
        x, y = xs[valid_samples], yy[valid_samples]
        contrast = gray[y+8,x].astype(np.int16)-gray[y-8,x].astype(np.int16)
        return float(np.count_nonzero(contrast > 15)) / len(xs)
    top = max(sides["top"], key=top_support)[1]
    if max(map(top_support, sides["top"])) < .50:
        return None
    # Ignore a synthetic line at the photograph's lower pixel boundary.
    bottom_options = [item for item in sides["bottom"] if item[2] < h*.99]
    if not bottom_options:
        return None
    bottom = max(bottom_options, key=lambda item:item[0])[1]
    left, right = [max(sides[k], key=lambda item:item[0])[1] for k in ("left","right")]
    # Horizontal y=a+b*x and vertical x=c+d*y.
    def intersection(horizontal, vertical):
        a,b = horizontal
        c,d = vertical
        y = (a+b*c)/(1-b*d)
        return [c+d*y, y]
    points = np.array([intersection(top,left), intersection(top,right),
                       intersection(bottom,right), intersection(bottom,left)], np.float32)
    # Incomplete page corners are permitted only slightly beyond the frame.
    if (points[:,0] < -.08*w).any() or (points[:,0] > 1.08*w).any() or (points[:,1] < -.08*h).any() or (points[:,1] > 1.08*h).any():
        return None
    points[:,0] = np.clip(points[:,0], 0, w-1)
    points[:,1] = np.clip(points[:,1], 0, h-1)
    points /= scale
    if not valid(points, (w0,h0)):
        return None
    area = cv2.contourArea(points.reshape(4,1,2)) / (w0*h0)
    if not .35 <= area <= .98:
        return None
    return points


def detect_details(image):
    im = _rgb(image)
    edge, scale = edges(im)
    contours, _ = cv2.findContours(edge, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    low, high = edge.size*.04, edge.size*.98
    for c in sorted(contours, key=cv2.contourArea, reverse=True):
        if not low <= cv2.contourArea(c) <= high:
            continue
        perimeter = cv2.arcLength(c, True)
        for factor in (.015, .02, .03, .04):
            q = cv2.approxPolyDP(c, factor*perimeter, True)
            if len(q) == 4 and cv2.isContourConvex(q):
                p = order(q.reshape(4, 2)/scale)
                p[:, 0] = np.clip(p[:, 0], 0, im.width-1)
                p[:, 1] = np.clip(p[:, 1], 0, im.height-1)
                if valid(p, im.size):
                    return p, "contour"
    points = _open_page_lines(im)
    return (points, "lines") if points is not None else (None, "none")


def detect(image):
    return detect_details(image)[0]


def warp(image, points):
    im = _rgb(image)
    p = np.asarray(points, np.float32)
    if not valid(p, im.size):
        raise ValueError("四个点无效：请按左上、右上、右下、左下依次选纸张四角。")
    tl, tr, br, bl = p
    width = round(max(np.linalg.norm(br-bl), np.linalg.norm(tr-tl)))
    height = round(max(np.linalg.norm(tr-br), np.linalg.norm(tl-bl)))
    if max(width, height) > 6000:
        ratio = 6000 / max(width, height)
        width, height = round(width*ratio), round(height*ratio)
    dst = np.array([[0,0],[width-1,0],[width-1,height-1],[0,height-1]], np.float32)
    matrix = cv2.getPerspectiveTransform(p, dst)
    return Image.fromarray(cv2.warpPerspective(np.asarray(im), matrix, (width,height), flags=cv2.INTER_LINEAR))


def outline(image, points):
    im = _rgb(image).copy()
    if not points:
        return im
    d = ImageDraw.Draw(im)
    points = [(int(round(x)), int(round(y))) for x, y in points]
    w = max(2, min(im.size)//350)
    if len(points) > 1:
        d.line(points + ([points[0]] if len(points) == 4 else []), fill="#00df38", width=w)
    r = max(6, w*3)
    for n, (x,y) in enumerate(points, 1):
        d.ellipse((x-r,y-r,x+r,y+r), fill="#ff3344")
        d.text((x+r,y-r), str(n), fill="#ff3344", stroke_width=1, stroke_fill="white")
    return im
