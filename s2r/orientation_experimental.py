"""Experimental orientation diagnostic. Does NOT affect production ranking."""
import cv2
import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt


def _tensor(gray):
    f=gray.astype(np.float32)/255.
    f=cv2.GaussianBlur(f,(0,0),1.)
    gx=cv2.Sobel(f,cv2.CV_32F,1,0,ksize=3)
    gy=cv2.Sobel(f,cv2.CV_32F,0,1,ksize=3)
    xx=cv2.GaussianBlur(gx*gx,(0,0),2.)
    yy=cv2.GaussianBlur(gy*gy,(0,0),2.)
    xy=cv2.GaussianBlur(gx*gy,(0,0),2.)
    energy=xx+yy
    mag=np.sqrt((xx-yy)**2+4*xy*xy)
    coherence=mag/(energy+1e-8)
    return (xx-yy)/(mag+1e-8), 2*xy/(mag+1e-8), coherence


def orientation_diagnostic(sketch,candidate,samples):
    stroke,_=samples;h,w=stroke.shape
    s=np.asarray(sketch.convert("L").resize((w,h),Image.Resampling.LANCZOS))
    g=np.asarray(candidate.convert("L").resize((w,h),Image.Resampling.LANCZOS))
    se=cv2.Canny(cv2.GaussianBlur(g,(0,0),1.),45,110)
    if not se.any() or not stroke.any():
        return {"score":None,"coverage":0.0,"points":0}
    distances,indices=distance_transform_edt(se==0,return_indices=True)
    sx,sy,sc=_tensor(s); cx,cy,cc=_tensor(g)
    iy,ix=indices
    coherence_ok=(sc>=.3)&(cc[iy,ix]>=.3)
    eligible=stroke & (distances<=6.) & coherence_ok
    if not eligible.any():
        return {"score":None,"coverage":0.0,"points":0}
    alignment=np.clip((1+(sx*cx[iy,ix]+sy*cy[iy,ix]))/2,0,1)
    return {"score":float(alignment[eligible].mean()),
            "coverage":float(eligible.sum()/stroke.sum()),
            "points":int(eligible.sum())}
