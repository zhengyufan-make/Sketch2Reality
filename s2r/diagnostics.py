"""Plain PIL/NumPy luminance histogram, no network or plotting dependency."""
import numpy as np
from PIL import Image, ImageDraw, ImageFont


def luminance_histogram(before, after):
    def hist(im):
        a=np.asarray(im.convert("RGB"), dtype=np.float32)
        y=a@np.array([.299,.587,.114],np.float32)
        counts,_=np.histogram(y,bins=64,range=(0,256))
        return counts/max(1,counts.max()),float(y.mean())
    a,mean_a=hist(before)
    b,mean_b=hist(after)
    im=Image.new("RGB",(768,360),"white")
    d=ImageDraw.Draw(im)
    try: f=ImageFont.truetype("arial.ttf",16)
    except OSError: f=ImageFont.load_default()
    x0,y0,width,height=50,300,660,220
    d.line([(x0,y0),(x0+width,y0)],fill="#555555",width=2)
    d.line([(x0,y0),(x0,y0-height)],fill="#555555",width=2)
    for data,color in [(a,"#2979b7"),(b,"#ec7e38")]:
        points=[(round(x0+(i+.5)*width/64),round(y0-v*height)) for i,v in enumerate(data)]
        d.line(points,fill=color,width=3)
    d.text((50,15),f"Original: blue (mean Y={mean_a:.1f})",fill="#2979b7",font=f)
    d.text((50,38),f"Adjusted: orange (mean Y={mean_b:.1f})",fill="#ec7e38",font=f)
    d.text((x0,327),"0",fill="#333333",font=f)
    d.text((x0+width//2-38,327),"luminance",fill="#333333",font=f)
    d.text((x0+width-25,327),"255",fill="#333333",font=f)
    return im
