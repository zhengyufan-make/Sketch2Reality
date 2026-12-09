import sys
import unittest
from pathlib import Path
import numpy as np
from PIL import Image
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from s2r.palette import recolor
from s2r.presets import PALETTES,color_card
from s2r.workflow import grade

def lum(im):
    return np.asarray(im.convert("RGB"),dtype=np.float32) @ np.array([.299,.587,.114])

class Brightness(unittest.TestCase):
    def test_zero_and_luma(self):
        rng=np.random.default_rng(42)
        src=Image.fromarray(rng.integers(0,256,(96,128,3),dtype=np.uint8))
        ref=color_card("樱花粉白")
        self.assertEqual(src.tobytes(),recolor(src,ref,0,0).tobytes())
        y=lum(src)
        out=recolor(src,ref,.7,0)
        self.assertLessEqual(np.abs(y-lum(out)).max(),.51)
        bright=recolor(src,ref,.7,.5)
        dark=recolor(src,ref,.7,-.5)
        self.assertGreater(lum(bright).mean(),lum(out).mean()+4)
        self.assertLess(lum(dark).mean(),lum(out).mean()-4)
        self.assertEqual(lum(bright).shape,y.shape)

    def test_tone_is_independent_from_light(self):
        im=Image.new("RGB",(20,20),(80,100,120))
        result=recolor(im,color_card("雪境冰晶"),0,.5)
        self.assertGreater(lum(result).mean(),lum(im).mean())
        self.assertEqual(recolor(im,None,0,0).tobytes(),im.tobytes())
        for x in (float("nan"),2,-2):
            with self.assertRaises(ValueError):recolor(im,color_card("雪境冰晶"),.5,x)

    def test_preset_count(self):
        self.assertGreaterEqual(len(PALETTES),18)
        self.assertEqual(len({color_card(n).tobytes() for n in PALETTES}),len(PALETTES))

if __name__=="__main__":
    unittest.main()
