import sys
import unittest
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from s2r.sketch_clean import clean_sketch
from s2r.presets import PALETTES, CUSTOM, color_card
from s2r.palette import recolor
from s2r.ranking import prepare


class TestSketchAndPalette(unittest.TestCase):
    def test_blank_and_transparency(self):
        for im in [Image.new("RGB",(200,300),"white"),Image.new("RGBA",(200,300),(0,0,0,0))]:
            output=clean_sketch(im)
            self.assertTrue((np.asarray(output)==255).all())
        with self.assertRaises(ValueError):
            clean_sketch(None)

    def test_sensitivity_monotonic_and_keeps_original(self):
        a=np.tile(np.linspace(150,240,400,dtype=np.uint8),(300,1))
        a[50:250,180:183]=a[50:250,180:183]//2
        im=Image.fromarray(a)
        old=im.tobytes()
        low=np.asarray(clean_sketch(im,.2))[:,:,0]
        high=np.asarray(clean_sketch(im,.8))[:,:,0]
        self.assertTrue(np.all((high==0) | (low==255)))
        self.assertGreater(np.count_nonzero(low==0),0)
        self.assertEqual(im.tobytes(),old)
        self.assertEqual(clean_sketch(im).size, im.size)

    def test_cards_unique_custom_and_palette(self):
        self.assertGreaterEqual(len(PALETTES),6)
        cards=[color_card(n) for n in PALETTES]
        self.assertEqual(len({c.tobytes() for c in cards}),len(cards))
        with self.assertRaises(ValueError): color_card(CUSTOM)
        source=Image.new("RGB",(60,60),(120,80,50))
        self.assertEqual(source.tobytes(),recolor(source,cards[0],0).tobytes())
        self.assertNotEqual(recolor(source,cards[0],.7).tobytes(),recolor(source,cards[1],.7).tobytes())

    def test_deer_preprocessing(self):
        path=ROOT/"outputs/deer-auto-rectified.png"
        if not path.exists(): self.skipTest("deer fixture unavailable")
        with Image.open(path) as image:
            clean=clean_sketch(image,.55)
            _,ink=prepare(clean)
            self.assertGreater(ink.mean(),.005)
            self.assertLess(ink.mean(),.15)
            self.assertEqual(clean.size,image.size)


if __name__ == "__main__":
    unittest.main()
