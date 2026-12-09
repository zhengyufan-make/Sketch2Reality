import unittest,sys
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from s2r.ranking import prepare,sample_strokes,structure_details,structure_visuals,fuse
from s2r.sketch_clean import clean_sketch,sketch_steps,border_ink_fraction
from s2r.diagnostics import luminance_histogram
from s2r.palette import recolor
from s2r.presets import color_card

class CourseTests(unittest.TestCase):
    def setUp(self):
        self.sketch=Image.new("RGB",(256,256),"white")
        d=ImageDraw.Draw(self.sketch)
        d.line([(36,112),(128,39),(220,112)],fill="black",width=3)
        d.rectangle((55,110,201,219),outline="black",width=3)
        d.rectangle((110,157,146,219),outline="black",width=3)
        _,ink=prepare(self.sketch,256)
        self.samples=sample_strokes(ink)

    def test_two_scales_discriminate_geometry(self):
        original=structure_details(self.sketch,self.samples)
        shifted=Image.fromarray(np.roll(np.asarray(self.sketch),30,axis=1))
        moved=structure_details(shifted,self.samples)
        blank=structure_details(Image.new("RGB",(256,256),"white"),self.samples)
        for key in ("coarse","fine","total"):
            self.assertGreater(original[key],moved[key])
            self.assertGreater(original[key],blank[key])
            self.assertTrue(0<=original[key]<=1)
        edge,overlay=structure_visuals(self.sketch,self.samples)
        self.assertEqual(edge.size,self.sketch.size)
        self.assertEqual(overlay.size,self.sketch.size)

    def test_clutter_penalty_and_ties(self):
        rng=np.random.default_rng(7)
        a=np.repeat(np.asarray(self.sketch)[:,:,0:1],3,axis=2).copy()
        # Add clutter away from central silhouette without obscuring original.
        a[0:25,:]=rng.integers(0,256,(25,256,3),dtype=np.uint8)
        d=structure_details(Image.fromarray(a),self.samples)
        self.assertGreaterEqual(d["fine_clutter"],0)
        np.testing.assert_allclose(fuse([.2]*4,[.3]*4),[.5]*4)

    def test_preprocessing_preserves_existing_output(self):
        steps=sketch_steps(self.sketch,.55)
        self.assertEqual(set(steps),{"gray","background","normalized","ink"})
        self.assertEqual(steps["ink"].tobytes(),clean_sketch(self.sketch,.55).tobytes())
        self.assertEqual(steps["gray"].size,self.sketch.size)
        self.assertLess(border_ink_fraction(steps["ink"]),.2)
        border=Image.new("L",(256,256),"white")
        ImageDraw.Draw(border).line((0,0,255,0),fill="black",width=5)
        self.assertGreater(border_ink_fraction(border),.2)

    def test_histogram_is_not_modifying_images(self):
        ref=color_card("月夜冷蓝")
        colored=recolor(self.sketch,ref,.7,.3)
        before=self.sketch.tobytes(); after=colored.tobytes()
        hist=luminance_histogram(self.sketch,colored)
        self.assertEqual(hist.size,(768,360))
        self.assertEqual(before,self.sketch.tobytes())
        self.assertEqual(after,colored.tobytes())

if __name__=="__main__":
    unittest.main()
