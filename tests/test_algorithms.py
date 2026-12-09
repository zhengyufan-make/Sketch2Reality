import hashlib
import sys
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from s2r.ranking import best, fuse, prepare, sample_strokes, structure_score
from s2r.palette import recolor
from s2r.workflow import grade, read_report, save_run, select_raw


class Algorithms(unittest.TestCase):
    def test_sketch_alpha_padding_polarity_and_empty(self):
        im = Image.new("RGBA",(128,64),(0,0,0,0))
        ImageDraw.Draw(im).line((14,32,114,32),fill="black",width=3)
        paper, ink = prepare(im,128)
        self.assertEqual(paper.size, (128,128))
        self.assertTrue(ink[64,64] and not ink[1,1] and not ink[32,64])
        for color in ["white","black"]:
            with self.assertRaises(ValueError): prepare(Image.new("L",(64,64), color))

    def test_structural_alignment_beats_shift_and_dense_texture(self):
        im = Image.new("L",(128,128),"white")
        ImageDraw.Draw(im).rectangle((30,30,95,95),outline=0,width=3)
        paper, ink = prepare(im,128)
        samples = sample_strokes(ink)
        score = structure_score(paper, samples)
        translated = Image.fromarray(np.roll(np.asarray(paper), 25, axis=1))
        self.assertGreater(score, structure_score(translated,samples)+.15)
        self.assertGreater(score, structure_score(Image.new("L", paper.size,128),samples))
        clutter = Image.new("L",(128,128),"white")
        for i in range(0,128,7): ImageDraw.Draw(clutter).line((0,i,127,i),0,width=3)
        self.assertGreater(score, structure_score(clutter,samples))

    def test_fusion_tie_and_terms(self):
        np.testing.assert_allclose(fuse([.2]*4,[.25]*4), .5)
        self.assertEqual(best([1.,1.]),0)
        self.assertEqual(best(fuse([.5]*4,[.2,.22,.26,.24])),2)
        self.assertEqual(best(fuse([.4,.6,.5,.3],[.24]*4)),1)
        with self.assertRaises(ValueError): fuse([.2],[.2,.3])

    def test_color_luminance_gamut_strength(self):
        rand = np.random.default_rng(0)
        im = Image.fromarray(rand.integers(0,256,(64,96,3),dtype="uint8"))
        ref = Image.new("RGB",(20,20),"#1c4480")
        self.assertEqual(im.tobytes(), recolor(im, ref, 0).tobytes())
        self.assertEqual(im.tobytes(), recolor(im, None, 1).tobytes())
        col = recolor(im,ref,.70)
        self.assertNotEqual(im.tobytes(), col.tobytes())
        luma = np.array([.299,.587,.114])
        self.assertLessEqual(np.abs(np.asarray(im)@luma - np.asarray(col)@luma).max(), .51)
        self.assertEqual(col.size, im.size)

    def test_files_and_manual_selection(self):
        images = [Image.new("RGB",(40,40),c) for c in ["red","green","blue","orange"]]
        with tempfile.TemporaryDirectory() as tmp:
            root = save_run(tmp,images[0],images,[42,43,44,45],[.2]*4,[.2,.3,.4,.5],[.1,.2,.3,.4],{})
            report = read_report(root)
            self.assertEqual(report["policies"], {"fixed_first":1,"semantic_only":4,"joint":4})
            self.assertEqual(select_raw(root,2).tobytes(),images[1].tobytes())
            raw_files = sorted(root.glob("candidate*png")) + [root/"scores.json"]
            digest = lambda: [hashlib.sha256(p.read_bytes()).hexdigest() for p in raw_files]
            before = digest()
            one, a = grade(root,2,images[0],.4)
            two, b = grade(root,2,images[0],.4)
            self.assertEqual(one.tobytes(),two.tobytes())
            self.assertNotEqual(a,b)
            self.assertTrue((a/"colored.png").is_file())
            self.assertEqual(digest(),before)


if __name__ == "__main__":
    unittest.main()
