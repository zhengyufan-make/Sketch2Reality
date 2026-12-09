import importlib.util
import sys
import unittest
from pathlib import Path
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from s2r.rectify import detect, detect_details, warp, valid


class Rectification(unittest.TestCase):
    def test_experiment5_sample_and_warp(self):
        im = Image.open(ROOT.parent/"实验5"/"合成测试图.png").convert("RGB")
        points = detect(im)
        self.assertIsNotNone(points)
        self.assertTrue(valid(points, im.size))
        output = warp(im, points)
        self.assertGreater(output.width, 100)
        self.assertGreater(output.height, 100)

    def test_original_algorithm_same_corners(self):
        path = ROOT.parent/"实验5"/"scan.py"
        spec = importlib.util.spec_from_file_location("exp5", path)
        source = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(source)
        # Force identical scaling across monitors.
        source.MAX_DISPLAY = 1000
        im = Image.open(ROOT.parent/"实验5"/"合成测试图.png").convert("RGB")
        rgb = np.array(im)
        bgr = rgb[:,:,::-1].copy()
        e, s = source.edge_map(bgr)
        np.testing.assert_allclose(detect(im), source.detect_document(bgr, e, s), atol=1)

    def test_blank_is_not_silently_rectified(self):
        self.assertIsNone(detect(Image.new("RGB",(400,600),"white")))

    def test_incomplete_page_fixture(self):
        path = Path(r"C:\Users\yk-zh\Documents\WeChat Files\wxid_ysus33rqafxh22\FileStorage\Temp\63eb4eb463a4bb558388bdd8b45890f.jpg")
        if not path.exists():
            self.skipTest("user's original photo unavailable")
        from PIL import ImageOps
        im = ImageOps.exif_transpose(Image.open(path))
        points, method = detect_details(im)
        self.assertEqual(method, "lines")
        self.assertTrue(valid(points, im.size))
        x = points[:, 0] / im.width
        y = points[:, 1] / im.height
        # Broad, manually inspected bands; not an exact pixel-accuracy claim.
        self.assertTrue(.06 < x[0] < .13 and .03 < y[0] < .06)
        self.assertTrue(.92 < x[1] < .99 and .03 < y[1] < .07)
        self.assertTrue(.90 < x[2] <= 1 and .93 < y[2] <= 1)
        self.assertTrue(0 <= x[3] < .12 and .94 < y[3] <= 1)

    def test_manual_four_and_invalid(self):
        im = Image.new("RGB",(400,600),"white")
        out = warp(im,[(30,40),(370,55),(360,550),(20,530)])
        self.assertGreater(out.width, 300)
        self.assertGreater(out.height, 400)
        with self.assertRaises(ValueError):
            warp(im,[(30,40),(360,550),(370,55),(20,530)])


if __name__ == "__main__":
    unittest.main()
