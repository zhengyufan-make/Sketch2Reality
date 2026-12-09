import sys,unittest
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from s2r.ranking import prepare,sample_strokes,structure_details
from s2r.orientation_experimental import orientation_diagnostic
from experiments.stress_geometry import translate,erase_dense_ink,grid_texture
from experiments.preprocess_controls import metrics

class StressTests(unittest.TestCase):
    def setUp(self):
        self.im=Image.new("RGB",(512,512),"white")
        ImageDraw.Draw(self.im).line((110,256,400,256),fill="black",width=3)
        _,ink=prepare(self.im);self.samples=sample_strokes(ink)

    def test_translation_does_not_wrap(self):
        a=np.asarray(self.im)
        shifted=translate(a,24,16)
        self.assertTrue(np.all(shifted[:16]==255))
        self.assertTrue(np.all(shifted[:,:24]==255))

    def test_controlled_erasure_and_texture(self):
        a=np.asarray(self.im);stroke=self.samples[0]
        removed,box,frac=erase_dense_ink(a,stroke)
        self.assertGreater(frac,0)
        self.assertTrue(np.count_nonzero(removed<128)<np.count_nonzero(a<128))
        clutter=grid_texture(a,stroke)
        self.assertTrue(np.array_equal(clutter[stroke],a[stroke]))
        self.assertTrue(np.count_nonzero(clutter<128)>np.count_nonzero(a<128))

    def test_orientation_failure_and_diagnostic(self):
        wrong=Image.new("RGB",(512,512),"white");d=ImageDraw.Draw(wrong)
        for x in range(110,401,6):d.line((x,240,x,272),fill="black",width=2)
        aligned=structure_details(self.im,self.samples)
        crossed=structure_details(wrong,self.samples)
        self.assertGreater(crossed["fine"],aligned["fine"]) # observed false high fine score
        a=orientation_diagnostic(self.im,self.im,self.samples)
        b=orientation_diagnostic(self.im,wrong,self.samples)
        self.assertGreater(a["score"],.9);self.assertLess(b["score"],.1)
        self.assertIsNone(orientation_diagnostic(self.im,Image.new("RGB",(512,512),"white"),self.samples)["score"])

    def test_metrics(self):
        truth=np.array([[True,False],[False,True]])
        self.assertAlmostEqual(metrics(truth,truth)["f1"],1.)
        self.assertEqual(metrics(np.zeros((2,2),bool),truth)["recall"],0.)

if __name__=="__main__":unittest.main()
