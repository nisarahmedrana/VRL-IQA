import csv
from pathlib import Path
import tempfile
import unittest
import numpy as np
from PIL import Image,features
from vrliqa.distortions import distort,NAMES
from vrliqa.images import crop_rgb
from vrliqa.manifest import write_csv,read_manifest,split_manifest,validate_disjoint,FIELDS,read_rows
from vrliqa.scoring import METRICS,WEIGHTS,calibrate,quality,orient
from vrliqa.metrics import evaluate_scores
from vrliqa.generate import generate
from vrliqa.prepare import normalize

class CoreTests(unittest.TestCase):
    def setUp(self):
        self.im=np.random.default_rng(42).integers(0,256,(48,64,3),dtype=np.uint8)

    def test_distortions_all_levels(self):
        self.assertEqual(len(NAMES),33)
        for i in range(1,34):
            if i in (2,33) and not features.check("jpg_2000"): continue
            for level in range(1,6):
                with self.subTest(id=i,level=level):
                    # Identity callback tests integration, not real DnCNN behavior.
                    a=distort(self.im,i,level,np.random.default_rng(1),lambda x:x)
                    b=distort(self.im,i,level,np.random.default_rng(1),lambda x:x)
                    self.assertEqual(a.dtype,np.uint8); self.assertEqual(a.shape,self.im.shape)
                    np.testing.assert_array_equal(a,b)

    def test_denoiser_required(self):
        with self.assertRaises(ValueError): distort(self.im,8,1)

    def test_no_resize_crops(self):
        small=crop_rgb(self.im,70)
        self.assertEqual(small.shape,(70,70,3))
        np.testing.assert_array_equal(small[11:59,3:67],self.im)
        np.testing.assert_array_equal(crop_rgb(self.im,20),self.im[14:34,22:42])

    def test_ensemble(self):
        rows=[{name:float(i) for name in METRICS} for i in [0,1]]
        spec=calibrate(rows)
        np.testing.assert_allclose(spec["weights"],WEIGHTS)
        raw=np.array([0,1,1,1,0,0,1,0,0,0])
        np.testing.assert_array_equal(orient(raw,spec),np.ones(10))
        self.assertAlmostEqual(float(quality(raw,spec)),.9998)
        self.assertAlmostEqual(float(quality(1-raw,spec)),0.)

    def test_refit(self):
        rows=[{**{name:float(i) for name in METRICS},"target":i/4} for i in range(5)]
        spec=calibrate(rows,refit=True)
        for i in range(5): self.assertAlmostEqual(float(quality(np.full(10,i),spec)),i/4)

    def test_metrics_and_normalization(self):
        values=evaluate_scores([0,.5,1],[0,.5,1])
        self.assertAlmostEqual(values["plcc"],1.)
        self.assertAlmostEqual(values["srocc"],1.)
        self.assertEqual(values["rmse"],0)
        self.assertIsNone(evaluate_scores([1,1],[0,1])["srocc"])
        self.assertEqual(normalize(1,1,5),0); self.assertEqual(normalize(5,1,5),1)
        self.assertEqual(normalize(1,1,5,True),1)

    def test_group_disjoint_splits(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d); source=root/"source.csv"
            write_csv(source,FIELDS,[dict(image=f"{g}_{i}.png",score=.5,group=str(g))
                                    for g in range(100) for i in range(4)])
            counts=split_manifest(source,root/"split")
            self.assertEqual(sum(counts.values()),400)
            self.assertTrue(all(x>0 for x in counts.values()))
            paths=[root/"split"/f"{name}.csv" for name in counts]
            validate_disjoint(*paths)
            with self.assertRaises(ValueError): validate_disjoint(paths[0],paths[0])
            self.assertEqual(sum(len(list(read_manifest(p))) for p in paths),400)

    def test_generate_pairs(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d); src=root/"pristine"; src.mkdir()
            Image.fromarray(self.im).save(src/"ref.png")
            generate(src,root/"out",ids=[1,3],levels=[1,2],include_pristine=True)
            rows=list(read_rows(root/"out"/"pairs.csv",["image","reference","group","distortion","level"]))
            self.assertEqual(len(rows),5)
            self.assertEqual(len({r["group"] for r in rows}),1)
            self.assertTrue(all(Path(r["image"]).exists() for r in rows))

if __name__=="__main__": unittest.main()
