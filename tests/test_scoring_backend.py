"""Opt-in test because PyIQA downloads weights and uses a separate environment."""
import importlib.util
import os
import unittest
import numpy as np

@unittest.skipUnless(os.environ.get("RUN_FR_TEST")=="1" and importlib.util.find_spec("pyiqa") is not None,
                     "Opt-in PyIQA integration test; requires scoring environment and metric weights")
class FullReferenceTests(unittest.TestCase):
    def test_ten_metrics(self):
        from vrliqa.scoring import FullReferenceScorer,METRICS
        rng=np.random.default_rng(42)
        ref=rng.integers(0,256,(384,384,3),dtype=np.uint8)
        im=np.clip(ref.astype(float)+rng.normal(0,12,ref.shape),0,255).astype(np.uint8)
        scorer=FullReferenceScorer()
        scores=scorer(im,ref)
        self.assertEqual(set(scores),set(METRICS))
        self.assertTrue(all(np.isfinite(s) for s in scores.values()))

if __name__=="__main__": unittest.main()
