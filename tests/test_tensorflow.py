import importlib.util
import tempfile
from pathlib import Path
import os
import unittest
import numpy as np

HAS_TF=importlib.util.find_spec("tensorflow") is not None

@unittest.skipUnless(HAS_TF,"TensorFlow training dependency not installed")
class TensorFlowTests(unittest.TestCase):
    def test_rank_loss_gradients(self):
        import tensorflow as tf
        from vrliqa.model import QualityLoss,soft_spearman
        target=tf.constant([0.,.3,.7,1.]); pred=tf.Variable([.1,.4,.5,.9])
        with tf.GradientTape() as tape: loss=QualityLoss()(target,pred)
        grad=tape.gradient(loss,pred)
        self.assertTrue(np.all(np.isfinite(grad.numpy())))
        self.assertGreater(float(soft_spearman(target,pred)),.9)
        for a,b in [([1.],[.2]),([.5,.5],[.4,.4])]:
            self.assertTrue(np.isfinite(float(QualityLoss()(tf.constant(a),tf.constant(b)))))

    def test_drop_path_evaluation_and_serialization(self):
        import tensorflow as tf
        from vrliqa.model import ScheduledPathAdd,build_model,QualityLoss
        layer=ScheduledPathAdd()
        x=tf.ones((16,4,4,2))
        np.testing.assert_allclose(layer([x,x],training=False),2)
        layer.drop_rate.assign(.5)
        np.testing.assert_allclose(layer([x,x],training=False),2)
        self.assertTrue(np.all(np.isfinite(layer([x,x],training=True).numpy())))
        model=build_model(size=32,backbone="tiny")
        model.compile(optimizer="adam",loss=QualityLoss())
        inp=np.zeros((4,32,32,3),dtype=np.float32); target=np.array([[0],[.3],[.6],[1]],dtype=np.float32)
        loss=model.train_on_batch(inp,target); self.assertTrue(np.isfinite(loss))
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/"model.keras"; model.save(path)
            reloaded=tf.keras.models.load_model(path)
            np.testing.assert_allclose(model(inp),reloaded(inp),atol=1e-6)

    def test_streaming_dataset(self):
        from PIL import Image
        from vrliqa.training_data import build_dataset
        from vrliqa.manifest import write_csv,FIELDS
        with tempfile.TemporaryDirectory() as d:
            root=Path(d); Image.new("RGB",(20,19),color="white").save(root/"a.png")
            write_csv(root/"data.csv",FIELDS,[dict(image="a.png",score=.8,group="a")])
            ds,n=build_dataset(root/"data.csv",root,32,2,False,42)
            x,y=next(iter(ds)); self.assertEqual(n,1)
            self.assertEqual(tuple(x.shape),(1,32,32,3))
            np.testing.assert_allclose(x,1)
            np.testing.assert_allclose(y,.8)

    @unittest.skipUnless(os.environ.get("RUN_NASNET_TEST")=="1","Opt-in large model test")
    def test_nasnet_forward(self):
        import tensorflow as tf
        from vrliqa.model import build_model,ScheduledPathAdd
        m=build_model()
        self.assertTrue(any(isinstance(l,ScheduledPathAdd) for l in m.layers))
        self.assertEqual(tuple(m(tf.zeros((1,331,331,3)),training=False).shape),(1,1))

if __name__=="__main__": unittest.main()
