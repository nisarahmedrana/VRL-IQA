"""Train a replacement RGB DnCNN for distortion IDs 8-12.

This is not the original denoising checkpoint. The residual CNN is trained
on all five noise categories using random pristine patches.
"""
import argparse
from pathlib import Path
import numpy as np
from .images import list_images, load_rgb, crop_rgb, as_uint8

def build_dncnn(depth=17, channels=64):
    import tensorflow as tf
    k=tf.keras
    inp=k.Input((None,None,3))
    x=k.layers.Conv2D(channels,3,padding="same",activation="relu")(inp)
    for _ in range(depth-2):
        x=k.layers.Conv2D(channels,3,padding="same",use_bias=False)(x)
        x=k.layers.BatchNormalization()(x); x=k.layers.ReLU()(x)
    residual=k.layers.Conv2D(3,3,padding="same")(x)
    return k.Model(inp,k.layers.Subtract()([inp,residual]),name="dncnn_rgb")

def load_denoiser(path):
    import tensorflow as tf
    model=tf.keras.models.load_model(path,compile=False)
    def denoise(im):
        # Tile with overlap to bound memory and reduce boundary artefacts.
        h,w=im.shape[:2]; out=np.empty_like(im)
        for y in range(0,h,256):
            for x in range(0,w,256):
                y0,x0=max(0,y-24),max(0,x-24)
                y1,x1=min(h,y+280),min(w,x+280)
                patch=im[y0:y1,x0:x1].astype(np.float32)/255
                pred=model(patch[None],training=False).numpy()[0]
                out[y:min(y+256,h),x:min(x+256,w)]=as_uint8(pred[y-y0:min(y+256,h)-y0,x-x0:min(x+256,w)-x0])
        return out
    return denoise

def main():
    import tensorflow as tf
    from .distortions import distort
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pristine",required=True); p.add_argument("--out",required=True)
    p.add_argument("--epochs",type=int,default=20); p.add_argument("--steps",type=int,default=1000)
    p.add_argument("--batch",type=int,default=32); p.add_argument("--patch",type=int,default=64)
    p.add_argument("--seed",type=int,default=42); a=p.parse_args()
    tf.keras.utils.set_random_seed(a.seed)
    paths=list_images(a.pristine)
    if not paths: raise ValueError("No pristine images")
    def gen():
        rng=np.random.default_rng(a.seed)
        while True:
            clean=crop_rgb(load_rgb(paths[int(rng.integers(len(paths)))]),a.patch,rng)
            noisy=distort(clean,int(rng.integers(3,8)),int(rng.integers(1,6)),rng)
            yield noisy.astype(np.float32)/255,clean.astype(np.float32)/255
    spec=tf.TensorSpec((a.patch,a.patch,3),tf.float32)
    ds=tf.data.Dataset.from_generator(gen,output_signature=(spec,spec)).batch(a.batch).prefetch(tf.data.AUTOTUNE)
    model=build_dncnn(); model.compile(optimizer="adam",loss="mse")
    model.fit(ds,epochs=a.epochs,steps_per_epoch=a.steps)
    Path(a.out).parent.mkdir(parents=True,exist_ok=True)
    model.save(a.out)

if __name__=="__main__": main()
