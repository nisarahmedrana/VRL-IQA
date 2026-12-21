"""Streaming manifest dataset, random native crops, deterministic validation."""
from pathlib import Path
import tensorflow as tf
from .images import load_rgb
from .manifest import read_manifest

def count_records(manifest):
    return sum(1 for _ in read_manifest(manifest))

def build_dataset(manifest, root, size, batch, training, seed, shuffle_buffer=8192,
                  rotation=.02, translation=.03):
    n=count_records(manifest)
    if n==0: raise ValueError(f"Empty manifest: {manifest}")
    def gen():
        for image,score,_ in read_manifest(manifest):
            yield str(Path(root)/image),[score]
    spec=(tf.TensorSpec((),tf.string),tf.TensorSpec((1,),tf.float32))
    ds=tf.data.Dataset.from_generator(gen,output_signature=spec)
    ds=ds.apply(tf.data.experimental.assert_cardinality(n))
    if training: ds=ds.shuffle(min(n,shuffle_buffer),seed=seed,reshuffle_each_iteration=True)
    def decode(path):
        image=tf.numpy_function(lambda p:load_rgb(p.decode("utf-8")), [path], tf.uint8)
        image.set_shape([None,None,3])
        return image
    def transform(path,label):
        image=decode(path)
        # Edge padding, only if needed. No spatial rescaling.
        h,w=tf.shape(image)[0],tf.shape(image)[1]
        ph,pw=tf.maximum(size-h,0),tf.maximum(size-w,0)
        yi=tf.clip_by_value(tf.range(-(ph//2),h+ph-ph//2),0,h-1)
        xi=tf.clip_by_value(tf.range(-(pw//2),w+pw-pw//2),0,w-1)
        image=tf.gather(tf.gather(image,yi,axis=0),xi,axis=1)
        if training:
            image=tf.image.random_crop(image,[size,size,3],seed=seed)
            image=tf.image.random_flip_left_right(image,seed=seed+1)
        else:
            image=tf.image.resize_with_crop_or_pad(image,size,size)
        image=tf.ensure_shape(image,[size,size,3])
        return tf.cast(image,tf.float32)/127.5-1.,label
    ds=ds.map(transform,num_parallel_calls=1,deterministic=True).batch(batch)
    if training and (rotation or translation):
        aug=tf.keras.Sequential([
            tf.keras.layers.RandomTranslation(translation,translation,fill_mode="reflect",seed=seed+2),
            tf.keras.layers.RandomRotation(rotation,fill_mode="reflect",seed=seed+3),
        ])
        ds=ds.map(lambda x,y:(aug(x,training=True),y),num_parallel_calls=1,deterministic=True)
    return ds.prefetch(tf.data.AUTOTUNE),n
