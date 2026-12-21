"""NASNet-Large regression and scheduled path dropping (TensorFlow/Keras)."""
import tensorflow as tf
from tensorflow import keras

@keras.utils.register_keras_serializable(package="vrliqa")
class ScheduledPathAdd(keras.layers.Add):
    """Drop each incoming NASNet additive branch independently per example.

    This implements a reconstructed branch-drop policy. It is not the original
    MATLAB path-dropping implementation; evaluation always sums all branches.
    """
    def build(self,input_shape):
        super().build(input_shape)
        self.drop_rate=self.add_weight(name="drop_rate",shape=(),dtype="float32",
                                       initializer="zeros",trainable=False)

    def call(self,inputs,training=None):
        def dropped():
            def drop(x):
                keep=1-tf.cast(self.drop_rate,tf.float32)
                shape=tf.concat([tf.shape(x)[:1],tf.ones([tf.rank(x)-1],dtype=tf.int32)],axis=0)
                mask=tf.cast(tf.random.uniform(shape)<keep,x.dtype)
                return x*mask/tf.cast(keep,x.dtype)
            return super(ScheduledPathAdd,self).call([drop(x) for x in inputs])
        if training is None or training is False:
            return super().call(inputs)
        if training is True:
            return dropped()
        return tf.cond(tf.cast(training,tf.bool),dropped,lambda:super(ScheduledPathAdd,self).call(inputs))

@keras.utils.register_keras_serializable(package="vrliqa")
def quality_loss(y_true,y_pred):
    """MSE + MAE + (1 - smooth Spearman correlation), Eq. 11 surrogate."""
    return combined_loss(y_true,y_pred)

def soft_spearman(y_true,y_pred,temperature=.05):
    # Average exact target ranks (ties allowed) and differentiable predicted ranks.
    a=tf.reshape(tf.cast(y_true,tf.float32),[-1])
    b=tf.reshape(tf.cast(y_pred,tf.float32),[-1])
    da=a[:,None]-a[None,:]
    db=b[:,None]-b[None,:]
    r=tf.reduce_sum(tf.cast(da>0,tf.float32)+.5*tf.cast(da==0,tf.float32),axis=1)
    s=tf.reduce_sum(tf.sigmoid(db/temperature),axis=1)
    r-=tf.reduce_mean(r); s-=tf.reduce_mean(s)
    denom=tf.sqrt(tf.maximum(tf.reduce_sum(r*r)*tf.reduce_sum(s*s),1e-12))
    return tf.clip_by_value(tf.reduce_sum(r*s)/denom,-1.,1.)

def combined_loss(y_true,y_pred,temperature=.05):
    y_true=tf.reshape(tf.cast(y_true,tf.float32),[-1]); y_pred=tf.reshape(tf.cast(y_pred,tf.float32),[-1])
    error=y_true-y_pred
    return tf.reduce_mean(tf.square(error))+tf.reduce_mean(tf.abs(error))+1-soft_spearman(y_true,y_pred,temperature)

@keras.utils.register_keras_serializable(package="vrliqa")
class QualityLoss(keras.losses.Loss):
    def __init__(self,temperature=.05,**kwargs):
        super().__init__(**kwargs)
        if temperature<=0: raise ValueError("temperature must be positive")
        self.temperature=float(temperature)
    def call(self,y_true,y_pred):
        return combined_loss(y_true,y_pred,self.temperature)
    def get_config(self):
        return {**super().get_config(),"temperature":self.temperature}

def build_model(size=331,weights=None,scheduled_drop=True,backbone="nasnetlarge"):
    if backbone=="tiny":
        # Fast smoke-test model, not the paper architecture.
        inp=keras.Input((size,size,3))
        x=keras.layers.Conv2D(8,3,activation="relu",padding="same")(inp)
        x=keras.layers.GlobalAveragePooling2D()(x)
        return keras.Model(inp,keras.layers.Dense(1,dtype="float32")(x),name="tiny_iqa")
    if backbone!="nasnetlarge" or size!=331: raise ValueError("NASNet-Large uses 331 x 331 inputs")
    base=keras.applications.NASNetLarge(include_top=False,weights=weights,
                                      input_shape=(size,size,3),pooling="avg")
    if scheduled_drop:
        def clone(layer):
            if isinstance(layer,keras.layers.Add):
                return ScheduledPathAdd.from_config(layer.get_config())
            return layer.__class__.from_config(layer.get_config())
        new=keras.models.clone_model(base,clone_function=clone)
        for layer in base.layers:
            if layer.weights: new.get_layer(layer.name).set_weights(layer.get_weights())
        base=new
    # NASNet expects pixel values in [-1,1]; input pipeline supplies that range.
    output=keras.layers.Dense(1,activation="linear",dtype="float32",name="quality")(base.output)
    return keras.Model(base.input,output,name="vrl_iqa")

class ScheduledDrop(keras.callbacks.Callback):
    def __init__(self,total_steps,max_rate=.2):
        super().__init__()
        if not 0<=max_rate<1: raise ValueError("Path-drop maximum must be in [0,1)")
        self.total_steps=max(1,total_steps); self.max_rate=max_rate; self.step=0
    def on_train_begin(self,logs=None):
        self.layers=[l for l in self.model.layers if isinstance(l,ScheduledPathAdd)]
        self.step=0
    def on_train_batch_begin(self,batch,logs=None):
        rate=self.max_rate*min(1,self.step/max(1,self.total_steps-1))
        for layer in self.layers: layer.drop_rate.assign(rate)
    def on_train_batch_end(self,batch,logs=None): self.step+=1
