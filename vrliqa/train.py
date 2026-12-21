"""Pretrain (synthetic weak labels) or fine-tune (subjective scores)."""
import argparse
import json
import math
from pathlib import Path
from .manifest import validate_disjoint

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config",required=True); p.add_argument("--train",required=True)
    p.add_argument("--val",required=True); p.add_argument("--root",default=".")
    p.add_argument("--run",required=True)
    group=p.add_mutually_exclusive_group()
    group.add_argument("--checkpoint",help="Upstream or other .keras checkpoint")
    group.add_argument("--imagenet",action="store_true",help="ImageNet baseline")
    p.add_argument("--epochs",type=int); p.add_argument("--batch",type=int)
    p.add_argument("--seed",type=int)
    p.add_argument("--mixed-precision",action="store_true")
    args=p.parse_args()
    cfg=json.loads(Path(args.config).read_text())
    for key in ["epochs","batch","seed"]:
        if getattr(args,key) is not None: cfg[key]=getattr(args,key)
    if cfg["epochs"]<=0 or cfg["batch"]<2: raise ValueError("Positive epochs and batch >= 2 required")
    validate_disjoint(args.train,args.val)
    if cfg.get("stage")=="finetune" and not (args.checkpoint or args.imagenet):
        raise ValueError("Fine-tuning needs --checkpoint or --imagenet for baseline")
    import tensorflow as tf
    from .model import build_model, QualityLoss, ScheduledDrop
    from .training_data import build_dataset
    tf.keras.utils.set_random_seed(cfg["seed"])
    if args.mixed_precision:
        tf.keras.mixed_precision.set_global_policy("mixed_float16")
    train,n=build_dataset(args.train,args.root,cfg["image_size"],cfg["batch"],True,cfg["seed"],
                          cfg["shuffle_buffer"],cfg["rotation"],cfg["translation"])
    val,_=build_dataset(args.val,args.root,cfg["image_size"],cfg["batch"],False,cfg["seed"])
    if args.checkpoint:
        model=tf.keras.models.load_model(args.checkpoint,compile=False)
        if tuple(model.input_shape[1:])!=(cfg["image_size"],cfg["image_size"],3):
            raise ValueError("Checkpoint image size differs from config")
    else:
        model=build_model(cfg["image_size"],"imagenet" if args.imagenet else None,
                          cfg["max_drop_path"]>0,cfg.get("backbone","nasnetlarge"))
    model.compile(optimizer=tf.keras.optimizers.Adam(cfg["learning_rate"]),
                  loss=QualityLoss(cfg["rank_temperature"]),
                  metrics=[tf.keras.metrics.MeanAbsoluteError(name="mae"),
                           tf.keras.metrics.RootMeanSquaredError(name="rmse")])
    run=Path(args.run); run.mkdir(parents=True,exist_ok=False)
    (run/"config.json").write_text(json.dumps({**cfg,"arguments":vars(args),"tensorflow":tf.__version__},indent=2)+"\n")
    callbacks=[
        tf.keras.callbacks.LearningRateScheduler(lambda e,lr:cfg["learning_rate"]*cfg["lr_drop_factor"]**(e//cfg["lr_drop_period"])),
        ScheduledDrop(math.ceil(n/cfg["batch"])*cfg["epochs"],cfg["max_drop_path"]),
        tf.keras.callbacks.ModelCheckpoint(str(run/"best.keras"),monitor="val_loss",save_best_only=True),
        tf.keras.callbacks.EarlyStopping(monitor="val_loss",patience=cfg["patience"],restore_best_weights=True),
        tf.keras.callbacks.CSVLogger(str(run/"history.csv")),
        tf.keras.callbacks.TerminateOnNaN(),
    ]
    history=model.fit(train,validation_data=val,epochs=cfg["epochs"],callbacks=callbacks)
    model.save(run/"final.keras")
    (run/"history.json").write_text(json.dumps({k:[float(v) for v in x] for k,x in history.history.items()},indent=2)+"\n")

if __name__=="__main__": main()
