"""Evaluate held-out images with ten native-resolution random crops by default."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from .images import load_rgb,crop_rgb
from .manifest import read_manifest,write_csv
from .metrics import evaluate_scores

def score_image(model,path,crops=10,seed=42,identity=None):
    if crops<1: raise ValueError("crops must be positive")
    size=int(model.input_shape[1])
    rng=np.random.default_rng(int.from_bytes(hashlib.sha256(f"{seed}:{identity or path}".encode()).digest()[:8],"big"))
    image=load_rgb(path)
    views=np.stack([crop_rgb(image,size,rng) for _ in range(crops)]).astype(np.float32)/127.5-1
    # Limit inference memory; each crop contributes equally.
    results=[]
    for i in range(0,crops,4):
        results.extend(model(views[i:i+4],training=False).numpy().reshape(-1).tolist())
    return float(np.mean(results))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint",required=True); p.add_argument("--manifest",required=True)
    p.add_argument("--root",default="."); p.add_argument("--out",required=True)
    p.add_argument("--crops",type=int,default=10); p.add_argument("--seed",type=int,default=42)
    a=p.parse_args()
    from tensorflow import keras
    from . import model as _registered_model  # register custom checkpoint classes
    m=keras.models.load_model(a.checkpoint,compile=False)
    results=[]
    for image,target,group in read_manifest(a.manifest):
        pred=score_image(m,Path(a.root)/image,a.crops,a.seed,image)
        results.append(dict(image=image,group=group,score=target,prediction=pred))
    metrics=evaluate_scores([r["score"] for r in results],[r["prediction"] for r in results])
    out=Path(a.out); out.mkdir(parents=True,exist_ok=True)
    write_csv(out/"predictions.csv",["image","group","score","prediction"],results)
    (out/"metrics.json").write_text(json.dumps(metrics,indent=2)+"\n")
    print(json.dumps(metrics,indent=2))

if __name__=="__main__": main()
