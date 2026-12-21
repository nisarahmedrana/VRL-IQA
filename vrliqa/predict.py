"""Blind quality prediction for a single image or a directory."""
import argparse
from pathlib import Path
from .images import list_images
from .evaluate import score_image
from .manifest import write_csv

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint",required=True); p.add_argument("--input",required=True)
    p.add_argument("--out",required=True); p.add_argument("--crops",type=int,default=10)
    p.add_argument("--seed",type=int,default=42); a=p.parse_args()
    from tensorflow import keras
    from . import model as _registered_model
    model=keras.models.load_model(a.checkpoint,compile=False)
    path=Path(a.input); paths=list_images(path) if path.is_dir() else [path]
    if not paths: raise ValueError("No input images")
    write_csv(a.out,["image","prediction"],
              (dict(image=str(p),prediction=score_image(model,p,a.crops,a.seed)) for p in paths))

if __name__=="__main__": main()
