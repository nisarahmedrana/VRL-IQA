"""Full-reference scores and weak labels from Table 2 / Eq. 18.

Uses PyIQA in an optional separate environment. Calibration is explicit:
the paper does not state how metrics of different units/directions were scaled.
"""
import argparse
import json
from pathlib import Path
import numpy as np
from .images import load_rgb
from .manifest import read_rows, write_csv, FIELDS, PAIR_FIELDS, read_manifest

METRICS = ("gmsd","fsim","vif","cw_ssim","nlpd","mae","ms_ssim","mad","dists","lpips")
WEIGHTS = np.array([.0324,.0398,.0549,.0643,.0951,.1878,.1920,.1085,.1097,.1153])
LOWER_BETTER = np.array([True,False,False,False,True,True,False,True,True,True])
RAW_FIELDS = PAIR_FIELDS+["target"]+list(METRICS)

class FullReferenceScorer:
    """Nine PyIQA metrics plus explicit RGB mean absolute error [0,1]."""
    def __init__(self, device="cpu"):
        import torch
        import pyiqa
        self.torch=torch
        self.device=torch.device(device)
        self.models={name:pyiqa.create_metric(name,device=self.device)
                     for name in METRICS if name!="mae"}

    def __call__(self, image, reference):
        if image.shape!=reference.shape:
            raise ValueError("Reference and distortion must be aligned with identical dimensions")
        t=self.torch
        a=t.from_numpy(image.copy()).permute(2,0,1).unsqueeze(0).to(self.device,dtype=t.float32)/255
        b=t.from_numpy(reference.copy()).permute(2,0,1).unsqueeze(0).to(self.device,dtype=t.float32)/255
        with t.inference_mode():
            result={name:float(model(a,b).mean().item()) for name,model in self.models.items()}
            result["mae"]=float((a-b).abs().mean().item())
        if not np.all(np.isfinite(list(result.values()))):
            raise ValueError("Non-finite full-reference scores; check image size or metric implementation")
        return result

def raw_vector(row):
    x=np.array([float(row[n]) for n in METRICS])
    if not np.all(np.isfinite(x)): raise ValueError("Non-finite full-reference metric")
    return x

def calibrate(rows, refit=False):
    """Fit ranges (and optionally an unregularized linear model) on training only."""
    data=[]; targets=[]
    for row in rows:
        data.append(raw_vector(row))
        if refit:
            target=float(row["target"])
            if not 0<=target<=1: raise ValueError("Expected normalized target [0,1]")
            targets.append(target)
    if not data: raise ValueError("No calibration records")
    x=np.stack(data); lo,hi=x.min(0),x.max(0)
    if np.any(hi<=lo): raise ValueError("A metric is constant in calibration data")
    spec=dict(metrics=list(METRICS),min=lo.tolist(),max=hi.tolist(),
              lower_better=LOWER_BETTER.tolist(),weights=WEIGHTS.tolist(),intercept=0.,
              method="published_weights_reconstructed_minmax")
    if refit:
        z=orient(x,spec)
        coeff=np.linalg.lstsq(np.c_[z,np.ones(len(z))],targets,rcond=None)[0]
        spec.update(weights=coeff[:-1].tolist(),intercept=float(coeff[-1]),method="refit_ols")
    return spec

def orient(raw, spec):
    if spec["metrics"]!=list(METRICS):
        raise ValueError("Ensemble metric order mismatch")
    lo,hi=np.asarray(spec["min"]),np.asarray(spec["max"])
    if np.any(hi<=lo): raise ValueError("Invalid calibration ranges")
    z=np.clip((raw-lo)/(hi-lo),0,1)
    return np.where(np.asarray(spec["lower_better"]),1-z,z)

def quality(raw, spec):
    value=orient(raw,spec) @ np.asarray(spec["weights"])+spec["intercept"]
    return np.clip(value,0,1)

def pair_rows_kadid(dataset_csv, image_root):
    for row in read_rows(dataset_csv,["dist_img","ref_img","dmos"]):
        name=row["dist_img"]
        yield dict(image=str(Path(image_root)/name),reference=str(Path(image_root)/row["ref_img"]),
                   group=row["ref_img"],distortion="",level="",target=(float(row["dmos"])-1)/4)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="cmd",required=True)
    k=sub.add_parser("kadid-pairs"); k.add_argument("--csv",required=True)
    k.add_argument("--images",required=True); k.add_argument("--out",required=True)
    group=k.add_mutually_exclusive_group()
    group.add_argument("--groups",help="Optional text file of allowed reference IDs, one per line")
    group.add_argument("--groups-from-manifest",help="Restrict to groups from a downstream training CSV")
    s=sub.add_parser("compute"); s.add_argument("--pairs",required=True)
    s.add_argument("--out",required=True); s.add_argument("--device",default="cpu")
    c=sub.add_parser("calibrate"); c.add_argument("--raw",required=True)
    c.add_argument("--out",required=True); c.add_argument("--refit",action="store_true")
    l=sub.add_parser("label"); l.add_argument("--raw",required=True)
    l.add_argument("--calibration",required=True); l.add_argument("--out",required=True)
    a=p.parse_args()
    if a.cmd=="kadid-pairs":
        groups=set(Path(a.groups).read_text().splitlines()) if a.groups else None
        if a.groups_from_manifest: groups={group for _,_,group in read_manifest(a.groups_from_manifest)}
        rows=(row for row in pair_rows_kadid(a.csv,a.images) if groups is None or row["group"] in groups)
        write_csv(a.out,PAIR_FIELDS+["target"],rows)
    elif a.cmd=="compute":
        scorer=FullReferenceScorer(a.device)
        def rows():
            for row in read_rows(a.pairs,["image","reference","group"]):
                if row.get("distortion")=="0":
                    yield row
                    continue
                im,ref=load_rgb(row["image"]),load_rgb(row["reference"])
                try: row.update(scorer(im,ref))
                except Exception as exc: raise RuntimeError(f"Scoring failed for {row['image']}") from exc
                yield row
        write_csv(a.out,RAW_FIELDS,rows())
    elif a.cmd=="calibrate":
        spec=calibrate(read_rows(a.raw,list(METRICS)+(["target"] if a.refit else [])),a.refit)
        Path(a.out).parent.mkdir(parents=True,exist_ok=True)
        Path(a.out).write_text(json.dumps(spec,indent=2)+"\n")
    else:
        spec=json.loads(Path(a.calibration).read_text())
        def rows():
            for row in read_rows(a.raw,["image","group"]+list(METRICS)):
                score=1.0 if row.get("distortion")=="0" else float(quality(raw_vector(row),spec))
                yield dict(image=row["image"],group=row["group"],score=score)
        write_csv(a.out,FIELDS,rows())

if __name__=="__main__": main()
