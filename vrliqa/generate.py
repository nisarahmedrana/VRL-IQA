"""Generate deterministic synthetic distortion pairs, with bounded memory."""
import argparse
import hashlib
from pathlib import Path
import numpy as np
from PIL import Image
from .images import list_images, load_rgb
from .distortions import NAMES, distort
from .manifest import write_csv, PAIR_FIELDS

def generate(pristine, out, ids=range(1,34), levels=range(1,6), seed=42,
             start=0, limit=None, manifest=None, denoiser=None, include_pristine=False):
    root=Path(pristine).resolve(); out=Path(out).resolve()
    if root==out or root in out.parents:
        raise ValueError("Output must be outside the pristine directory")
    ids,levels=list(ids),list(levels)
    if not ids or not levels or any(i not in range(1,34) for i in ids) or any(l not in range(1,6) for l in levels):
        raise ValueError("IDs 1..33, levels 1..5")
    if set(ids)&set(range(8,13)) and denoiser is None:
        raise ValueError("A trained DnCNN is required for IDs 8..12; pass --denoiser or omit those IDs")
    if start<0 or (limit is not None and limit<=0): raise ValueError("Invalid shard range")
    paths=list_images(root)[start:None if limit is None else start+limit]
    if not paths: raise ValueError("No pristine images in shard")
    def rows():
        for path in paths:
            group=path.relative_to(root).as_posix()
            tag=hashlib.sha256(group.encode()).hexdigest()[:24]
            im=load_rgb(path)
            dest=out/"images"/tag[:2]/tag; dest.mkdir(parents=True,exist_ok=True)
            if include_pristine:
                yield dict(image=str(path),reference=str(path),group=group,distortion=0,level=0)
            for i in ids:
                for l in levels:
                    rng=np.random.default_rng(int.from_bytes(hashlib.sha256(f"{seed}:{group}:{i}:{l}".encode()).digest()[:8],"big"))
                    name=dest/f"{i:02d}_{l}.png"
                    Image.fromarray(distort(im,i,l,rng,denoiser)).save(name)
                    yield dict(image=str(name),reference=str(path),group=group,distortion=i,level=l)
    write_csv(manifest or out/"pairs.csv",PAIR_FIELDS,rows())

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pristine",required=True); p.add_argument("--out",required=True)
    p.add_argument("--ids",nargs="+",type=int,default=list(range(1,34)))
    p.add_argument("--levels",nargs="+",type=int,default=list(range(1,6)))
    p.add_argument("--seed",type=int,default=42); p.add_argument("--start",type=int,default=0)
    p.add_argument("--limit",type=int); p.add_argument("--manifest")
    p.add_argument("--denoiser",help="Trained DnCNN .keras file")
    p.add_argument("--include-pristine",action="store_true"); a=p.parse_args()
    denoiser=None
    if a.denoiser:
        from .denoiser import load_denoiser
        denoiser=load_denoiser(a.denoiser)
    generate(a.pristine,a.out,a.ids,a.levels,a.seed,a.start,a.limit,a.manifest,denoiser,a.include_pristine)
if __name__=="__main__": main()
