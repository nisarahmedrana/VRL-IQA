"""Create normalized manifests from dataset-native metadata."""
import argparse
from pathlib import Path
from .manifest import write_csv, FIELDS, read_rows, split_manifest, validate_disjoint

def normalize(x, low, high, reverse=False):
    if not low < high or not low <= x <= high:
        raise ValueError(f"Score {x} outside [{low}, {high}]")
    y=(x-low)/(high-low)
    return 1-y if reverse else y

def main():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="cmd",required=True)
    t=sub.add_parser("tid2013")
    t.add_argument("--mos",required=True,help="mos_with_names.txt")
    t.add_argument("--images",default="distorted_images")
    t.add_argument("--out",required=True)
    k=sub.add_parser("kadid")
    k.add_argument("--csv",required=True,help="dmos.csv")
    k.add_argument("--images",default="images")
    k.add_argument("--out",required=True)
    g=sub.add_parser("csv",help="Generic adapter for KonIQ-10k, BIQ2021 or other datasets")
    for arg in ["csv","images","out","image-col","score-col"]:
        g.add_argument("--"+arg,required=True)
    g.add_argument("--group-col")
    g.add_argument("--min",type=float,required=True); g.add_argument("--max",type=float,required=True)
    g.add_argument("--reverse",action="store_true",help="Use only if high raw values mean worse quality")
    g.add_argument("--split-col",help="Optional metadata split column")
    g.add_argument("--split-value",help="Keep only this official split value")
    s=sub.add_parser("split")
    s.add_argument("--manifest",required=True); s.add_argument("--out",required=True)
    s.add_argument("--seed",type=int,default=42); s.add_argument("--test",type=float,default=.2)
    s.add_argument("--val",type=float,default=.1)
    c=sub.add_parser("check"); c.add_argument("manifests",nargs="+")
    m=sub.add_parser("merge"); m.add_argument("--out",required=True); m.add_argument("manifests",nargs="+")
    a=p.parse_args()
    if a.cmd=="split":
        print(split_manifest(a.manifest,a.out,a.seed,a.test,a.val)); return
    if a.cmd=="check":
        validate_disjoint(*a.manifests); print("Content groups are disjoint"); return
    if a.cmd=="merge":
        if Path(a.out).resolve() in [Path(x).resolve() for x in a.manifests]:
            raise ValueError("Output must not overwrite an input")
        write_csv(a.out,FIELDS,(dict(image=i,score=s,group=g) for path in a.manifests for i,s,g in read_manifest(path)))
        return
    def rows():
        if a.cmd=="tid2013":
            with open(a.mos,encoding="utf-8-sig") as f:
                for line in f:
                    if not line.strip(): continue
                    score,name=line.split()[:2]
                    yield dict(image=str(Path(a.images)/name),score=normalize(float(score),0,9),group=Path(name).stem.split("_")[0])
        elif a.cmd=="kadid":
            for row in read_rows(a.csv,["dist_img","ref_img","dmos"]):
                # KADID's official scale is 1..5, with high score = high quality.
                yield dict(image=str(Path(a.images)/row["dist_img"]),score=normalize(float(row["dmos"]),1,5),group=row["ref_img"])
        else:
            req=[a.image_col,a.score_col]
            if a.group_col: req.append(a.group_col)
            if a.split_col: req.append(a.split_col)
            if bool(a.split_col)!=bool(a.split_value):
                raise ValueError("Supply both --split-col and --split-value")
            for row in read_rows(a.csv,req):
                if a.split_col and row[a.split_col]!=a.split_value: continue
                name=row[a.image_col]
                yield dict(image=str(Path(a.images)/name),
                           score=normalize(float(row[a.score_col]),a.min,a.max,a.reverse),
                           group=row[a.group_col] if a.group_col else name)
    write_csv(a.out,FIELDS,rows())

if __name__=="__main__": main()
