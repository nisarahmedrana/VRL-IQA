"""CSV manifests and deterministic content-disjoint splitting."""
import csv
import hashlib
from pathlib import Path
import math
from contextlib import ExitStack

FIELDS = ["image", "score", "group"]
PAIR_FIELDS = ["image", "reference", "group", "distortion", "level"]

def read_rows(path, required=FIELDS):
    with open(path, newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        if not set(required).issubset(reader.fieldnames or []):
            raise ValueError(f"{path}: expected columns {required}, got {reader.fieldnames}")
        yield from reader

def read_manifest(path):
    for row in read_rows(path):
        value = float(row["score"])
        if not (math.isfinite(value) and 0 <= value <= 1):
            raise ValueError(f"{row['image']}: score must be finite in [0,1]")
        if not row["group"] or not row["image"]:
            raise ValueError("Empty group or image path")
        yield row["image"], value, row["group"]

def write_csv(path, fields, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer=csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)

def split_manifest(source, out, seed=42, test=.2, val=.1):
    """Approximate proportions by hashing reference/content ID (streaming)."""
    if not 0 <= test < 1 or not 0 <= val < 1 or test+val>=1:
        raise ValueError("Invalid split fractions")
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    counts = dict.fromkeys(["train", "val", "test"], 0)
    with ExitStack() as stack:
        writers = {}
        for name in counts:
            f=stack.enter_context((out/f"{name}.csv").open("w",newline="",encoding="utf-8"))
            writers[name]=csv.writer(f); writers[name].writerow(FIELDS)
        for image,score,group in read_manifest(source):
            u=int.from_bytes(hashlib.sha256(f"{seed}:{group}".encode()).digest()[:8],"big")/2**64
            name="test" if u<test else "val" if u<test+val else "train"
            writers[name].writerow([image,score,group]); counts[name]+=1
    return counts

def validate_disjoint(*paths):
    seen=set()
    for path in paths:
        groups={group for _,_,group in read_manifest(path)}
        overlap=seen & groups
        if overlap:
            raise ValueError(f"Content leakage in {path}, overlapping groups: {sorted(overlap)[:5]}")
        seen.update(groups)
