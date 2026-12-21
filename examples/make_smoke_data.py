"""Generate toy images and labels solely for pipeline testing, not IQA research."""
from pathlib import Path
import numpy as np
from PIL import Image
from vrliqa.manifest import write_csv,FIELDS

def main():
    root=Path("data/smoke"); root.mkdir(parents=True,exist_ok=True)
    rng=np.random.default_rng(42)
    for split,n in [("train",12),("val",6),("test",6)]:
        rows=[]
        for i in range(n):
            group=f"{split}_{i}"
            image=rng.integers(0,256,(48,48,3),dtype=np.uint8)
            # Scores are synthetic fixtures, not perceptual labels.
            score=(i+1)/(n+1)
            path=root/f"{group}.png"; Image.fromarray(image).save(path)
            rows.append(dict(image=str(path),score=score,group=group))
        write_csv(root/f"{split}.csv",FIELDS,rows)
if __name__=="__main__": main()
