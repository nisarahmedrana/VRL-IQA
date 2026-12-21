"""Dataset-level evaluation metrics (without nonlinear score remapping)."""
import numpy as np
from scipy.stats import pearsonr, spearmanr

def evaluate_scores(target, prediction):
    x=np.asarray(target,dtype=float).reshape(-1); y=np.asarray(prediction,dtype=float).reshape(-1)
    if x.shape!=y.shape or x.size==0 or not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("Expected nonempty finite paired scores")
    rmse=float(np.sqrt(np.mean((x-y)**2)))
    if x.size<2 or np.ptp(x)==0 or np.ptp(y)==0:
        plcc=srocc=None
    else:
        plcc=float(pearsonr(x,y).statistic); srocc=float(spearmanr(x,y).statistic)
    return dict(n=int(x.size),plcc=plcc,srocc=srocc,rmse=rmse,mae=float(np.mean(np.abs(x-y))))
