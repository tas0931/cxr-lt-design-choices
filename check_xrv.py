import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config as C
from common import load_meta, split_idx
import numpy as np
import torch
from sklearn.metrics import roc_auc_score
import torchxrayvision as xrv

dev = "cuda" if torch.cuda.is_available() else "cpu"
meta, Y = load_meta("nih")
te = split_idx(meta, "test")
rng = np.random.default_rng(0)
idx = np.sort(rng.choice(te, size=min(3000, len(te)), replace=False))
S = C.IMG_SIZE
imgs = np.memmap(C.wdir(f"images_nih_{S}.u8"), dtype=np.uint8, mode="r", shape=(len(meta), S, S))

def norm(n):
    return n.replace("_", " ").lower()

for weights in ["densenet121-res224-nih", "densenet121-res224-mimic_ch"]:
    m = xrv.models.DenseNet(weights=weights).eval().to(dev)
    names = {norm(p): i for i, p in enumerate(m.pathologies)}
    shared = [c for c in C.CLASSES if norm(c) in names]
    outs = []
    with torch.inference_mode():
        for s in range(0, len(idx), 64):
            x = torch.from_numpy(np.array(imgs[idx[s:s + 64]])).to(dev).float()
            x = (x / 255 * 2048 - 1024).unsqueeze(1)
            outs.append(m(x).float().cpu().numpy())
    P = np.concatenate(outs)
    print(f"\n== {weights}")
    aucs = []
    for c in shared:
        y = Y[idx, C.CLASSES.index(c)]
        if 0 < y.sum() < len(y):
            a = roc_auc_score(y, P[:, names[norm(c)]])
            aucs.append(a)
            print(f"  {c:20s} AUROC {a:.3f}   (positives {int(y.sum())})")
    print(f"  mean AUROC {np.mean(aucs):.3f}")
    del m
