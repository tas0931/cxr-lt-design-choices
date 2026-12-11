import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config as C
from common import load_meta
import importlib
import numpy as np
import pandas as pd

pre = importlib.import_module("02_preprocess")
meta, Y = load_meta("nih")
S = C.IMG_SIZE
imgs = np.memmap(C.wdir(f"images_nih_{S}.u8"), dtype=np.uint8, mode="r", shape=(len(meta), S, S))
rng = np.random.default_rng(1)

idx = rng.choice(len(meta), 300, replace=False)
diffs = []
for i in idx:
    fresh, ok = pre.load_one(meta["path"].iloc[i])
    diffs.append(np.abs(fresh.astype(int) - imgs[i].astype(int)).mean())
diffs = np.array(diffs)
print(f"[1] cache vs PNG: mean abs pixel difference {diffs.mean():.2f}; "
      f"{(diffs > 1).sum()} of 300 images differ (should be 0)")
blank = (np.array([imgs[i].std() for i in idx]) < 1).sum()
print(f"    blank or near-constant cached images among them: {blank}")

entry = None
for d, _, files in os.walk(C.PATHS["nih_root"]):
    for f in files:
        if f.startswith("Data_Entry_2017") and f.endswith(".csv"):
            entry = os.path.join(d, f)
if entry:
    de = pd.read_csv(entry).set_index("Image Index")["Finding Labels"]
    fl = meta["image"].map(de).fillna("")
    print("[2] agreement of NIH-CXR-LT labels with Data_Entry_2017 (should be close to 1.000):")
    for c in ["Atelectasis", "Cardiomegaly", "Effusion", "Emphysema", "Hernia", "Infiltration",
              "Mass", "Nodule", "Pneumothorax", "Pleural Thickening", "No Finding"]:
        key = "Pleural_Thickening" if c == "Pleural Thickening" else c
        orig = fl.str.split("|").map(lambda L: key in L).values
        ours = Y[:, C.CLASSES.index(c)].astype(bool)
        both = (orig & ours).sum()
        print(f"    {c:20s} agree {np.mean(orig == ours):.3f}   NIH positives {orig.sum():6d}   "
              f"ours {ours.sum():6d}   overlap {both:6d}")
else:
    print("[2] Data_Entry_2017 csv not found under NIH_ROOT; skipped")

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    pick = rng.choice(len(meta), 8, replace=False)
    fig, ax = plt.subplots(2, 4, figsize=(12, 7))
    for a, i in zip(ax.ravel(), pick):
        a.imshow(imgs[i], cmap="gray")
        labs = [c for j, c in enumerate(C.CLASSES) if Y[i, j]]
        a.set_title(f"{meta['image'].iloc[i]}\n{', '.join(labs)[:40]}", fontsize=8)
        a.axis("off")
    fig.tight_layout()
    fig.savefig(C.wdir("check_images.png"), dpi=90)
    print("[3] saved", C.wdir("check_images.png"))
except Exception as e:
    print("[3] picture skipped:", e)
