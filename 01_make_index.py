import os
import re
import numpy as np
import pandas as pd
import config as C

def norm(s):
    return re.sub(r"[\s_]+", " ", str(s)).strip().lower()

def find_files(root, pred):
    hits = []
    for d, _, files in os.walk(root):
        for f in files:
            if pred(f):
                hits.append(os.path.join(d, f))
    return hits

def find_label_csv(split):
    env = os.environ.get(f"LABEL_{split.upper()}")
    if env:
        return env
    cands = find_files(C.PATHS["labels_root"], lambda f: f.endswith(".csv") and "nih" in f.lower()
                       and "lt" in f.lower() and split in f.lower() and "balanced" not in f.lower())
    if split == "val":
        cands = [c for c in cands if "train" not in os.path.basename(c).lower()]
    if len(cands) != 1:
        raise SystemExit(f"Could not uniquely find the {split} label CSV, candidates: {cands}. "
                         f"Set LABEL_{split.upper()}=/path/to/file.csv")
    return cands[0]

def read_split(path, split):
    df = pd.read_csv(path)
    id_col = next((c for c in df.columns if df[c].astype(str).str.endswith(".png").mean() > 0.9), None)
    if id_col is None:
        raise SystemExit(f"No image-id column (values ending in .png) in {path}: {list(df.columns)}")
    colmap = {norm(c): c for c in df.columns}
    missing = [c for c in C.CLASSES if norm(c) not in colmap]
    if missing:
        raise SystemExit(f"{path} lacks classes {missing}. Columns are: {list(df.columns)}")
    y = df[[colmap[norm(c)] for c in C.CLASSES]].values.astype(np.uint8)
    out = pd.DataFrame({"image": df[id_col].astype(str).map(os.path.basename), "split": split})
    return out, y

def main():
    parts, ys = [], []
    for split in ["train", "val", "test"]:
        p = find_label_csv(split)
        print(f"[{split}] labels from {p}")
        m, y = read_split(p, split)
        parts.append(m)
        ys.append(y)
    meta = pd.concat(parts, ignore_index=True)
    labels = np.concatenate(ys)

    entry = find_files(C.PATHS["nih_root"], lambda f: f.startswith("Data_Entry_2017") and f.endswith(".csv"))
    if not entry:
        raise SystemExit("Data_Entry_2017.csv (or Data_Entry_2017_v2020.csv) not found under NIH_ROOT")
    de = pd.read_csv(entry[0]).rename(columns={"Image Index": "image", "Patient ID": "patient",
                                               "Patient Age": "age", "Patient Gender": "sex",
                                               "View Position": "view"})
    meta = meta.merge(de[["image", "patient", "age", "sex", "view"]], on="image", how="left")

    print("Indexing PNG files ...")
    pat = re.compile(r"^\d{8}_\d{3}\.png$")
    paths = {os.path.basename(p): p for p in find_files(C.PATHS["nih_root"], lambda f: bool(pat.match(f)))}
    meta["path"] = meta["image"].map(paths)
    lost = meta["path"].isna().sum()
    if lost:
        print(f"WARNING: {lost} labelled images have no PNG; dropping them")
        keep = meta["path"].notna().values
        meta, labels = meta[keep].reset_index(drop=True), labels[keep]

    multi = (labels.sum(1) > 1).mean()
    print(f"images with more than one label: {multi:.1%}")
    if multi == 0:
        print("WARNING: no image has more than one label. These look like the SINGLE-label files; "
              "use the multi-label MICCAI 2023 (PruneCXR) CSVs instead.")
    expected = {"train": 78506, "val": 12533, "test": 21081}
    for s, n in meta["split"].value_counts().items():
        if s in expected and n != expected[s]:
            print(f"NOTE: {s} has {n} images, the published multi-label split has {expected[s]}")
    sp = meta.groupby("split")["patient"].apply(set)
    for a, b in [("train", "val"), ("train", "test"), ("val", "test")]:
        print(f"patients shared {a}/{b}: {len(sp[a] & sp[b])}  (should be 0)")

    tr = labels[meta["split"].values == "train"]
    rows = []
    for j, c in enumerate(C.CLASSES):
        n = int(tr[:, j].sum())
        b = "frequent" if n >= C.RARE_MAX else "rare"
        rows.append({"class": c, "bucket": b, "unseen": c in C.UNSEEN,
                     **{f"n_{s}": int(labels[meta['split'].values == s][:, j].sum())
                        for s in ["train", "val", "test"]}})
    stats = pd.DataFrame(rows).sort_values("n_train", ascending=False)
    print(stats.to_string(index=False))
    print(meta["split"].value_counts().to_string())

    meta.to_csv(C.wdir("meta_nih.csv"), index=False)
    np.save(C.wdir("labels_nih.npy"), labels)
    stats.to_csv(C.wdir("class_stats.csv"), index=False)
    print("saved meta_nih.csv, labels_nih.npy, class_stats.csv")

if __name__ == "__main__":
    main()
