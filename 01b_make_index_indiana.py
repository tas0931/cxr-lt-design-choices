import os
import re
import numpy as np
import pandas as pd
import config as C

RULES = {
    "Atelectasis": r"atelectas",
    "Calcification of the Aorta": r"(calcinosis|calcifi)[^;]*aort|aort[^;]*(calcinosis|calcifi)",
    "Cardiomegaly": r"cardiomegaly",
    "Consolidation": r"consolidation",
    "Edema": r"edema",
    "Effusion": r"pleural effusion",
    "Emphysema": r"(?<!subcutaneous )emphysema",
    "Fibrosis": r"fibrosis",
    "Hernia": r"hernia",
    "Infiltration": r"infiltrat",
    "Mass": r"\bmass",
    "Nodule": r"nodul",
    "Pleural Thickening": r"thicken[^;]*pleura|pleura[^;]*thicken",
    "Pneumomediastinum": r"pneumomediastinum",
    "Pneumonia": r"pneumonia",
    "Pneumoperitoneum": r"pneumoperitoneum",
    "Pneumothorax": r"pneumothorax",
    "Subcutaneous Emphysema": r"subcutaneous emphysema",
    "Tortuous Aorta": r"aort[^;]*tortuous|tortuous[^;]*aort",
}

def find(root, name):
    for d, _, files in os.walk(root):
        if name in files:
            return os.path.join(d, name)
    raise SystemExit(f"{name} not found under {root}")

def main():
    rep = pd.read_csv(find(C.PATHS["indiana_root"], "indiana_reports.csv"))
    proj = pd.read_csv(find(C.PATHS["indiana_root"], "indiana_projections.csv"))
    proj = proj[proj["projection"].str.lower() == "frontal"]
    df = proj.merge(rep[["uid", "MeSH", "Problems"]], on="uid", how="inner")

    pngs = {}
    for d, _, files in os.walk(C.PATHS["indiana_root"]):
        for f in files:
            if f.endswith(".png"):
                pngs[f] = os.path.join(d, f)
    df["path"] = df["filename"].map(pngs)
    df = df[df["path"].notna()].reset_index(drop=True)

    y = np.zeros((len(df), len(C.CLASSES)), dtype=np.uint8)
    for i, (mesh, prob) in enumerate(zip(df["MeSH"].fillna(""), df["Problems"].fillna(""))):
        terms = [t.strip().lower() for t in str(mesh).split(";")]
        for j, c in enumerate(C.CLASSES):
            if c == "No Finding":
                y[i, j] = str(prob).strip().lower() == "normal"
            elif any(re.search(RULES[c], t) for t in terms):
                y[i, j] = 1

    meta = pd.DataFrame({"image": df["filename"], "path": df["path"], "split": "test",
                         "patient": df["uid"], "age": np.nan, "sex": np.nan, "view": "frontal"})
    print(pd.Series(y.sum(0), index=C.CLASSES).sort_values(ascending=False).to_string())
    print(f"{len(meta)} frontal images from {meta['patient'].nunique()} studies")
    meta.to_csv(C.wdir("meta_indiana.csv"), index=False)
    np.save(C.wdir("labels_indiana.npy"), y)

if __name__ == "__main__":
    main()
