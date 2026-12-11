import argparse
import glob
import os
import time
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, roc_auc_score
import config as C
from common import Head, class_buckets, load_features, load_meta, per_class_metrics, split_idx

BASELINE = "densenet121_in__linear__bce"

def nih_test_logits(cfg):
    files = sorted(glob.glob(C.wdir("runs", "lt", f"{cfg}__s*.npz")))
    return np.mean([np.load(f)["test_logits"] for f in files], 0) if files else None

def indiana_logits(cfg):
    enc = cfg.split("__")[0]
    if not os.path.exists(C.wdir("features", f"indiana__{enc}.npy")):
        return None
    F = np.asarray(load_features(enc, "indiana"), dtype=np.float32)
    zs = []
    for pt in sorted(glob.glob(C.wdir("runs", "lt", f"{cfg}__s*.pt"))):
        ck = torch.load(pt, map_location="cpu", weights_only=False)
        h = Head(ck["d_in"], ck["n_out"], ck["head"])
        h.load_state_dict(ck["state"])
        with torch.no_grad():
            zs.append(h.eval()(torch.from_numpy((F - ck["mu"]) / ck["sd"])).numpy())
    return np.mean(zs, 0) if zs else None

def macro(y, s, cols):
    ap, auc = np.full(len(cols), np.nan), np.full(len(cols), np.nan)
    for k, j in enumerate(cols):
        yj = y[:, j]
        if 0 < yj.sum() < len(yj):
            ap[k] = average_precision_score(yj, s[:, j])
            auc[k] = roc_auc_score(yj, s[:, j])
    return ap, auc

def ci(x):
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    return (np.percentile(x, 2.5), np.percentile(x, 97.5)) if len(x) else (np.nan, np.nan)

def main():
    ap_ = argparse.ArgumentParser()
    ap_.add_argument("--n_boot", type=int, default=1000)
    ap_.add_argument("--min_pos", type=int, default=10)
    ap_.add_argument("--seed", type=int, default=0)
    a = ap_.parse_args()
    R = lambda f: C.wdir("results", f)

    meta, Y = load_meta("nih")
    tr, te = split_idx(meta, "train"), split_idx(meta, "test")
    buckets, _ = class_buckets(Y[tr], C.CLASSES)
    yte = Y[te]
    mi, yi = load_meta("indiana")
    keep = [j for j in range(len(C.CLASSES)) if yi[:, j].sum() >= a.min_pos]
    subsets = {"all": keep,
               "frequent": [j for j in keep if buckets[C.CLASSES[j]] == "frequent"],
               "rare": [j for j in keep if buckets[C.CLASSES[j]] == "rare"]}
    subsets = {k: v for k, v in subsets.items() if v}
    print(f"Indiana: {len(mi)} images, {mi['patient'].nunique()} studies, {len(keep)} findings kept "
          f"({len(subsets.get('frequent', []))} frequent, {len(subsets.get('rare', []))} rare: "
          f"{', '.join(C.CLASSES[j] for j in subsets.get('rare', []))})")

    cfgs = pd.read_csv(R("lt_configs.csv"))
    cfgs = cfgs[cfgs["loss"].isin(C.LOSSES) & cfgs["encoder"].isin(list(C.ENCODERS))]
    best = list(cfgs.sort_values("val_mAP_mean", ascending=False).groupby("encoder").head(1)["config"])
    configs = list(dict.fromkeys(best + [BASELINE]))

    z_ind, z_nih = {}, {}
    for cfg in configs:
        zi, zn = indiana_logits(cfg), nih_test_logits(cfg)
        if zi is None or zn is None:
            print(f"skipping {cfg}: Indiana features or run files missing")
            continue
        z_ind[cfg], z_nih[cfg] = zi, zn
    configs = [c for c in configs if c in z_ind]
    if not configs:
        raise SystemExit("nothing to evaluate")

    pc = []
    for cfg in configs:
        ap_n, auc_n = per_class_metrics(yte, z_nih[cfg])
        ap_i, auc_i = per_class_metrics(yi, z_ind[cfg])
        for j in keep:
            c = C.CLASSES[j]
            pc.append({"config": cfg, "class": c, "bucket": buckets[c], "unseen_in_task2": c in C.UNSEEN,
                       "n_indiana": int(yi[:, j].sum()), "prev_indiana": yi[:, j].mean(),
                       "n_nih_test": int(yte[:, j].sum()), "prev_nih_test": yte[:, j].mean(),
                       "AP_nih": ap_n[j], "AP_indiana": ap_i[j], "AUROC_nih": auc_n[j], "AUROC_indiana": auc_i[j]})
    pd.DataFrame(pc).to_csv(R("external_per_class.csv"), index=False)

    point = {}
    for cfg in configs:
        api, auci = macro(yi, z_ind[cfg], keep)
        apn, aucn = macro(yte, z_nih[cfg], keep)
        pos = {j: k for k, j in enumerate(keep)}
        point[cfg] = {}
        for name, cols in subsets.items():
            idx = [pos[j] for j in cols]
            point[cfg].update({f"mAP_{name}": np.nanmean(api[idx]), f"AUROC_{name}": np.nanmean(auci[idx]),
                               f"nih_mAP_{name}": np.nanmean(apn[idx]), f"nih_AUROC_{name}": np.nanmean(aucn[idx])})

    rng = np.random.default_rng(a.seed)
    uniq, inv = np.unique(mi["patient"].values, return_inverse=True)
    members = [np.where(inv == g)[0] for g in range(len(uniq))]
    boot = {cfg: {f"{m}_{n}": [] for m in ["mAP", "AUROC"] for n in subsets} for cfg in configs}
    t0 = time.time()
    for b in range(a.n_boot):
        idx = np.concatenate([members[g] for g in rng.integers(0, len(uniq), len(uniq))])
        yb = yi[idx]
        for cfg in configs:
            apb, aucb = macro(yb, z_ind[cfg][idx], keep)
            pos = {j: k for k, j in enumerate(keep)}
            for name, cols in subsets.items():
                k = [pos[j] for j in cols]
                boot[cfg][f"mAP_{name}"].append(np.nanmean(apb[k]))
                boot[cfg][f"AUROC_{name}"].append(np.nanmean(aucb[k]))
        if (b + 1) % 100 == 0:
            print(f"  bootstrap {b + 1}/{a.n_boot}  ({time.time() - t0:.0f}s)")

    summ, diff = [], []
    for cfg in configs:
        r = {"config": cfg, "n_images": len(mi), "n_studies": len(uniq), "n_classes": len(keep),
             "n_rare": len(subsets.get("rare", []))}
        for key, val in point[cfg].items():
            r[key] = val
        for key, vals in boot[cfg].items():
            r[f"{key}_lo"], r[f"{key}_hi"] = ci(vals)
        summ.append(r)
        if cfg != BASELINE and BASELINE in boot:
            d = {"config": cfg, "vs": BASELINE}
            for key in boot[cfg]:
                dv = np.array(boot[cfg][key]) - np.array(boot[BASELINE][key])
                d[f"d{key}"] = point[cfg][key] - point[BASELINE][key]
                d[f"d{key}_lo"], d[f"d{key}_hi"] = ci(dv)
            diff.append(d)
    summ, diff = pd.DataFrame(summ), pd.DataFrame(diff)
    summ.to_csv(R("external_summary.csv"), index=False)
    diff.to_csv(R("external_vs_baseline.csv"), index=False)

    pd.set_option("display.width", 200)
    show = ["config", "mAP_all", "mAP_all_lo", "mAP_all_hi", "AUROC_all", "AUROC_all_lo", "AUROC_all_hi",
            "mAP_rare", "AUROC_rare"]
    print(summ[show].round(3).to_string(index=False))
    if len(diff):
        print(diff[["config", "dmAP_all", "dmAP_all_lo", "dmAP_all_hi", "dAUROC_all", "dAUROC_all_lo",
                    "dAUROC_all_hi", "dmAP_rare", "dmAP_rare_lo", "dmAP_rare_hi"]].round(3).to_string(index=False))
    print("written: external_summary.csv, external_vs_baseline.csv, external_per_class.csv in", C.wdir("results"))

if __name__ == "__main__":
    main()
