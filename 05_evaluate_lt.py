"""Evaluate Task 1 runs: discrimination, thresholding, calibration, factor main effects,
patient-level bootstrap against the baseline, subgroups, and optional external test.

usage: python 05_evaluate_lt.py [--n_boot 500] [--baseline densenet121_in__linear__bce]
Outputs in results/: lt_runs.csv, lt_configs.csv, main_effects.csv, per_class_best.csv,
bootstrap_vs_baseline.csv, subgroups.csv, external_indiana.csv (if Indiana features exist)
"""
import argparse
import glob
import os
import numpy as np
import pandas as pd
import torch
import config as C
from common import (Head, best_thresholds, class_buckets, ece_per_class, f1_scores, fit_platt, fit_temperature,
                    load_features, load_meta, patient_bootstrap, per_class_metrics, sigmoid, split_idx,
                    summarize)


def parse(tag):
    enc, head, loss, s = tag.split("__")
    return {"encoder": enc, "head": head, "loss": loss, "seed": int(s[1:]), "config": f"{enc}__{head}__{loss}"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_boot", type=int, default=500)
    ap.add_argument("--baseline", default="densenet121_in__linear__bce")
    a = ap.parse_args()
    R = lambda f: C.wdir("results", f)

    meta, Y = load_meta("nih")
    tr, va, te = (split_idx(meta, s) for s in ["train", "val", "test"])
    ytr, yva, yte = Y[tr], Y[va], Y[te]
    buckets, _ = class_buckets(ytr, C.CLASSES)

    rows, logits = [], {}
    for f in sorted(glob.glob(C.wdir("runs", "lt", "*.npz"))):
        tag = os.path.basename(f)[:-4]
        if tag.split("__")[0] not in C.ENCODERS:
            continue   # excluded encoder
        d = np.load(f)
        zva, zte = d["val_logits"], d["test_logits"]
        logits[tag] = (zva, zte)
        r = parse(tag)
        r["val_mAP"] = float(d["val_mAP"])
        m, _, _ = summarize(yte, zte, C.CLASSES, buckets)
        r.update(m)
        pva, pte = sigmoid(zva), sigmoid(zte)
        r["F1_at_0.5"] = np.nanmean(f1_scores(yte, pte, 0.5))
        r["F1_tuned"] = np.nanmean(f1_scores(yte, pte, best_thresholds(yva, pva)))
        r["ECE_raw"] = np.nanmean(ece_per_class(yte, pte))
        Tc = fit_temperature(zva, yva)
        r["ECE_ts"] = np.nanmean(ece_per_class(yte, sigmoid(zte / Tc)))
        pa, pb = fit_platt(zva, yva)
        r["ECE_platt"] = np.nanmean(ece_per_class(yte, sigmoid(pa * zte + pb)))
        rows.append(r)
    runs = pd.DataFrame(rows)
    if runs.empty:
        raise SystemExit("no runs found; run 04_train_probes.py first")
    runs.to_csv(R("lt_runs.csv"), index=False)

    metrics = ["mAP", "mAP_frequent", "mAP_rare", "AUROC", "AUROC_frequent", "AUROC_rare",
               "F1_at_0.5", "F1_tuned", "ECE_raw", "ECE_ts", "ECE_platt"]
    metrics = [m for m in metrics if m in runs]
    agg = runs.groupby(["config", "encoder", "head", "loss"])[metrics + ["val_mAP"]].agg(["mean", "std"])
    agg.columns = [f"{m}_{s}" for m, s in agg.columns]
    agg = agg.reset_index().sort_values("val_mAP_mean", ascending=False)
    agg.to_csv(R("lt_configs.csv"), index=False)
    print(agg[["config", "mAP_mean", "mAP_rare_mean", "F1_tuned_mean", "ECE_platt_mean"]].head(15).to_string(index=False))

    # Main effects: average each metric over all other factors and seeds
    eff = []
    for fac in ["encoder", "head", "loss"]:
        g = runs.groupby(fac)[metrics].mean()
        for lvl, row in g.iterrows():
            eff.append({"factor": fac, "level": lvl, **row.to_dict()})
    pd.DataFrame(eff).to_csv(R("main_effects.csv"), index=False)

    # Seed-ensembled logits per config
    ens = {}
    for cfg in runs["config"].unique():
        tags = [t for t in logits if t.startswith(cfg + "__s")]
        ens[cfg] = (np.mean([logits[t][0] for t in tags], 0), np.mean([logits[t][1] for t in tags], 0))

    # Best config per encoder (selected on VALIDATION, never on test)
    best = agg.sort_values("val_mAP_mean", ascending=False).groupby("encoder").head(1)
    pc = []
    for cfg in best["config"]:
        ap_, auc_ = per_class_metrics(yte, ens[cfg][1])
        for j, c in enumerate(C.CLASSES):
            pc.append({"config": cfg, "class": c, "bucket": buckets[c], "n_train": int(ytr[:, j].sum()),
                       "n_test": int(yte[:, j].sum()), "AP": ap_[j], "AUROC": auc_[j]})
    pd.DataFrame(pc).to_csv(R("per_class_best.csv"), index=False)

    # Patient-level paired bootstrap vs baseline, for each encoder's best config + all losses of the
    # overall best encoder/head (isolates the loss effect)
    groups = meta["patient"].values[te]
    top = best.iloc[0]
    compare = list(best["config"]) + [f"{top['encoder']}__{top['head']}__{l}" for l in C.LOSSES]
    compare = [c for c in dict.fromkeys(compare) if c in ens and c != a.baseline]
    if a.baseline in ens:
        bs = []
        for cfg in compare:
            rare = [j for j, c in enumerate(C.CLASSES) if buckets[c] == "rare"]
            r = patient_bootstrap(yte, ens[cfg][1], groups, a.n_boot, s_ref=ens[a.baseline][1],
                                  subsets={"rare": rare})
            bs.append({"config": cfg, "vs": a.baseline, **r})
            print(f"bootstrap {cfg}: dmAP {r['diff_mean']:+.4f} [{r['diff_lo']:+.4f}, {r['diff_hi']:+.4f}]  "
                  f"rare dmAP {r['rare_diff_mean']:+.4f} [{r['rare_diff_lo']:+.4f}, {r['rare_diff_hi']:+.4f}]")
        pd.DataFrame(bs).to_csv(R("bootstrap_vs_baseline.csv"), index=False)
    else:
        print(f"baseline {a.baseline} not found; skipping bootstrap")

    # Subgroups (validation track asks for these)
    sub = []
    m_te = meta.iloc[te]
    age = pd.cut(m_te["age"].clip(upper=100), [0, 40, 60, 200], labels=["<40", "40-60", ">60"], right=False)
    for cfg in best["config"]:
        z = ens[cfg][1]
        for name, mask in [("sex=M", m_te["sex"].values == "M"), ("sex=F", m_te["sex"].values == "F"),
                           *[(f"age{lv}", (age == lv).values) for lv in ["<40", "40-60", ">60"]],
                           ("view=PA", m_te["view"].values == "PA"), ("view=AP", m_te["view"].values == "AP")]:
            if mask.sum() < 100:
                continue
            m, _, _ = summarize(yte[mask], z[mask], C.CLASSES, buckets)
            sub.append({"config": cfg, "subgroup": name, "n": int(mask.sum()), **m})
    pd.DataFrame(sub).to_csv(R("subgroups.csv"), index=False)

    # Optional external test on Indiana (frozen heads applied to Indiana features)
    if os.path.exists(C.wdir("meta_indiana.csv")):
        mi, yi = load_meta("indiana")
        keep = [j for j in range(len(C.CLASSES)) if yi[:, j].sum() >= 10]
        ext = []
        for cfg in best["config"]:
            enc = cfg.split("__")[0]
            fpath = C.wdir("features", f"indiana__{enc}.npy")
            if not os.path.exists(fpath):
                continue
            Fi = np.asarray(load_features(enc, "indiana"), dtype=np.float32)
            zs = []
            for pt in sorted(glob.glob(C.wdir("runs", "lt", f"{cfg}__s*.pt"))):
                ck = torch.load(pt, map_location="cpu", weights_only=False)
                h = Head(ck["d_in"], ck["n_out"], ck["head"])
                h.load_state_dict(ck["state"])
                with torch.no_grad():
                    zs.append(h.eval()(torch.from_numpy((Fi - ck["mu"]) / ck["sd"])).numpy())
            z = np.mean(zs, 0)
            ap_e, auc_e = per_class_metrics(yi[:, keep], z[:, keep])
            ap_i, auc_i = per_class_metrics(yte[:, keep], ens[cfg][1][:, keep])
            ext.append({"config": cfg, "n_classes": len(keep), "mAP_internal": np.nanmean(ap_i),
                        "mAP_external": np.nanmean(ap_e), "AUROC_internal": np.nanmean(auc_i),
                        "AUROC_external": np.nanmean(auc_e)})
        pd.DataFrame(ext).to_csv(R("external_indiana.csv"), index=False)
        print(pd.DataFrame(ext).to_string(index=False))
    print("results written to", C.wdir("results"))


if __name__ == "__main__":
    main()
