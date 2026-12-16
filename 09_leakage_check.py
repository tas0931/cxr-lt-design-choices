"""Extra validation for Task 2: is the seen-class adapter's gain on unseen findings real
transfer, or label leakage through seen labels that co-occur with them?

  1  Co-occurrence: for each unseen finding, the share of its TRAINING positives that also
     carry each seen label (the paper reports 90.2% Subcutaneous Emphysema -> Emphysema).
  2  Proxy baseline: score each unseen finding with the adapter's own trained output for its
     most co-occurring seen label. If this proxy reaches the adapter's unseen AUROC, the gain
     is explained by the partner label rather than by a new visual concept.
  3  Ablation: retrain the adapter with the co-occurring seen labels REMOVED from its training
     targets (no_emph: without Emphysema; no_emph_ptx: without Emphysema and Pneumothorax) and
     re-score the unseen findings. Uses exactly the same code and settings as 06_zeroshot.py.

No unseen label is used for training or selection here either; unseen labels are only used
to compute test metrics, as in 06_zeroshot.py.

usage:  python 09_leakage_check.py [--n_boot 1000] [--encoders biomedclip clip_b16]
Outputs: results/leakage_cooccurrence.csv, results/leakage_per_class.csv,
         results/leakage_summary.csv, results/leakage_bootstrap.csv
"""
import argparse
import importlib
import os
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import config as C
from common import load_features, load_meta, patient_bootstrap, per_class_metrics, split_idx

zs = importlib.import_module("06_zeroshot")     # reuse Adapter / train_adapter unchanged
U = [C.CLASSES.index(c) for c in C.UNSEEN]
S = [C.CLASSES.index(c) for c in C.SEEN]
ABLATIONS = {"adapter_full": [], "adapter_no_emph": ["Emphysema"],
             "adapter_no_emph_ptx": ["Emphysema", "Pneumothorax"]}


def cooccurrence(ytr):
    rows = []
    for u in U:
        pos = ytr[:, u] == 1
        for s in S:
            rows.append({"unseen": C.CLASSES[u], "n_train_unseen": int(pos.sum()), "seen": C.CLASSES[s],
                         "share": float(ytr[pos, s].mean()) if pos.any() else np.nan})
    df = pd.DataFrame(rows).sort_values(["unseen", "share"], ascending=[True, False])
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_boot", type=int, default=1000)
    ap.add_argument("--seeds", nargs="+", type=int, default=C.SEEDS)
    ap.add_argument("--encoders", nargs="+", default=None)
    ap.add_argument("--loss", default="bce", choices=["bce", "asl"])
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    R = lambda f: C.wdir("results", f)

    meta, Y = load_meta("nih")
    tr, va, te = (split_idx(meta, s) for s in ["train", "val", "test"])
    ytr, yte = Y[tr], Y[te]
    groups = meta["patient"].values[te]

    co = cooccurrence(ytr)
    co.to_csv(R("leakage_cooccurrence.csv"), index=False)
    top = co[co["seen"] != "No Finding"].groupby("unseen").head(1).set_index("unseen")
    print("== most co-occurring seen finding per unseen finding (training split, No Finding excluded) ==")
    print(top[["n_train_unseen", "seen", "share"]].round(3).to_string())

    encs = a.encoders or [e for e, i in C.ENCODERS.items()
                          if i["vlm"] and os.path.exists(C.wdir("text", f"{e}.npz"))]
    per_class, summary, boots = [], [], []
    for enc in encs:
        bank = np.load(C.wdir("text", f"{enc}.npz"))
        scale = float(bank["logit_scale"])
        Fx = F.normalize(torch.from_numpy(np.asarray(load_features(enc), dtype=np.float32)), dim=-1).to(dev)
        T_ens = torch.from_numpy(bank["pos_ens"]).float().to(dev)
        T_single = torch.from_numpy(bank["pos_single"]).float().to(dev)
        Xtr, Xva, Xte = Fx[tr], Fx[va], Fx[te]
        scores = {"single": (scale * Xte @ T_single.t()).cpu().numpy()}
        seen_out = {}
        for name, drop in ABLATIONS.items():
            S_k = [s for s in S if C.CLASSES[s] not in drop]
            Ytr_k = torch.from_numpy(Y[tr][:, S_k].astype(np.float32)).to(dev)
            Yva_k = torch.from_numpy(Y[va][:, S_k].astype(np.float32)).to(dev)
            emb, outs = [], []
            for seed in a.seeds:
                ad = zs.train_adapter(Xtr, Ytr_k, Xva, Yva_k, T_ens[S_k], scale, a.loss, seed, dev)
                with torch.no_grad():
                    emb.append(ad.embed(Xte))
                    outs.append(ad(Xte))
            et = F.normalize(torch.stack(emb).mean(0), dim=-1)
            scores[name] = (scale * et @ T_ens.t()).cpu().numpy()
            seen_out[name] = (S_k, torch.stack(outs).mean(0).cpu().numpy())
            print(f"{enc} {name}: trained on {len(S_k)} seen labels")

        # proxy: the full adapter's trained output for the unseen finding's top seen partner
        S_full, out_full = seen_out["adapter_full"]
        proxy = np.zeros((len(te), len(C.CLASSES)), dtype=np.float32)
        for u in U:
            partner = C.CLASSES.index(top.loc[C.CLASSES[u], "seen"])
            proxy[:, u] = out_full[:, S_full.index(partner)]
        scores["proxy_partner_label"] = proxy

        for meth, s in scores.items():
            ap_u, auc_u = per_class_metrics(yte[:, U], s[:, U])
            for j, c in enumerate(C.UNSEEN):
                per_class.append({"encoder": enc, "method": meth, "class": c, "AP": ap_u[j], "AUROC": auc_u[j]})
            no_subq = [j for j, c in enumerate(C.UNSEEN) if c != "Subcutaneous Emphysema"]
            summary.append({"encoder": enc, "method": meth, "mAP_unseen": np.nanmean(ap_u),
                            "AUROC_unseen": np.nanmean(auc_u), "mAP_unseen_excl_subq": np.nanmean(ap_u[no_subq]),
                            "AUROC_unseen_excl_subq": np.nanmean(auc_u[no_subq])})
            if meth != "single":
                for ref in ["single"] + (["adapter_full"] if meth.startswith("adapter_no") else []):
                    r = patient_bootstrap(yte[:, U], s[:, U], groups, a.n_boot, s_ref=scores[ref][:, U])
                    boots.append({"encoder": enc, "method": meth, "vs": ref, **r})
        del Fx

    pc = pd.DataFrame(per_class)
    pc.to_csv(R("leakage_per_class.csv"), index=False)
    sm = pd.DataFrame(summary)
    sm.to_csv(R("leakage_summary.csv"), index=False)
    pd.DataFrame(boots).to_csv(R("leakage_bootstrap.csv"), index=False)
    print("\n== unseen AUROC per class ==")
    print(pc.pivot_table(index=["encoder", "class"], columns="method", values="AUROC").round(3).to_string())
    print("\n== summary ==")
    print(sm.round(4).to_string(index=False))
    print("\n== paired bootstrap (unseen mAP) ==")
    print(pd.DataFrame(boots)[["encoder", "method", "vs", "diff_mean", "diff_lo", "diff_hi"]].round(4)
          .to_string(index=False))


if __name__ == "__main__":
    main()
