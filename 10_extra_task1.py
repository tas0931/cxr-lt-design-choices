import argparse
import glob
import itertools
import os
import time
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import config as C
from common import (Head, MultiLabelLoss, best_thresholds, class_buckets, ece_per_class, f1_scores, fit_platt,
                    fit_temperature, load_features, load_meta, patient_bootstrap, per_class_metrics, sigmoid,
                    split_idx, summarize)
from extra_losses import DBLoss, LDAMLoss

EXTRA = C.wdir("runs", "lt_extra")

def make_loss(kind, ytr):
    pos, n = ytr.sum(0).cpu().numpy(), len(ytr)
    if kind == "ldam_drw":
        return LDAMLoss(pos)
    if kind == "db":
        return DBLoss(pos, n)
    if kind == "bce_long":
        return MultiLabelLoss("bce", pos, n)
    raise ValueError(kind)

def run_epochs(model, crit, Xtr, Ytr, Xva, Yva, seed, epochs, patience, lr, select, bs=1024, wd=1e-4,
               init_best=None):
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    g = torch.Generator(device="cpu").manual_seed(seed)
    yva = Yva.cpu().numpy()
    best_score, best_map, best_state, best_ep, bad = (init_best or (-np.inf, -1, None)) + (0, 0)
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(len(Xtr), generator=g).to(Xtr.device)
        for s in range(0, len(perm), bs):
            b = perm[s:s + bs]
            loss = crit(model(Xtr[b]), Ytr[b])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        sched.step()
        model.eval()
        with torch.no_grad():
            zva = model(Xva)
            vmap = float(np.nanmean(per_class_metrics(yva, zva.cpu().numpy())[0]))
            score = vmap if select == "map" else -float(F.binary_cross_entropy_with_logits(zva, Yva))
        if score > best_score:
            best_score, best_map, best_ep, bad = score, vmap, ep, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    return best_state, best_map, best_ep, best_score

def train_one(Xtr, Ytr, Xva, Yva, head, kind, seed, dev):
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = Head(Xtr.shape[1], Ytr.shape[1], head).to(dev)
    crit = make_loss(kind, Ytr).to(dev)
    if kind == "bce_long":
        st, vmap, ep, _ = run_epochs(model, crit, Xtr, Ytr, Xva, Yva, seed, 200, 20, 1e-3, "loss")
        model.load_state_dict(st)
        return model.eval(), vmap, ep
    st, vmap, ep, sc = run_epochs(model, crit, Xtr, Ytr, Xva, Yva, seed, 50, 6, 1e-3, "map")
    if kind == "ldam_drw":
        model.load_state_dict(st)
        crit.drw = True
        st2, vmap2, ep2, _ = run_epochs(model, crit, Xtr, Ytr, Xva, Yva, seed + 1000, 20, 6, 1e-4, "map",
                                        init_best=(sc, vmap, st))
        st, vmap, ep = st2, vmap2, (ep if st2 is st else 50 + ep2)
    model.load_state_dict(st)
    return model.eval(), vmap, ep

def train_all(parts, encs, seeds, dev):
    meta, Y = load_meta("nih")
    tr, va, te = (split_idx(meta, s) for s in ["train", "val", "test"])
    jobs = []
    if "A" in parts:
        jobs += [(h, k) for h in C.HEADS for k in ["ldam_drw", "db"]]
    if "B" in parts:
        jobs += [("linear", "bce_long")]
    for enc in encs:
        F_ = np.asarray(load_features(enc), dtype=np.float32)
        mu, sd = F_[tr].mean(0), F_[tr].std(0) + 1e-6
        F_ = (F_ - mu) / sd
        T = lambda idx: torch.from_numpy(F_[idx]).to(dev)
        L = lambda idx: torch.from_numpy(Y[idx].astype(np.float32)).to(dev)
        Xtr, Xva, Xte, Ytr, Yva = T(tr), T(va), T(te), L(tr), L(va)
        for (head, kind), seed in itertools.product(jobs, seeds):
            tag = f"{enc}__{head}__{kind}__s{seed}"
            out = os.path.join(EXTRA, f"{tag}.npz")
            if os.path.exists(out):
                continue
            t0 = time.time()
            model, vmap, ep = train_one(Xtr, Ytr, Xva, Yva, head, kind, seed, dev)
            with torch.no_grad():
                zva, zte = model(Xva).cpu().numpy(), model(Xte).cpu().numpy()
            np.savez(out, val_logits=zva, test_logits=zte, val_mAP=vmap, best_epoch=ep)
            print(f"{tag}: val mAP {vmap:.4f} (epoch {ep})  {time.time() - t0:.0f}s")
        del F_, Xtr, Xva, Xte
        if dev == "cuda":
            torch.cuda.empty_cache()

def evaluate_runs(paths, yva, yte, buckets):
    rows, logits = [], {}
    for f in paths:
        tag = os.path.basename(f)[:-4]
        enc, head, loss, s = tag.split("__")
        if enc not in C.ENCODERS:
            continue
        d = np.load(f)
        zva, zte = d["val_logits"], d["test_logits"]
        logits[tag] = (zva, zte)
        r = {"encoder": enc, "head": head, "loss": loss, "seed": int(s[1:]), "config": f"{enc}__{head}__{loss}",
             "val_mAP": float(d["val_mAP"]), "best_epoch": int(d["best_epoch"])}
        r.update(summarize(yte, zte, C.CLASSES, buckets)[0])
        pva, pte = sigmoid(zva), sigmoid(zte)
        r["F1_at_0.5"] = np.nanmean(f1_scores(yte, pte, 0.5))
        r["F1_tuned"] = np.nanmean(f1_scores(yte, pte, best_thresholds(yva, pva)))
        r["ECE_raw"] = np.nanmean(ece_per_class(yte, pte))
        r["ECE_ts"] = np.nanmean(ece_per_class(yte, sigmoid(zte / fit_temperature(zva, yva))))
        a_, b_ = fit_platt(zva, yva)
        r["ECE_platt"] = np.nanmean(ece_per_class(yte, sigmoid(a_ * zte + b_)))
        rows.append(r)
    return pd.DataFrame(rows), logits

def ensemble(logits, cfg):
    tags = [t for t in logits if t.startswith(cfg + "__s")]
    return np.mean([logits[t][0] for t in tags], 0), np.mean([logits[t][1] for t in tags], 0)

def evaluate(n_boot, baseline):
    R = lambda f: C.wdir("results", f)
    meta, Y = load_meta("nih")
    tr, va, te = (split_idx(meta, s) for s in ["train", "val", "test"])
    yva, yte = Y[va], Y[te]
    buckets, _ = class_buckets(Y[tr], C.CLASSES)
    rare = [j for j, c in enumerate(C.CLASSES) if buckets[c] == "rare"]

    ex, ex_logits = evaluate_runs(sorted(glob.glob(os.path.join(EXTRA, "*.npz"))), yva, yte, buckets)
    if ex.empty:
        raise SystemExit("no extra runs found in runs/lt_extra; run without --eval_only first")
    metrics = ["mAP", "mAP_frequent", "mAP_rare", "AUROC", "AUROC_rare", "F1_at_0.5", "F1_tuned",
               "ECE_raw", "ECE_ts", "ECE_platt", "best_epoch"]
    agg = ex.groupby(["config", "encoder", "head", "loss"])[metrics + ["val_mAP"]].mean().reset_index()
    agg.to_csv(R("extra_task1_configs.csv"), index=False)

    orig_path = R("lt_runs.csv")
    if os.path.exists(orig_path):
        orig = pd.read_csv(orig_path)
        both = pd.concat([orig.assign(source="main grid"), ex.assign(source="extra")], ignore_index=True)
        keep = [m for m in metrics if m in both]
        by_loss = both.groupby(["source", "loss"])[keep].mean().reset_index()

        lin = both[(both["head"] == "linear") & both["loss"].isin(["bce", "bce_long"])]
        by_lin = lin.groupby(["source", "loss", "encoder"])[keep].mean().reset_index()
        by_loss.to_csv(R("extra_task1_vs_original.csv"), index=False)
        by_lin.to_csv(R("extra_task1_linear_convergence.csv"), index=False)
        print("\n== by loss (mean over encoders, heads, seeds) ==")
        print(by_loss[["source", "loss", "mAP", "mAP_rare", "AUROC_rare", "F1_tuned", "ECE_raw", "ECE_ts",
                       "ECE_platt"]].round(4).to_string(index=False))
        print("\n== linear head, BCE: main grid (stop on val mAP) vs bce_long (stop on val loss) ==")
        print(by_lin[["loss", "encoder", "mAP", "mAP_rare", "ECE_raw", "ECE_platt", "best_epoch"]]
              .round(4).to_string(index=False))

    base_files = sorted(glob.glob(C.wdir("runs", "lt", f"{baseline}__s*.npz")))
    if not base_files:
        print(f"baseline {baseline} not found in runs/lt; skipping bootstrap")
        return
    _, base_logits = evaluate_runs(base_files, yva, yte, buckets)
    z_base = np.mean([v[1] for v in base_logits.values()], 0)
    groups = meta["patient"].values[te]
    bs = []
    for cfg in agg["config"]:
        _, z = ensemble(ex_logits, cfg)
        r = patient_bootstrap(yte, z, groups, n_boot, s_ref=z_base, subsets={"rare": rare})
        bs.append({"config": cfg, "vs": baseline, **r})
        print(f"bootstrap {cfg}: dmAP {r['diff_mean']:+.4f} [{r['diff_lo']:+.4f}, {r['diff_hi']:+.4f}]  "
              f"rare {r['rare_diff_mean']:+.4f} [{r['rare_diff_lo']:+.4f}, {r['rare_diff_hi']:+.4f}]")
    pd.DataFrame(bs).to_csv(R("extra_task1_bootstrap.csv"), index=False)
    print("written:", R("extra_task1_configs.csv"))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parts", nargs="+", default=["A", "B"], choices=["A", "B"])
    ap.add_argument("--encoders", nargs="+", default=None)
    ap.add_argument("--seeds", nargs="+", type=int, default=C.SEEDS)
    ap.add_argument("--n_boot", type=int, default=1000)
    ap.add_argument("--baseline", default="densenet121_in__linear__bce")
    ap.add_argument("--eval_only", action="store_true")
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if not a.eval_only:
        encs = a.encoders or [e for e in C.ENCODERS if os.path.exists(C.wdir("features", f"nih__{e}.npy"))]
        print("device:", dev, "encoders:", encs)
        train_all(a.parts, encs, a.seeds, dev)
    evaluate(a.n_boot, a.baseline)

if __name__ == "__main__":
    main()
