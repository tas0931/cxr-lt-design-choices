import argparse
import os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import config as C
from common import (MultiLabelLoss, ece_per_class, f1_scores, load_features, load_meta, patient_bootstrap,
                    per_class_metrics, sigmoid, split_idx)

U = [C.CLASSES.index(c) for c in C.UNSEEN]
S = [C.CLASSES.index(c) for c in C.SEEN]

def softmax_pos(cp, cn, scale):
    return torch.softmax(torch.stack([cp, cn], -1) * scale, -1)[..., 0]

def fit_global_platt(z, y, iters=300):
    zt = torch.as_tensor(z, dtype=torch.float32).flatten()
    yt = torch.as_tensor(y, dtype=torch.float32).flatten()
    mu, sd = zt.mean(), zt.std() + 1e-6
    zn = (zt - mu) / sd
    w = torch.zeros(2, requires_grad=True)
    opt = torch.optim.Adam([w], lr=0.05)
    for _ in range(iters):
        opt.zero_grad()
        loss = F.binary_cross_entropy_with_logits(w[0].exp() * zn + w[1], yt)
        loss.backward()
        opt.step()
    w = w.detach()
    a_n, b_n = float(w[0].exp()), float(w[1])
    return a_n / float(sd), b_n - a_n * float(mu) / float(sd)

class Adapter(nn.Module):
    def __init__(self, d, text_seen, init_scale, init_bias):
        super().__init__()
        self.W = nn.Linear(d, d, bias=False)
        nn.init.zeros_(self.W.weight)
        self.register_buffer("T", text_seen)
        self.log_s = nn.Parameter(torch.tensor(float(np.log(init_scale))))
        self.b = nn.Parameter(init_bias.clone())

    def embed(self, x):
        return F.normalize(x + self.W(x), dim=-1)

    def forward(self, x):
        return self.log_s.exp() * self.embed(x) @ self.T.t() + self.b

def train_adapter(X, Y, Xva, Yva, T_seen, scale, loss_kind, seed, dev, epochs=30, patience=5, bs=1024):
    torch.manual_seed(seed)
    with torch.no_grad():
        z0 = scale * X @ T_seen.t()
        prior = Y.mean(0).clamp(1e-4, 1 - 1e-4)
        bias = -z0.mean(0) + torch.log(prior / (1 - prior))
    m = Adapter(X.shape[1], T_seen, scale, bias).to(dev)
    crit = MultiLabelLoss(loss_kind, Y.sum(0).cpu().numpy(), len(Y)).to(dev)
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=1e-4)
    best, state, bad = -1, None, 0
    g = torch.Generator().manual_seed(seed)
    for ep in range(epochs):
        m.train()
        perm = torch.randperm(len(X), generator=g).to(dev)
        for s in range(0, len(perm), bs):
            b = perm[s:s + bs]
            loss = crit(m(X[b]), Y[b])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        m.eval()
        with torch.no_grad():
            v = np.nanmean(per_class_metrics(Yva.cpu().numpy(), m(Xva).cpu().numpy())[0])
        if v > best:
            best, bad = v, 0
            state = {k: t.detach().clone() for k, t in m.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    m.load_state_dict(state)
    return m.eval()

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_boot", type=int, default=500)
    ap.add_argument("--seeds", nargs="+", type=int, default=C.SEEDS)
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    R = lambda f: C.wdir("results", f)

    meta, Y = load_meta("nih")
    tr, va, te = (split_idx(meta, s) for s in ["train", "val", "test"])
    yte = Y[te]
    groups = meta["patient"].values[te]
    print("unseen test positives:", dict(zip(C.UNSEEN, yte[:, U].sum(0).tolist())))

    rows, pcs, sens, boots = [], [], [], []
    for enc, info in C.ENCODERS.items():
        tb = C.wdir("text", f"{enc}.npz")
        if not info["vlm"] or not os.path.exists(tb):
            continue
        bank = np.load(tb)
        scale = float(bank["logit_scale"])
        Fx = F.normalize(torch.from_numpy(np.asarray(load_features(enc), dtype=np.float32)), dim=-1).to(dev)
        T = {k: torch.from_numpy(bank[k]).float().to(dev) for k in
             ["pos_single", "neg_single", "pos_ens", "neg_ens", "pos_per_template"]}
        Xte, Xva_ = Fx[te], Fx[va]

        def zs(X):
            cp1, cn1 = X @ T["pos_single"].t(), X @ T["neg_single"].t()
            cpe, cne = X @ T["pos_ens"].t(), X @ T["neg_ens"].t()
            return {"single": scale * cp1, "ensemble": scale * cpe,
                    "posneg_single": torch.logit(softmax_pos(cp1, cn1, scale).clamp(1e-6, 1 - 1e-6)),
                    "posneg_ensemble": torch.logit(softmax_pos(cpe, cne, scale).clamp(1e-6, 1 - 1e-6))}
        zv, zt = zs(Xva_), zs(Xte)
        methods = {m: {"z_val": zv[m], "z_te": zt[m], "rank": zt[m]} for m in zv}

        Xtr = Fx[tr]
        Ytr = torch.from_numpy(Y[tr][:, S].astype(np.float32)).to(dev)
        Yva = torch.from_numpy(Y[va][:, S].astype(np.float32)).to(dev)
        for lk in ["bce", "asl"]:
            emb_va, emb_te, seen_logits = [], [], []
            for seed in a.seeds:
                ad = train_adapter(Xtr, Ytr, Xva_, Yva, T["pos_ens"][S], scale, lk, seed, dev)
                with torch.no_grad():
                    emb_va.append(ad.embed(Xva_))
                    emb_te.append(ad.embed(Xte))
                    seen_logits.append(ad(Xte))
            ev = F.normalize(torch.stack(emb_va).mean(0), dim=-1)
            et = F.normalize(torch.stack(emb_te).mean(0), dim=-1)
            z_val, z_te = scale * ev @ T["pos_ens"].t(), scale * et @ T["pos_ens"].t()
            rank = z_te.clone()
            rank[:, S] = torch.stack(seen_logits).mean(0)
            methods[f"adapter_{lk}"] = {"z_val": z_val, "z_te": z_te, "rank": rank}

        scores = {}
        yva = Y[va]
        for meth, d in methods.items():
            s = d["rank"].float().cpu().numpy()
            ap_u, auc_u = per_class_metrics(yte[:, U], s[:, U])
            ap_s, auc_s = per_class_metrics(yte[:, S], s[:, S])

            zv_np, zt_np = d["z_val"].float().cpu().numpy(), d["z_te"].float().cpu().numpy()
            a_, b_ = fit_global_platt(zv_np[:, S], yva[:, S])
            p_raw = sigmoid(zt_np[:, U])
            p_cal = sigmoid(a_ * zt_np[:, U] + b_)
            rows.append({"encoder": enc, "method": meth, "mAP_unseen": np.nanmean(ap_u),
                         "AUROC_unseen": np.nanmean(auc_u), "mAP_seen": np.nanmean(ap_s),
                         "AUROC_seen": np.nanmean(auc_s),
                         "ECE_unseen_raw": np.nanmean(ece_per_class(yte[:, U], p_raw)),
                         "ECE_unseen_cal": np.nanmean(ece_per_class(yte[:, U], p_cal)),
                         "F1_unseen_cal": np.nanmean(f1_scores(yte[:, U], p_cal, 0.5)),
                         "platt_a": a_, "platt_b": b_})
            for j, c in enumerate(C.UNSEEN):
                pcs.append({"encoder": enc, "method": meth, "class": c, "n_test": int(yte[:, U[j]].sum()),
                            "AP": ap_u[j], "AUROC": auc_u[j]})
            scores[meth] = s

        per_t = T["pos_per_template"]
        for k, tmpl in enumerate(C.TEMPLATES_POS):
            s = (Xte @ per_t[:, k].t()).cpu().numpy()
            ap_u, auc_u = per_class_metrics(yte[:, U], s[:, U])
            sens.append({"encoder": enc, "template": tmpl, "mAP_unseen": np.nanmean(ap_u),
                         "AUROC_unseen": np.nanmean(auc_u)})

        for meth in scores:
            if meth == "single":
                continue
            r = patient_bootstrap(yte[:, U], scores[meth][:, U], groups, a.n_boot,
                                  s_ref=scores["single"][:, U])
            boots.append({"encoder": enc, "method": meth, "vs": "single", **r})
        del Fx
        print(pd.DataFrame([r for r in rows if r["encoder"] == enc]).to_string(index=False))

    if not rows:
        raise SystemExit("no VLM features/prompt banks found; run 03 with clip_b16/biomedclip/chexzero")
    pd.DataFrame(rows).to_csv(R("zeroshot.csv"), index=False)
    pd.DataFrame(pcs).to_csv(R("zeroshot_per_class.csv"), index=False)
    sdf = pd.DataFrame(sens)
    sdf.to_csv(R("prompt_sensitivity.csv"), index=False)
    print(sdf.groupby("encoder")["mAP_unseen"].agg(["mean", "std", "min", "max"]).to_string())
    pd.DataFrame(boots).to_csv(R("zeroshot_bootstrap.csv"), index=False)

if __name__ == "__main__":
    main()
