import json
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import average_precision_score, roc_auc_score

import config as C

def load_meta(dataset="nih"):
    meta = pd.read_csv(C.wdir(f"meta_{dataset}.csv"))
    labels = np.load(C.wdir(f"labels_{dataset}.npy"))
    return meta, labels

def split_idx(meta, split):
    return np.where(meta["split"].values == split)[0]

def load_features(encoder, dataset="nih"):
    return np.load(C.wdir("features", f"{dataset}__{encoder}.npy"), mmap_mode="r")

def class_buckets(train_labels, classes):
    counts = train_labels.sum(0)
    out = {c: ("frequent" if n >= C.RARE_MAX else "rare") for c, n in zip(classes, counts)}
    return out, counts

class Head(nn.Module):
    def __init__(self, d_in, n_out, kind="linear", hidden=512, p=0.2):
        super().__init__()
        if kind == "linear":
            self.net = nn.Linear(d_in, n_out)
        elif kind == "mlp":
            self.net = nn.Sequential(nn.Linear(d_in, hidden), nn.GELU(), nn.Dropout(p),
                                     nn.Linear(hidden, n_out))
        else:
            raise ValueError(kind)

    def forward(self, x):
        return self.net(x)

class MultiLabelLoss(nn.Module):

    def __init__(self, kind, pos_counts, n_total, focal_gamma=2.0, asl_gn=4.0, asl_gp=0.0,
                 asl_clip=0.05, la_tau=1.0, wbce_max=100.0):
        super().__init__()
        self.kind = kind
        pos = torch.as_tensor(pos_counts, dtype=torch.float32).clamp(min=1)
        prior = pos / n_total
        self.register_buffer("pos_weight", ((n_total - pos) / pos).clamp(max=wbce_max))
        self.register_buffer("la_offset", la_tau * torch.log(prior / (1 - prior)))
        self.g, self.gn, self.gp, self.clip = focal_gamma, asl_gn, asl_gp, asl_clip

    def forward(self, logits, y):
        k = self.kind
        if k == "bce":
            return F.binary_cross_entropy_with_logits(logits, y)
        if k == "wbce":
            return F.binary_cross_entropy_with_logits(logits, y, pos_weight=self.pos_weight)
        if k == "la":
            return F.binary_cross_entropy_with_logits(logits + self.la_offset, y)
        if k == "focal":
            bce = F.binary_cross_entropy_with_logits(logits, y, reduction="none")
            p_t = torch.exp(-bce)
            return ((1 - p_t) ** self.g * bce).mean()
        if k == "asl":
            p = torch.sigmoid(logits)
            p_neg = (p - self.clip).clamp(min=0) if self.clip > 0 else p
            lp = y * torch.log(p.clamp(min=1e-8)) * (1 - p) ** self.gp
            ln = (1 - y) * torch.log((1 - p_neg).clamp(min=1e-8)) * p_neg ** self.gn
            return -(lp + ln).mean()
        raise ValueError(k)

def _valid(y):
    return 0 < y.sum() < len(y)

def per_class_metrics(y, s):
    ap = np.full(y.shape[1], np.nan)
    auc = np.full(y.shape[1], np.nan)
    for j in range(y.shape[1]):
        if _valid(y[:, j]):
            ap[j] = average_precision_score(y[:, j], s[:, j])
            auc[j] = roc_auc_score(y[:, j], s[:, j])
    return ap, auc

def best_thresholds(y, p):
    th = np.full(y.shape[1], 0.5)
    for j in range(y.shape[1]):
        if not _valid(y[:, j]):
            continue
        order = np.argsort(-p[:, j])
        ys, ps = y[order, j], p[order, j]
        tp = np.cumsum(ys)
        fp = np.cumsum(1 - ys)
        f1 = 2 * tp / (tp + fp + ys.sum() + 1e-12)
        k = int(np.argmax(f1))
        th[j] = ps[k]
    return th

def f1_scores(y, p, th):
    pred = p >= th
    tp = (pred & (y == 1)).sum(0)
    fp = (pred & (y == 0)).sum(0)
    fn = (~pred & (y == 1)).sum(0)
    f1 = 2 * tp / np.maximum(2 * tp + fp + fn, 1)
    f1 = f1.astype(float)
    f1[y.sum(0) == 0] = np.nan
    return f1

def ece_per_class(y, p, n_bins=15):
    out = np.full(y.shape[1], np.nan)
    edges = np.linspace(0, 1, n_bins + 1)
    for j in range(y.shape[1]):
        if not _valid(y[:, j]):
            continue
        b = np.clip(np.digitize(p[:, j], edges[1:-1]), 0, n_bins - 1)
        e = 0.0
        for k in range(n_bins):
            m = b == k
            if m.any():
                e += m.mean() * abs(p[m, j].mean() - y[m, j].mean())
        out[j] = e
    return out

def fit_temperature(logits, y, iters=200):
    z = torch.as_tensor(logits, dtype=torch.float32)
    t = torch.as_tensor(y, dtype=torch.float32)
    log_T = torch.zeros(z.shape[1], requires_grad=True)
    opt = torch.optim.Adam([log_T], lr=0.05)
    for _ in range(iters):
        opt.zero_grad()
        T = log_T.clamp(-3, 3).exp()
        loss = F.binary_cross_entropy_with_logits(z / T, t)
        loss.backward()
        opt.step()
    T = log_T.detach().clamp(-3, 3).exp().numpy()
    T[~np.isfinite(T)] = 1.0
    return T

def fit_platt(logits, y, iters=300):
    z = torch.as_tensor(logits, dtype=torch.float32)
    t = torch.as_tensor(y, dtype=torch.float32)
    mu, sd = z.mean(0), z.std(0) + 1e-6
    zn = (z - mu) / sd
    log_a = torch.zeros(z.shape[1], requires_grad=True)
    b = torch.zeros(z.shape[1], requires_grad=True)
    opt = torch.optim.Adam([log_a, b], lr=0.05)
    for _ in range(iters):
        opt.zero_grad()
        loss = F.binary_cross_entropy_with_logits(log_a.exp() * zn + b, t)
        loss.backward()
        opt.step()
    a = (log_a.detach().exp() / sd).numpy()
    b = (b.detach() - log_a.detach().exp() * mu / sd).numpy()
    return a, b

def sigmoid(z):
    return 1 / (1 + np.exp(-np.clip(z, -30, 30)))

def summarize(y, s, classes, buckets, prefix=""):
    ap, auc = per_class_metrics(y, s)
    out = {f"{prefix}mAP": np.nanmean(ap), f"{prefix}AUROC": np.nanmean(auc)}
    for b in ["frequent", "rare"]:
        idx = [i for i, c in enumerate(classes) if buckets.get(c) == b]
        if idx:
            out[f"{prefix}mAP_{b}"] = np.nanmean(ap[idx])
            out[f"{prefix}AUROC_{b}"] = np.nanmean(auc[idx])
    return out, ap, auc

def _weighted_ap_sorted(y_sorted, w_sorted):
    tp = np.cumsum(w_sorted * y_sorted, axis=0)
    seen = np.cumsum(w_sorted, axis=0)
    pos = tp[-1]
    prec = tp / np.maximum(seen, 1e-12)
    ap = (prec * (w_sorted * y_sorted)).sum(0) / np.maximum(pos, 1e-12)
    ap[pos == 0] = np.nan
    return ap

def patient_bootstrap(y, s, groups, n_boot=1000, seed=0, s_ref=None, subsets=None):
    rng = np.random.default_rng(seed)
    uniq, inv = np.unique(groups, return_inverse=True)
    yf = y.astype(np.float64)
    o = np.argsort(-s, axis=0, kind="stable")
    y_s = np.take_along_axis(yf, o, 0)
    if s_ref is not None:
        o_r = np.argsort(-s_ref, axis=0, kind="stable")
        y_r = np.take_along_axis(yf, o_r, 0)
    subsets = {"": None, **(subsets or {})}
    vals = {k: [] for k in subsets}
    diffs = {k: [] for k in subsets}
    for _ in range(n_boot):
        cnt = np.bincount(rng.integers(0, len(uniq), len(uniq)), minlength=len(uniq))
        w = cnt[inv].astype(np.float64)
        valid = ((w[:, None] * yf).sum(0) > 0) & ((w[:, None] * (1 - yf)).sum(0) > 0)
        ap = _weighted_ap_sorted(y_s, w[o])
        ap[~valid] = np.nan
        if s_ref is not None:
            ap_ref = _weighted_ap_sorted(y_r, w[o_r])
            ap_ref[~valid] = np.nan
        for k, cols in subsets.items():
            sel = slice(None) if cols is None else cols
            a = np.nanmean(ap[sel])
            vals[k].append(a)
            if s_ref is not None:
                diffs[k].append(a - np.nanmean(ap_ref[sel]))
    r = {}
    for k in subsets:
        pre = f"{k}_" if k else ""
        v = np.array(vals[k])
        r.update({f"{pre}mAP_mean": float(v.mean()), f"{pre}mAP_lo": float(np.percentile(v, 2.5)),
                  f"{pre}mAP_hi": float(np.percentile(v, 97.5))})
        if s_ref is not None:
            d = np.array(diffs[k])
            r.update({f"{pre}diff_mean": float(d.mean()), f"{pre}diff_lo": float(np.percentile(d, 2.5)),
                      f"{pre}diff_hi": float(np.percentile(d, 97.5)), f"{pre}p_le_0": float((d <= 0).mean())})
    return r

def save_json(obj, path):
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, default=float)
