"""Task 1 (long-tailed, all 20 classes): full factorial grid on cached features.
encoder x head x loss x seed. Each run trains a small head with early stopping on
validation macro mAP and saves val/test logits plus the head weights.

usage: python 04_train_probes.py                       # full grid from config
       python 04_train_probes.py --encoders clip_b16 --losses bce asl --seeds 0
"""
import argparse
import itertools
import os
import time
import numpy as np
import torch
import config as C
from common import Head, MultiLabelLoss, load_features, load_meta, per_class_metrics, split_idx


def train_one(Xtr, Ytr, Xva, Yva, head_kind, loss_kind, seed, dev, epochs=50, patience=6,
              bs=1024, lr=1e-3, wd=1e-4):
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = Head(Xtr.shape[1], Ytr.shape[1], head_kind).to(dev)
    crit = MultiLabelLoss(loss_kind, Ytr.sum(0).cpu().numpy(), len(Ytr)).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    g = torch.Generator(device="cpu").manual_seed(seed)
    best, best_state, best_ep, bad = -1, None, 0, 0
    yva = Yva.cpu().numpy()
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(len(Xtr), generator=g).to(dev)
        for s in range(0, len(perm), bs):
            b = perm[s:s + bs]
            loss = crit(model(Xtr[b]), Ytr[b])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        sched.step()
        model.eval()
        with torch.no_grad():
            zva = model(Xva).cpu().numpy()
        m = np.nanmean(per_class_metrics(yva, zva)[0])
        if m > best:
            best, best_ep, bad = m, ep, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best_state)
    return model.eval(), best, best_ep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--encoders", nargs="+", default=None)
    ap.add_argument("--heads", nargs="+", default=C.HEADS)
    ap.add_argument("--losses", nargs="+", default=C.LOSSES)
    ap.add_argument("--seeds", nargs="+", type=int, default=C.SEEDS)
    a = ap.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    meta, Y = load_meta("nih")
    tr, va, te = (split_idx(meta, s) for s in ["train", "val", "test"])
    encs = a.encoders or [e for e in C.ENCODERS
                          if os.path.exists(C.wdir("features", f"nih__{e}.npy"))]
    print("encoders:", encs)

    for enc in encs:
        F = np.asarray(load_features(enc), dtype=np.float32)
        mu, sd = F[tr].mean(0), F[tr].std(0) + 1e-6
        F = (F - mu) / sd
        T = lambda idx: torch.from_numpy(F[idx]).to(dev)
        L = lambda idx: torch.from_numpy(Y[idx].astype(np.float32)).to(dev)
        Xtr, Xva, Xte, Ytr, Yva = T(tr), T(va), T(te), L(tr), L(va)
        for head, loss, seed in itertools.product(a.heads, a.losses, a.seeds):
            tag = f"{enc}__{head}__{loss}__s{seed}"
            out = C.wdir("runs", "lt", f"{tag}.npz")
            if os.path.exists(out):
                continue
            t0 = time.time()
            model, vmap, ep = train_one(Xtr, Ytr, Xva, Yva, head, loss, seed, dev)
            with torch.no_grad():
                zva, zte = model(Xva).cpu().numpy(), model(Xte).cpu().numpy()
            np.savez(out, val_logits=zva, test_logits=zte, val_mAP=vmap, best_epoch=ep)
            torch.save({"state": model.state_dict(), "mu": mu, "sd": sd, "head": head,
                        "d_in": F.shape[1], "n_out": Y.shape[1]}, out.replace(".npz", ".pt"))
            print(f"{tag}: val mAP {vmap:.4f} (epoch {ep})  {time.time() - t0:.0f}s")
        del F, Xtr, Xva, Xte
        torch.cuda.empty_cache() if dev == "cuda" else None


if __name__ == "__main__":
    main()
