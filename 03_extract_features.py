"""Run each frozen encoder once over the cached images and save the embeddings.
For vision-language encoders it also saves the class prompt embeddings.

usage: python 03_extract_features.py --dataset nih --encoders resnet50_in clip_b16 biomedclip ...
Output: features/{dataset}__{encoder}.npy (float16), text/{encoder}.npz
"""
import argparse
import os
import time
import numpy as np
import torch
import torch.nn.functional as F
import config as C
from common import load_meta
from encoders import build


@torch.no_grad()
def text_bank(text_fn):
    single_t = C.TEMPLATES_POS[1]
    single_n = C.TEMPLATES_NEG[1]
    out = {k: [] for k in ["pos_single", "neg_single", "pos_ens", "neg_ens", "pos_per_template"]}
    for c in C.CLASSES:
        syn = C.SYNONYMS[c]
        out["pos_single"].append(text_fn([single_t.format(syn[0])])[0])
        out["neg_single"].append(text_fn([single_n.format(syn[0])])[0])
        per_t = []
        for t in C.TEMPLATES_POS:
            per_t.append(F.normalize(text_fn([t.format(s) for s in syn]).mean(0), dim=-1))
        per_t = torch.stack(per_t)
        out["pos_per_template"].append(per_t)
        out["pos_ens"].append(F.normalize(per_t.mean(0), dim=-1))
        neg = torch.cat([text_fn([t.format(s) for s in syn]) for t in C.TEMPLATES_NEG])
        out["neg_ens"].append(F.normalize(neg.mean(0), dim=-1))
    return {k: torch.stack(v).cpu().numpy() for k, v in out.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="nih")
    ap.add_argument("--encoders", nargs="+", default=[e for e in C.ENCODERS if e != "chexzero"])
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--allow_cpu", action="store_true", help="run without a GPU (very slow)")
    a = ap.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if dev == "cpu" and not a.allow_cpu:
        raise SystemExit("No CUDA GPU visible to PyTorch (torch %s). Reinstall PyTorch with CUDA, "
                         "or pass --allow_cpu to run slowly on the CPU." % torch.__version__)
    meta, _ = load_meta(a.dataset)
    n, S = len(meta), C.IMG_SIZE
    imgs = np.memmap(C.wdir(f"images_{a.dataset}_{S}.u8"), dtype=np.uint8, mode="r", shape=(n, S, S))

    for name in a.encoders:
        out = C.wdir("features", f"{a.dataset}__{name}.npy")
        if os.path.exists(out):
            print(f"skip {name}: {out} exists")
            continue
        print(f"== {name} on {dev}")
        enc = build(name, dev)
        feats, t0 = [], time.time()
        for s in range(0, n, a.batch):
            x = torch.from_numpy(np.array(imgs[s:s + a.batch])).to(dev)   # writable copy
            with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=torch.float16,
                                                         enabled=dev == "cuda"):
                f = enc["img"](x)
            feats.append(f.float().cpu().numpy().astype(np.float16))
            if (s // a.batch) % 50 == 0:
                print(f"  {s}/{n}  {time.time() - t0:.0f}s")
        feats = np.concatenate(feats)
        assert np.isfinite(feats.astype(np.float32)).all(), "non-finite features"
        np.save(out, feats)
        print(f"  saved {feats.shape} -> {out}")

        if enc["text"] is not None and a.dataset == "nih":
            bank = text_bank(enc["text"])
            np.savez(C.wdir("text", f"{name}.npz"), logit_scale=enc["logit_scale"], **bank)
            print(f"  saved prompt bank for {name}")
        del enc
        torch.cuda.empty_cache() if dev == "cuda" else None


if __name__ == "__main__":
    main()
