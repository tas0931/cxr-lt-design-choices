import argparse
import numpy as np
from multiprocessing import Pool
from PIL import Image
import config as C
from common import load_meta

S = C.IMG_SIZE

def load_one(path):
    try:
        im = Image.open(path)
        if im.mode == "I;16" or im.mode == "I":
            a = np.asarray(im, dtype=np.float32)
            a = (a - a.min()) / max(a.max() - a.min(), 1) * 255
            im = Image.fromarray(a.astype(np.uint8))
        im = im.convert("L")
        w, h = im.size
        side = max(w, h)
        canvas = Image.new("L", (side, side), 0)
        canvas.paste(im, ((side - w) // 2, (side - h) // 2))
        return np.asarray(canvas.resize((S, S), Image.BILINEAR), dtype=np.uint8), True
    except Exception as e:
        print(f"FAILED {path}: {e}")
        return np.zeros((S, S), np.uint8), False

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="nih")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()

    meta, _ = load_meta(a.dataset)
    n = len(meta)
    cache = C.wdir(f"images_{a.dataset}_{S}.u8")
    flags = C.wdir(f"images_{a.dataset}_{S}.done.npy")
    mode = "r+" if __import__("os").path.exists(cache) else "w+"
    arr = np.memmap(cache, dtype=np.uint8, mode=mode, shape=(n, S, S))
    done = np.load(flags) if mode == "r+" else np.zeros(n, bool)
    todo = np.where(~done)[0]
    print(f"{len(todo)} of {n} images to process")

    paths = meta["path"].values
    chunk = 2000
    with Pool(a.workers) as pool:
        for start in range(0, len(todo), chunk):
            ids = todo[start:start + chunk]
            for i, (img, ok) in zip(ids, pool.imap(load_one, paths[ids], chunksize=32)):
                arr[i] = img
                done[i] = ok
            arr.flush()
            np.save(flags, done)
            print(f"  {min(start + chunk, len(todo))}/{len(todo)}")
    print(f"done: {done.sum()}/{n} ok -> {cache}")

if __name__ == "__main__":
    main()
