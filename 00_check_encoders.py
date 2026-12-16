import argparse
import torch
import config as C
from encoders import build

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--encoders", nargs="+", default=[e for e in C.ENCODERS if e != "chexzero"])
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    x = torch.randint(0, 255, (4, C.IMG_SIZE, C.IMG_SIZE), dtype=torch.uint8, device=dev)
    ok = []
    for name in a.encoders:
        try:
            enc = build(name, dev)
            with torch.no_grad():
                f = enc["img"](x).float()
            msg = f"OK    {name:15s} features {tuple(f.shape)}"
            if enc["text"] is not None:
                t = enc["text"](["chest x-ray showing pleural effusion"])
                msg += f"  text {tuple(t.shape)}  logit_scale {enc['logit_scale']:.1f}"
                assert t.shape[1] == f.shape[1], "image and text dims differ"
            print(msg)
            ok.append(name)
            del enc
        except Exception as e:
            print(f"FAIL  {name:15s} {type(e).__name__}: {e}")
    print("\nusable encoders:", " ".join(ok))

if __name__ == "__main__":
    main()
