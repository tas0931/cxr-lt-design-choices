import os
import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Circle
plt.rcParams.update({"font.family": "Carlito", "pdf.fonttype": 42, "savefig.bbox": "standard"})
PINK, ORANGE, BLUE, YELLOW, LAV, GREEN, GREY = "#F9DDE3", "#FCE3C2", "#D3ECF8", "#F1F4C6", "#DCDDF2", "#D5EDD3", "#EFEFEF"
EDGE, INK, NOTE = "#3A3A3A", "#111111", "#6B46C1"
FB, FT, FN = 7.5, 8, 7
W, H = 6.0, 4.50
xL, xR, BW, CW = 1.95, 4.05, 1.56, 1.86
fig = plt.figure(figsize=(W, H * 0.92))
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off")
ARW = dict(arrowstyle="-|>", color=EDGE, lw=0.9, mutation_scale=7, shrinkA=0, shrinkB=0)

def block(xc, y0, h, text, fc, w=BW):
    ax.add_patch(FancyBboxPatch((xc - w / 2, y0), w, h, boxstyle="round,pad=0,rounding_size=0.045", fc=fc, ec=EDGE, lw=0.8, zorder=3))
    ax.text(xc, y0 + h / 2, text, ha="center", va="center", fontsize=FB, color=INK, linespacing=1.15, zorder=4)

def container(xc, y0, y1):
    ax.add_patch(FancyBboxPatch((xc - CW / 2, y0), CW, y1 - y0, boxstyle="round,pad=0,rounding_size=0.09", fc=GREY, ec=EDGE, lw=1.0, zorder=1))

def line(xs, ys):
    ax.plot(xs, ys, color=EDGE, lw=0.9, zorder=2, solid_joinstyle="round")

def arrow(p, q):
    ax.annotate("", xy=q, xytext=p, zorder=2, arrowprops=ARW)

def side(x, y, text, ha, fs=FN, bold=False):
    ax.text(x, y, text, ha=ha, va="center", fontsize=fs, color=INK, linespacing=1.12, zorder=4, fontweight="bold" if bold else "normal")

def note(x, y, text, ha, x_from, x_to):
    ax.text(x, y, text, ha=ha, va="center", fontsize=FN, color=INK, linespacing=1.12, zorder=4,
            bbox=dict(boxstyle="round,pad=0.25,rounding_size=0.12", fc="white", ec=NOTE, lw=0.8, ls=(0, (3, 1.6))))
    ax.plot([x_from, x_to], [y, y], color=NOTE, lw=0.7, ls=(0, (2, 1.5)), zorder=2)

ax.text(xL, 0.17, "Chest radiographs\nNIH-CXR-LT, 20 findings", ha="center", va="center", fontsize=FB, linespacing=1.15)
ax.text(xR, 0.17, "Text prompts\nsingle, ensemble, pos./neg.", ha="center", va="center", fontsize=FB, linespacing=1.15)
arrow((xL, 0.36), (xL, 0.48)); block(xL, 0.48, 0.25, "Letterbox, 224 px", PINK)
side(xL - BW / 2 - 0.08, 0.605, "no augmentation", "right")
arrow((xL, 0.73), (xL, 0.86)); block(xL, 0.86, 0.25, "Frozen image encoder", PINK)
side(xL - BW / 2 - 0.08, 0.985, "ResNet50, DenseNet121,\nDINOv2, CLIP, BiomedCLIP", "right")
arrow((xR, 0.36), (xR, 0.86)); block(xR, 0.86, 0.25, "Frozen text encoder", PINK)
side(xR + BW / 2 + 0.08, 0.985, "CLIP or\nBiomedCLIP", "left")

C0, C1 = 1.33, 2.74
container(xL, C0, C1)
side(xL - CW / 2 - 0.07, 1.56, "Experiment 1\nlong tail\n×3 seeds", "right", fs=FT, bold=True)
arrow((xL, 1.11), (xL, 1.45)); block(xL, 1.45, 0.25, "Standardise features", YELLOW)
arrow((xL, 1.70), (xL, 1.84)); block(xL, 1.84, 0.25, "Head: linear or MLP", BLUE)
arrow((xL, 2.09), (xL, 2.23)); block(xL, 2.23, 0.38, "Loss: BCE, weighted BCE,\nfocal, ASL, logit adjusted", ORANGE)
arrow((xL, 2.61), (xL, 2.90)); block(xL, 2.90, 0.25, "Per class threshold", LAV)
arrow((xL, 3.15), (xL, 3.29)); block(xL, 3.29, 0.25, "Temperature or Platt scaling", GREEN)
side(xL - BW / 2 - 0.08, 3.22, "fitted on\nvalidation only", "right")

container(xR, C0, C1)
side(xR + CW / 2 + 0.07, 1.56, "Experiment 2\nunseen\nfindings", "left", fs=FT, bold=True)
sx = 0.36
block(xR, 1.45, 0.25, "Image text similarity", ORANGE)
line([xL, xL], [1.11, 1.22]); line([xL, xR - sx], [1.22, 1.22]); arrow((xR - sx, 1.22), (xR - sx, 1.45))
ax.add_patch(Circle((xL, 1.22), 0.018, color=EDGE, zorder=3))
arrow((xR, 1.11), (xR, 1.45))
arrow((xR, 1.70), (xR, 1.86)); block(xR, 1.86, 0.36, "Residual adapter\n(14 seen findings only)", BLUE)
sk = xR + CW / 2 - 0.1
line([xR, sk, sk], [1.78, 1.78, 2.40]); arrow((sk, 2.40), (xR + 0.055, 2.40))
arrow((xR, 2.22), (xR, 2.345))
ax.add_patch(Circle((xR, 2.40), 0.055, fc="white", ec=EDGE, lw=0.9, zorder=3))
ax.text(xR, 2.40, "+", ha="center", va="center", fontsize=FB, zorder=4)
arrow((xR, 2.455), (xR, 3.29)); block(xR, 3.29, 0.25, "Global Platt, label free", GREEN)
side(xR + BW / 2 + 0.08, 3.415, "no unseen\nlabel used", "left")

side(xL + 0.06, 3.66, "20 findings", "left"); side(xR + 0.06, 3.66, "6 unseen findings", "left")
arrow((xL, 3.54), (xL, 3.78)); arrow((xR, 3.54), (xR, 3.78))
EW = (xR - xL) + CW
block((xL + xR) / 2, 3.78, 0.40, "Evaluation on the test split (used once): mAP, AUROC, F1, ECE, frequent versus rare\n"
      "patient level paired bootstrap, 95% CI against DenseNet121, linear head, BCE", LAV, w=EW)
arrow(((xL + xR) / 2, 4.18), ((xL + xR) / 2, 4.28))
ax.text((xL + xR) / 2, 4.37, "Mean metrics with 95% CI, by encoder, head, loss and prompt", ha="center", va="center", fontsize=FB)

note(0.06, 2.42, "+ LDAM-DRW and\n   DB losses", "left", 0.93, xL - BW / 2)
note(0.06, 1.965, "+ linear heads to\n   convergence", "left", 0.93, xL - BW / 2)
note(5.94, 2.06, "leakage ablation:\nwithout Emphysema\nand Pneumothorax", "right", sk + 0.01, 5.05)
note(5.94, 3.98, "external test:\nIU X-ray,\n17 findings", "right", (xL + xR) / 2 + EW / 2, 5.07)
os.makedirs("figures", exist_ok=True)
fig.savefig("figures/fig_design.pdf")
