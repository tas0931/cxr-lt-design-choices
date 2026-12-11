import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import config as C

R = lambda f: C.wdir("results", f)
FIG = lambda f: C.wdir("paper", f)

SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6"]
MARKERS = ["o", "s", "^", "D", "v", "P", "X"]
INK, MUTED, GRID = "#1f1f1e", "#6b6a63", "#e4e3de"

plt.rcParams.update({"font.size": 8, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
                     "grid.linewidth": 0.6, "axes.axisbelow": True, "legend.frameon": False})

def save(fig, name):
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(FIG(f"{name}.{ext}"), dpi=300)
    plt.close(fig)
    print("wrote", FIG(f"{name}.pdf"))

def latex_table(df, cols, path, fmt="{:.3f}", caption="", label=""):
    lines = ["\\begin{table}[t]", "\\centering", "\\small",
             f"\\caption{{{caption}}}", f"\\label{{{label}}}",
             "\\begin{tabular}{" + "l" * 1 + "c" * (len(cols) - 1) + "}", "\\toprule",
             " & ".join(c.replace("_", "\\_") for c in cols) + " \\\\", "\\midrule"]
    for _, r in df.iterrows():
        cells = [fmt.format(r[c]) if isinstance(r[c], (float, np.floating)) else str(r[c]).replace("_", "\\_")
                 for c in cols]
        lines.append(" & ".join(cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    open(path, "w").write("\n".join(lines))
    print("wrote", path)

def fig_main_effects():
    if not os.path.exists(R("main_effects.csv")):
        return
    eff = pd.read_csv(R("main_effects.csv"))
    metric = "mAP_rare" if "mAP_rare" in eff else "mAP"
    facs = ["encoder", "loss", "head"]
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.4), gridspec_kw={"width_ratios": [6, 5, 2]})
    for ax, fac in zip(axes, facs):
        d = eff[eff.factor == fac].sort_values(metric)
        ax.barh(d["level"], d[metric], color=SERIES[0], height=0.6)
        for y, v in enumerate(d[metric]):
            ax.text(v, y, f" {v:.3f}", va="center", color=INK, fontsize=7)
        ax.set_title(fac, color=INK)
        ax.set_xlim(0, d[metric].max() * 1.3)
        ax.grid(axis="y", visible=False)
    axes[0].set_xlabel(f"{metric} (averaged over other factors and seeds)")
    save(fig, "fig_main_effects")

def fig_ap_vs_frequency():
    if not os.path.exists(R("per_class_best.csv")):
        return
    pc = pd.read_csv(R("per_class_best.csv"))
    fig, ax = plt.subplots(figsize=(4.4, 3.2))
    for k, (cfg, d) in enumerate(pc.groupby("config", sort=False)):
        ax.scatter(d["n_train"], d["AP"], s=18, marker=MARKERS[k % 7], color=SERIES[k % 7],
                   label=cfg.split("__")[0], edgecolors="white", linewidths=0.5)
    ax.set_xscale("log")
    ax.axvline(C.RARE_MAX, color=MUTED, lw=0.8, ls="--")
    ax.set_xlabel("training positives (log scale)")
    ax.set_ylabel("test AP")
    ax.legend(fontsize=6, loc="lower left", bbox_to_anchor=(0, 1.02), ncol=3)
    save(fig, "fig_ap_vs_frequency")

def fig_zeroshot():
    if not os.path.exists(R("zeroshot.csv")):
        return
    z = pd.read_csv(R("zeroshot.csv"))
    encs = list(dict.fromkeys(z["encoder"]))
    meths = list(dict.fromkeys(z["method"]))
    w = 0.8 / len(meths)
    fig, ax = plt.subplots(figsize=(7.0, 2.6))
    for k, m in enumerate(meths):
        d = z[z.method == m].set_index("encoder").reindex(encs)
        x = np.arange(len(encs)) + (k - (len(meths) - 1) / 2) * w
        ax.bar(x, d["mAP_unseen"], width=w * 0.9, color=SERIES[k % 7], label=m)
        for xi, v in zip(x, d["mAP_unseen"]):
            ax.text(xi, v, f"{v:.3f}", ha="center", va="bottom", fontsize=5.5, color=INK)
    ax.set_xticks(np.arange(len(encs)), encs)
    ax.set_ylabel("mAP on 6 unseen findings")
    ax.grid(axis="x", visible=False)
    ax.legend(ncol=6, fontsize=6, loc="lower left", bbox_to_anchor=(0, 1.02))
    save(fig, "fig_zeroshot")

def tables():
    if os.path.exists(R("lt_configs.csv")):
        cfg = pd.read_csv(R("lt_configs.csv"))
        best = cfg.groupby("encoder").head(1)
        cols = ["config", "mAP_mean", "mAP_frequent_mean", "mAP_rare_mean", "AUROC_mean",
                "F1_tuned_mean", "ECE_platt_mean"]
        cols = [c for c in cols if c in best]
        latex_table(best, cols, FIG("tab_best_per_encoder.tex"),
                    caption="Best configuration per encoder (selected on validation mAP); mean over 3 seeds.",
                    label="tab:best")
    if os.path.exists(R("zeroshot.csv")):
        z = pd.read_csv(R("zeroshot.csv"))
        latex_table(z, [c for c in ["encoder", "method", "mAP_unseen", "AUROC_unseen", "ECE_unseen_cal", "F1_unseen_cal", "mAP_seen"] if c in z],
                    FIG("tab_zeroshot.tex"), caption="Zero-shot results on six unseen findings.",
                    label="tab:zs")

if __name__ == "__main__":
    fig_main_effects()
    fig_ap_vs_frequency()
    fig_zeroshot()
    tables()
