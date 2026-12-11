import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import config as C

R = lambda f: C.wdir("results", f)
OUT = C.wdir("paper_final")
os.makedirs(OUT, exist_ok=True)

SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6"]
MARK = ["o", "s", "^", "D", "v", "P", "X"]
INK, MUTED, GRID = "#1f1f1e", "#6b6a63", "#e4e3de"
ENC_NAME = {"dinov2_b": "DINOv2-B", "biomedclip": "BiomedCLIP", "densenet121_in": "DenseNet121 (IN)",
            "resnet50_in": "ResNet50 (IN)", "clip_b16": "CLIP ViT-B/16"}
ENC_ORDER = ["dinov2_b", "biomedclip", "densenet121_in", "resnet50_in", "clip_b16"]
LOSS_NAME = {"bce": "BCE", "focal": "Focal", "asl": "ASL", "wbce": "Weighted BCE", "la": "Logit adjusted"}
LOSS_ORDER = ["bce", "focal", "asl", "wbce", "la"]
METH_NAME = {"single": "Single prompt", "ensemble": "Prompt ensemble", "posneg_single": "Pos./neg. single",
             "posneg_ensemble": "Pos./neg. ensemble", "adapter_bce": "Adapter, BCE", "adapter_asl": "Adapter, ASL"}

plt.rcParams.update({"font.size": 8, "font.family": "DejaVu Sans", "axes.edgecolor": MUTED,
                     "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
                     "legend.frameon": False, "axes.titlesize": 9, "axes.titleweight": "bold", "pdf.fonttype": 42, "ps.fonttype": 42})

def save(fig, name):
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, name + ".pdf"))
    fig.savefig(os.path.join(OUT, name + ".png"), dpi=300)
    plt.close(fig)
    print("figure", name)

def tex(df, name, caption, label, fmt="{:.3f}"):
    cols = list(df.columns)
    lines = ["\\begin{table}[t]", "\\centering", "\\small", f"\\caption{{{caption}}}", f"\\label{{{label}}}",
             "\\begin{tabular}{" + "l" + "c" * (len(cols) - 1) + "}", "\\toprule",
             " & ".join(str(c).replace("_", " ").replace("%", "\\%") for c in cols) + " \\\\", "\\midrule"]
    for _, r in df.iterrows():
        cells = []
        for c in cols:
            v = r[c]
            cells.append(fmt.format(v) if isinstance(v, (float, np.floating)) else str(v).replace("_", "\\_").replace("%", "\\%"))
        lines.append(" & ".join(cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    open(os.path.join(OUT, name + ".tex"), "w").write("\n".join(lines))
    df.to_csv(os.path.join(OUT, name + ".csv"), index=False)
    print("table ", name)

ci = lambda m, lo, hi: f"{m:+.3f} [{lo:+.3f}, {hi:+.3f}]"

runs = pd.read_csv(R("lt_runs.csv"))
cfg = pd.read_csv(R("lt_configs.csv"))
eff = pd.read_csv(R("main_effects.csv"))
boot = pd.read_csv(R("bootstrap_vs_baseline.csv"))
pcb = pd.read_csv(R("per_class_best.csv"))
sub = pd.read_csv(R("subgroups.csv"))
zs = pd.read_csv(R("zeroshot.csv"))
zpc = pd.read_csv(R("zeroshot_per_class.csv"))
zb = pd.read_csv(R("zeroshot_bootstrap.csv"))
cs = pd.read_csv(C.wdir("class_stats.csv"))

fig, ax = plt.subplots(figsize=(6.5, 2.6))
d = cs.sort_values("n_train", ascending=False)
col = [SERIES[1] if g == "rare" else SERIES[0] for g in d["group"]]
ax.bar(range(len(d)), d["n_train"], color=col, width=0.75)
ax.set_yscale("log")
ax.set_xticks(range(len(d)), d["class"], rotation=55, ha="right", fontsize=7)
for i, (n, u) in enumerate(zip(d["n_train"], d["unseen_in_task2"])):
    ax.text(i, n * 1.15, f"{n:,}", ha="center", fontsize=5.5, color=INK)
    if u:
        ax.text(i, 30, "*", ha="center", fontsize=10, color=INK)
ax.set_ylabel("training positives (log)")
ax.set_ylim(20, 2e5)
ax.grid(axis="x", visible=False)
from matplotlib.patches import Patch
ax.legend(handles=[Patch(color=SERIES[0], label="frequent (≥1000)"), Patch(color=SERIES[1], label="rare (<1000)")],
          loc="upper right", fontsize=7, title="* held out in Experiment 2", title_fontsize=6.5)
save(fig, "fig1_dataset_long_tail")

fig, axes = plt.subplots(2, 3, figsize=(6.5, 3.8), gridspec_kw={"width_ratios": [5, 5, 2]})
for row, (metric, lab) in enumerate([("mAP", "mAP, all 20 classes"), ("mAP_rare", "mAP, 7 rare classes")]):
    for ax, fac, order, names in [(axes[row, 0], "encoder", ENC_ORDER, ENC_NAME),
                                  (axes[row, 1], "loss", LOSS_ORDER, LOSS_NAME),
                                  (axes[row, 2], "head", ["linear", "mlp"], {"linear": "Linear", "mlp": "MLP"})]:
        e = eff[eff.factor == fac].set_index("level").reindex(order)
        y = np.arange(len(order))[::-1]
        ax.barh(y, e[metric], color=SERIES[0] if row == 0 else SERIES[1], height=0.62)
        ax.set_yticks(y, [names[o] for o in order], fontsize=7)
        for yi, v in zip(y, e[metric]):
            ax.text(v, yi, f" {v:.3f}", va="center", fontsize=6.5, color=INK)
        ax.set_xlim(0, e[metric].max() * 1.32)
        ax.grid(axis="y", visible=False)
        if row == 0:
            ax.set_title(fac.capitalize())
        if fac == "encoder":
            ax.set_xlabel(lab, fontsize=7)
save(fig, "fig2_main_effects")

b = boot.copy()
b["label"] = b["config"].map(lambda c: f"{ENC_NAME[c.split('__')[0]]} + {c.split('__')[1].upper()} + {LOSS_NAME[c.split('__')[2]]}")
b = b.sort_values("diff_mean")
fig, axes = plt.subplots(1, 2, figsize=(6.5, 2.9), sharey=True)
for ax, pre, ttl, c in [(axes[0], "", "All 20 classes", SERIES[0]), (axes[1], "rare_", "7 rare classes", SERIES[1])]:
    y = np.arange(len(b))
    m, lo, hi = b[pre + "diff_mean"], b[pre + "diff_lo"], b[pre + "diff_hi"]
    ax.errorbar(m, y, xerr=[m - lo, hi - m], fmt="o", color=c, ecolor=c, elinewidth=1.2, capsize=2, ms=4)
    ax.axvline(0, color=MUTED, lw=0.8, ls="--")
    ax.set_title(ttl)
    ax.set_xlabel("ΔmAP vs baseline (95% CI)", fontsize=7)
    ax.grid(axis="y", visible=False)
axes[0].set_yticks(y, b["label"], fontsize=6.8)
save(fig, "fig3_bootstrap_forest")

e = eff[eff.factor == "loss"].set_index("level").reindex(LOSS_ORDER)
fig, axes = plt.subplots(1, 2, figsize=(6.5, 2.6))
x = np.arange(len(LOSS_ORDER))
for k, (colname, lab) in enumerate([("F1_at_0.5", "threshold 0.5"), ("F1_tuned", "per class tuned threshold")]):
    axes[0].bar(x + (k - 0.5) * 0.38, e[colname], width=0.36, color=SERIES[k], label=lab)
axes[0].set_xticks(x, [LOSS_NAME[l] for l in LOSS_ORDER], rotation=20, fontsize=7)
axes[0].set_ylabel("macro F1")
axes[0].set_title("Threshold tuning closes the loss gap")
axes[0].set_ylim(0, 0.3)
axes[0].legend(fontsize=6.5, loc="upper left", ncol=2)
for k, (colname, lab) in enumerate([("ECE_raw", "uncalibrated"), ("ECE_ts", "temperature scaling"),
                                    ("ECE_platt", "per class Platt")]):
    axes[1].bar(x + (k - 1) * 0.27, e[colname], width=0.25, color=[SERIES[1], SERIES[3], SERIES[2]][k], label=lab)
axes[1].set_xticks(x, [LOSS_NAME[l] for l in LOSS_ORDER], rotation=20, fontsize=7)
axes[1].set_ylabel("ECE (lower is better)")
axes[1].set_title("Platt scaling repairs rebalanced losses")
axes[1].legend(fontsize=6.5, loc="upper left")
for ax in axes:
    ax.grid(axis="x", visible=False)
save(fig, "fig4_threshold_calibration")

best = cfg.sort_values("val_mAP_mean", ascending=False).groupby("encoder").head(1)
order_cls = cs.sort_values("n_train", ascending=False)["class"].tolist()
hm = pcb.pivot_table(index="class", columns="config", values="AP").reindex(order_cls)
hm.columns = [c.split("__")[0] for c in hm.columns]
hm = hm[[e for e in ENC_ORDER if e in hm.columns]]
fig, ax = plt.subplots(figsize=(4.6, 5.0))
im = ax.imshow(hm.values, cmap="Blues", aspect="auto", vmin=0, vmax=hm.values.max())
ax.set_xticks(range(hm.shape[1]), [ENC_NAME[c] for c in hm.columns], rotation=30, ha="right", fontsize=7)
ax.set_yticks(range(hm.shape[0]), [f"{c} ({n:,})" for c, n in zip(hm.index, cs.set_index('class').loc[hm.index, 'n_train'])], fontsize=6.5)
for i in range(hm.shape[0]):
    for j in range(hm.shape[1]):
        v = hm.values[i, j]
        ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=5.8, color="white" if v > 0.35 else INK)
ax.axhline(12.5, color=SERIES[1], lw=1.4)
ax.grid(False)
fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02).set_label("test AP", fontsize=7)
save(fig, "fig5_per_class_ap_heatmap")

meths = ["single", "ensemble", "posneg_ensemble", "adapter_bce"]
z = zpc[(zpc.encoder == "biomedclip") & (zpc.method.isin(meths))]
p = z.pivot_table(index="class", columns="method", values="AUROC")[meths]
p = p.sort_values("single")
fig, ax = plt.subplots(figsize=(6.5, 2.7))
y = np.arange(len(p))
for k, m in enumerate(meths):
    ax.scatter(p[m], y, s=28, marker=MARK[k], color=SERIES[k], label=METH_NAME[m], zorder=3)
for i, (a, b2) in enumerate(zip(p["single"], p["adapter_bce"])):
    ax.annotate("", xy=(b2, i), xytext=(a, i), arrowprops=dict(arrowstyle="->", color=MUTED, lw=0.8))
ax.axvline(0.5, color=MUTED, lw=0.8, ls="--")
ax.text(0.505, -0.45, "chance", fontsize=6.5, color=MUTED)
ntest = z.drop_duplicates("class").set_index("class")["n_test"]
ax.set_yticks(y, [f"{c} (n={ntest[c]})" for c in p.index], fontsize=7)
ax.set_xlabel("AUROC on held out finding (BiomedCLIP)")
ax.grid(axis="y", visible=False)
ax.legend(fontsize=6.5, loc="center left", bbox_to_anchor=(1.01, 0.5), ncol=1)
save(fig, "fig6_zeroshot_per_class")

groups = ["sex=M", "sex=F", "age<40", "age40-60", "age>60", "view=PA", "view=AP"]
glab = ["Male", "Female", "Age <40", "Age 40–60", "Age >60", "PA view", "AP view"]
fig, ax = plt.subplots(figsize=(6.5, 2.5))
w = 0.13
for k, enc in enumerate(ENC_ORDER):
    s_ = sub[sub.config.str.startswith(enc + "__")].set_index("subgroup").reindex(groups)
    ax.scatter(np.arange(len(groups)) + (k - 2) * w, s_["AUROC"], s=26, marker=MARK[k], color=SERIES[k],
               label=ENC_NAME[enc], zorder=3)
for x0 in [1.5, 4.5]:
    ax.axvline(x0, color=GRID, lw=1)
ax.set_xticks(range(len(groups)), glab, fontsize=7)
ax.set_ylabel("macro AUROC")
ax.grid(axis="x", visible=False)
ax.legend(fontsize=6.5, ncol=5, loc="lower left", bbox_to_anchor=(0, 1.0))
save(fig, "fig7_subgroups")

t1 = cs.rename(columns={"class": "Finding", "group": "Group", "unseen_in_task2": "Unseen (Experiment 2)",
                        "n_train": "Train", "n_val": "Val", "n_test": "Test"})
t1["Unseen (Experiment 2)"] = t1["Unseen (Experiment 2)"].map({True: "yes", False: ""})
tex(t1, "tab1_dataset", "NIH-CXR-LT positives per split. Rare: fewer than 1000 training positives.", "tab:data", "{:.0f}")

rows = []
for fac, order, names in [("encoder", ENC_ORDER, ENC_NAME), ("head", ["linear", "mlp"], {"linear": "Linear", "mlp": "MLP"}),
                          ("loss", LOSS_ORDER, LOSS_NAME)]:
    e = eff[eff.factor == fac].set_index("level").reindex(order)
    for o in order:
        r = e.loc[o]
        rows.append({"Factor": fac.capitalize(), "Level": names[o], "mAP": r["mAP"], "mAP rare": r["mAP_rare"],
                     "AUROC": r["AUROC"], "AUROC rare": r["AUROC_rare"]})
tex(pd.DataFrame(rows), "tab2_main_effects", "Main effect of each factor, averaged over all other factors and 3 seeds.", "tab:effects")

bt = boot.sort_values("diff_mean", ascending=False)
tex(pd.DataFrame({"Configuration": bt["config"].map(lambda c: f"{ENC_NAME[c.split('__')[0]]} + {c.split('__')[1].upper()} + {LOSS_NAME[c.split('__')[2]]}"),
                  "mAP": bt["mAP_mean"], "Delta mAP [95% CI]": [ci(*v) for v in bt[["diff_mean", "diff_lo", "diff_hi"]].values],
                  "Delta mAP rare [95% CI]": [ci(*v) for v in bt[["rare_diff_mean", "rare_diff_lo", "rare_diff_hi"]].values]}),
    "tab3_bootstrap", "Paired patient-level bootstrap (1000 resamples) against DenseNet121 (ImageNet) + linear + BCE.", "tab:boot")

e = eff[eff.factor == "loss"].set_index("level").reindex(LOSS_ORDER)
tex(pd.DataFrame({"Loss": [LOSS_NAME[l] for l in LOSS_ORDER], "F1 @0.5": e["F1_at_0.5"].values,
                  "F1 tuned": e["F1_tuned"].values, "ECE raw": e["ECE_raw"].values,
                  "ECE temperature": e["ECE_ts"].values, "ECE Platt": e["ECE_platt"].values}),
    "tab4_threshold_calibration", "Thresholding and calibration by loss (averaged over encoders, heads and seeds).", "tab:calib")

zt = zs.copy()
zt = zt[zt.method.isin(METH_NAME)]
zb_map = {(r.encoder, r.method): ci(r.diff_mean, r.diff_lo, r.diff_hi) for r in zb.itertuples()}
tex(pd.DataFrame({"Encoder": zt["encoder"].map(ENC_NAME), "Method": zt["method"].map(METH_NAME),
                  "AUROC unseen": zt["AUROC_unseen"], "mAP unseen": zt["mAP_unseen"],
                  "Delta mAP vs single [95% CI]": [zb_map.get((e_, m_), "--") for e_, m_ in zip(zt.encoder, zt.method)],
                  "AUROC seen": zt["AUROC_seen"]}),
    "tab5_zeroshot", "Zero-shot recognition of six findings never used for training.", "tab:zs")

st = sub[sub.subgroup.isin(groups)].copy()
st["Encoder"] = st["config"].map(lambda c: ENC_NAME[c.split("__")[0]])
sp = st.pivot_table(index="Encoder", columns="subgroup", values="AUROC")[groups].reindex([ENC_NAME[e] for e in ENC_ORDER])
sp.columns = glab
tex(sp.reset_index(), "tab6_subgroups", "Macro AUROC by subgroup for the best configuration of each encoder.", "tab:sub")

ap = hm.copy()
ap.columns = [ENC_NAME[c] for c in ap.columns]
ap.insert(0, "Train n", cs.set_index("class").loc[ap.index, "n_train"].values)
tex(ap.reset_index().rename(columns={"class": "Finding"}), "tab7_per_class_ap",
    "Per-class test AP for the best configuration of each encoder (appendix).", "tab:perclass")
print("done ->", OUT)
