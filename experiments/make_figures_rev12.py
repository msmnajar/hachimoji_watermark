"""Figures for the revision-12 manuscript, drawn only from released result files.

Usage: python make_figures_rev12.py '<JSON map of input paths>' <output folder>
(set FIG_FONT_DIR to a folder with Linux Libertine .ttf files to match the paper's font)
Inputs (paths given on the command line as a JSON map):
  summary  - results_rev7/summary_expanded.json      (100-patient robustness, Table 1)
  n2026    - results_2026/tables/numbers_2026.json    (eight 2026 collections)
  long     - results_v10/verified/final_results_long.json (decision rules, Table 2)
  overlap  - results_v10/verified/exploratory_fa_overlap.json
  t12      - results_v12/T_results_v12.json           (certified rule)
Every plotted value is printed to values.txt for checking against the paper.
"""
import json
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import os
from matplotlib import font_manager
_FONTS = os.environ.get("FIG_FONT_DIR", "")      # optional folder with Linux Libertine TrueType files
for _f in ("LinLibertine_R.ttf", "LinLibertine_RB.ttf", "LinLibertine_RI.ttf"):
    if _FONTS and os.path.exists(os.path.join(_FONTS, _f)):
        font_manager.fontManager.addfont(os.path.join(_FONTS, _f))

P = json.loads(sys.argv[1]); OUT = sys.argv[2]
LOG = open(f"{OUT}/values.txt", "w")

plt.rcParams.update({
    "font.family": ["Linux Libertine O", "DejaVu Serif"], "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8,
    "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7.5, "axes.spines.top": False,
    "axes.spines.right": False, "axes.edgecolor": "#666666", "axes.linewidth": 0.6, "xtick.color": "#444444",
    "ytick.color": "#444444", "grid.color": "#e6e6e6", "grid.linewidth": 0.6, "pdf.fonttype": 42,
    "savefig.bbox": "tight", "savefig.pad_inches": 0.02})
TEXT2 = "#666666"
C = {"prop": "#257de0", "hc": "#f47230", "vgg": "#00b894", "focal": "#f2a600"}   # validated slots 1-4
MK = {"prop": "o", "hc": "s", "vgg": "^", "focal": "D"}
NAME = {"prop": "Proposed (AIF-Net)", "hc": "DWT–DCT–SVD", "vgg": "VGG19 + LBP", "focal": "FocalNet-T"}
COLL = [("brats100", "BraTS"), ("nih100", "NIH"), ("isic100", "ISIC")]


def log(*a):
    print(*a, file=LOG)


S = json.load(open(P["summary"]))

# ---------------------------------------------------------------- Figure: per-patient robustness
fig, axs = plt.subplots(1, 3, figsize=(6.3, 2.3), sharey=True)
keys = [("hc", "hc_sel"), ("vgg", "vgg_sel"), ("focal", "focal_sel"), ("prop", "prop")]
log("FIG per-patient mean NC over 24 operations (100 patients), with reliable-bit selection")
for ax, (sk, sn) in zip(axs, COLL):
    data = [np.array(S[f"{k}|{sk}"]["per_image24"]) for _, k in keys]
    bp = ax.boxplot(data, widths=0.55, patch_artist=True, showfliers=False, medianprops=dict(color="#191919", lw=1))
    for patch, (c, _) in zip(bp["boxes"], keys):
        patch.set(facecolor=C[c], alpha=0.35, edgecolor=C[c], lw=0.8)
    for w in bp["whiskers"] + bp["caps"]:
        w.set(color="#888888", lw=0.7)
    rng = np.random.default_rng(0)
    for i, (d, (c, k)) in enumerate(zip(data, keys)):
        ax.scatter(i + 1 + rng.uniform(-0.18, 0.18, len(d)), d, s=6, color=C[c], marker=MK[c], lw=0, alpha=0.8, zorder=3)
        log(f"  {sn:5s} {k:10s} n={len(d)} mean={d.mean():.4f} (table mean24 {S[f'{k}|{sk}']['mean24']}) min={d.min():.4f}")
    ax.set_title(sn); ax.set_xticks([]); ax.spines["bottom"].set_visible(False)
    ax.yaxis.grid(True); ax.set_axisbelow(True)
axs[0].set_ylabel("Mean NC over 24 operations\n(one point per patient)")
hs = [plt.Line2D([], [], marker=MK[c], ls="", color=C[c], label=NAME[c] + (" with selection" if c != "prop" else "")) for c, _ in keys]
fig.legend(handles=hs, loc="upper center", bbox_to_anchor=(0.5, 1.13), ncol=4, frameon=False, handletextpad=0.2)
fig.savefig(f"{OUT}/Fig_perpatient.pdf"); plt.close(fig)

# ---------------------------------------------------------------- Figure: effect of reliable-bit selection
fig, axs = plt.subplots(1, 3, figsize=(6.3, 2.2), sharey=True)
ext = [("hc", "hc_all", "hc_sel"), ("vgg", "vgg_all", "vgg_sel"), ("focal", "focal_all", "focal_sel"), ("prop", "tta_all", "prop")]
log("FIG mean NC all bits -> with selection")
for ax, (sk, sn) in zip(axs, COLL):
    for j, (c, ka, kb) in enumerate(ext):
        a, b = S[f"{ka}|{sk}"]["mean24"], S[f"{kb}|{sk}"]["mean24"]
        ax.annotate("", xy=(j, b), xytext=(j, a), arrowprops=dict(arrowstyle="-|>", color=C[c], lw=1.4, shrinkA=0, shrinkB=0))
        ax.scatter([j], [a], s=22, facecolor="white", edgecolor=C[c], marker=MK[c], lw=1.2, zorder=3)
        ax.scatter([j], [b], s=26, color=C[c], marker=MK[c], lw=0, zorder=3)
        ax.text(j, max(a, b) + 0.006, f"+{b - a:.3f}", fontsize=6.8, color="#191919", ha="center", va="bottom")
        log(f"  {sn:5s} {c:6s} all={a:.4f} sel={b:.4f} gain={b - a:.4f}")
    ax.set_title(sn, pad=10); ax.set_xticks([]); ax.spines["bottom"].set_visible(False)
    ax.set_xlim(-0.5, 3.5); ax.set_ylim(0.83, 1.012); ax.yaxis.grid(True); ax.set_axisbelow(True)
axs[0].set_ylabel("Mean NC over 24 operations")
hs = [plt.Line2D([], [], marker=MK[c], ls="", color=C[c], label=("AIF-Net + TTA (proposed)" if c == "prop" else NAME[c])) for c, _, _ in ext]
hs += [plt.Line2D([], [], marker="o", ls="", mfc="white", mec="#191919", label="all bits"),
       plt.Line2D([], [], marker="o", ls="", color="#191919", label="with selection")]
fig.legend(handles=hs, loc="upper center", bbox_to_anchor=(0.5, 1.15), ncol=6, frameon=False, handletextpad=0.2, columnspacing=0.9)
fig.savefig(f"{OUT}/Fig_selection.pdf"); plt.close(fig)

# ---------------------------------------------------------------- Figure: 2026 collections
N = json.load(open(P["n2026"]))
cols = [("BrainTumorMRI_Nickparvar", "Brain tumor MRI"), ("CT_Kidney", "Kidney CT"), ("BrainMRI_Navoneel", "Brain MRI"),
        ("TCGA_LGG_Buda", "Lower-grade glioma"), ("MIAS", "Mammograms"), ("BoneBreak", "Bone radiographs"),
        ("RetinaFundus", "Retinal fundus"), ("COVID_CXR_Cohen", "COVID-19 radiographs")]
src = [("hc", "handcrafted_rel_q0.7"), ("vgg", "vgg19_lbp_q0.7"), ("focal", "focalnet_q0.7"), ("prop", "learned_v4_q0.7")]
fig, ax = plt.subplots(figsize=(6.3, 2.5))
y = np.arange(len(cols))[::-1]
log("FIG 2026 collections mean NC (selection for all extractors)")
for c, k in src:
    v = [N[k][cc]["m24"] for cc, _ in cols]
    ax.scatter(v, y, s=26, color=C[c], marker=MK[c], lw=0, label=NAME[c] + (" with selection" if c != "prop" else ""), zorder=3)
    log(f"  {k:22s} " + " ".join(f"{x:.4f}" for x in v) + f"  range {min(v):.3f}-{max(v):.3f} mean {np.mean(v):.3f}")
for yy, (cc, _) in zip(y, cols):
    vals = [N[k][cc]["m24"] for _, k in src]
    ax.plot([min(vals), max(vals)], [yy, yy], color="#d0d0d0", lw=1, zorder=1)
ax.set_yticks(y); ax.set_yticklabels([n for _, n in cols]); ax.set_xlabel("Mean NC over 24 operations (20 images per collection)")
ax.xaxis.grid(True); ax.set_axisbelow(True)
ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.18), ncol=4, frameon=False, handletextpad=0.2, columnspacing=1.0)
fig.savefig(f"{OUT}/Fig_2026.pdf"); plt.close(fig)

# ---------------------------------------------------------------- Figure: decision trade-off (OP-A, T = 32)
L = json.load(open(P["long"]))
fam = [("Hachimoji", "Hachimoji (proposed)", "prop"), ("DNA4", "Four-letter DNA", "hc"), ("BCH", "Binary BCH", "vgg")]
fig, axs = plt.subplots(1, 3, figsize=(6.3, 2.3), sharey=True)
log("FIG decision OP-A T32: FA/M vs genuine acceptance per seed")
for ax, (m, mn) in zip(axs, [("brats", "BraTS"), ("nih", "NIH"), ("isic", "ISIC")]):
    for f, fn, c in fam:
        r = [x for x in L if x["fam"] == f and x["T"] == "T32" and x["op"] == "OP-A" and x["mod"] == m and x.get("gar") is not None]
        xs = [x["FA"] / x["M"] for x in r]; ys = [100 * x["gar"] for x in r]
        ax.scatter(xs, ys, s=28, color=C[c], marker=MK[c], lw=0, label=fn, zorder=3)
        for x in r:
            log(f"  {mn:5s} {f:9s} seed {x['seed']} FA={x['FA']} M={x['M']} FA/M={x['FA']/x['M']:.3e} GA={100*x['gar']:.1f}")
    ax.axvline(8 / 89700, color=TEXT2, lw=0.8, ls="--", zorder=1)
    ax.set_xscale("log"); ax.set_title(mn); ax.set_xlim(5e-6, 4e-4)
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.grid(True, which="major"); ax.set_axisbelow(True)
axs[0].text(8 / 89700 * 0.92, 77.6, "calibration\nbudget", fontsize=6.5, color=TEXT2, va="bottom", ha="right")
fig.supxlabel("Observed false acceptances per ordered pair (log scale)", fontsize=8, y=-0.04)
axs[0].set_ylabel("Genuine acceptance (%)")
axs[1].legend(loc="upper center", bbox_to_anchor=(0.5, 1.28), ncol=3, frameon=False, handletextpad=0.2)
fig.savefig(f"{OUT}/Fig_decision.pdf"); plt.close(fig)

# ---------------------------------------------------------------- Figure: overlap of colliding pairs across models
O = json.load(open(P["overlap"]))
fig, ax = plt.subplots(figsize=(6.3, 1.45))
seq = ["#b7d3f6", "#5e9ee8", "#1a5aa6"]          # one hue, light -> dark (number of models)
names = [("brats", "BraTS"), ("nih", "NIH"), ("isic", "ISIC")]
log("FIG distinct colliding pairs by number of models (Hachimoji, OP-A, T32)")
for i, (k, n) in enumerate(names[::-1]):
    u, a2, a3 = O[k]["union_over_seeds"], O[k]["in_at_least_2_seeds"], O[k]["in_all_3_seeds"]
    parts = [u - a2, a2 - a3, a3]
    left = 0
    for j, p in enumerate(parts):
        ax.barh(i, p, left=left, color=seq[j], edgecolor="white", lw=1.5, height=0.6,
                label=["one model only", "two models", "all three models"][j] if i == 0 else None)
        left += p
    ax.text(u + 4, i, f"{u} pairs: {parts[0]} / {parts[1]} / {parts[2]}", va="center", fontsize=7, color="#191919")
    log(f"  {n:5s} union={u} one={parts[0]} two={parts[1]} three={parts[2]}")
ax.set_yticks(range(3)); ax.set_yticklabels([n for _, n in names[::-1]])
ax.set_xlabel("Distinct colliding patient pairs (union over the three training seeds)"); ax.set_xlim(0, 420)
ax.legend(loc="upper center", bbox_to_anchor=(0.45, 1.42), ncol=3, frameon=False)
fig.savefig(f"{OUT}/Fig_overlap.pdf"); plt.close(fig)

# ---------------------------------------------------------------- Figure: certified rule per operation
T = json.load(open(P["t12"]))
ops = [("Gaussian_5", "Gaussian noise σ = 5"), ("Gaussian_10", "σ = 10"), ("Gaussian_20", "σ = 20"), ("Gaussian_40", "σ = 40"),
       ("SaltPepper_1%", "Salt-and-pepper 1%"), ("SaltPepper_5%", "5%"), ("SaltPepper_10%", "10%"),
       ("JPEG_90", "JPEG Q = 90"), ("JPEG_70", "Q = 70"), ("JPEG_50", "Q = 50"), ("JPEG_30", "Q = 30"),
       ("Median_3", "Median 3×3"), ("Median_5", "5×5"), ("Scale_0.5", "Scaling 0.5"), ("Scale_0.75", "0.75"),
       ("Downsample_x2", "Down-sampling 2×"), ("PACS_PNG", "PACS export PNG"), ("PACS_JPEG95", "JPEG (Q = 95)"),
       ("HistEq", "Histogram equalization"), ("Rotation_5", "Rotation 5°"), ("Rotation_10", "10°"),
       ("Rotation_30", "30°"), ("Crop_10%", "Cropping 10%"), ("Crop_25%", "25%")]
assert sorted(k for k, _ in ops) == sorted(T["R2"]["genuine_per_op"])
fig, ax = plt.subplots(figsize=(6.3, 3.6))
y = np.arange(len(ops))[::-1]
r2 = [100 * T["R2"]["genuine_per_op"][k] for k, _ in ops]; r0 = [100 * T["R0"]["genuine_per_op"][k] for k, _ in ops]
for yy, a, b in zip(y, r2, r0):
    ax.plot([a, b], [yy, yy], color="#d0d0d0", lw=1, zorder=1)
ax.scatter(r0, y, s=24, facecolor="white", edgecolor=C["hc"], marker="s", lw=1.1, label="Model 0 alone (reference)", zorder=3)
ax.scatter(r2, y, s=26, color=C["prop"], marker="o", lw=0, label="Agreement of three models (frozen rule)", zorder=4)
log("FIG certified rule genuine acceptance per operation (%), R2 / R0")
for (k, _), a, b in zip(ops, r2, r0):
    log(f"  {k:15s} {a:5.1f} {b:5.1f}")
log(f"  overall R2 {100*T['R2']['genuine_accept']:.1f} CI {T['R2']['genuine_accept_ci95']}  R0 {100*T['R0']['genuine_accept']:.1f} CI {T['R0']['genuine_accept_ci95']}")
ax.set_yticks(y); ax.set_yticklabels([n for _, n in ops]); ax.set_xlim(-2, 102)
ax.set_xlabel("Genuine acceptance on the NIH test population (%, 500 patients)")
ax.xaxis.grid(True); ax.set_axisbelow(True)
ax.legend(loc="upper center", bbox_to_anchor=(0.4, 1.09), ncol=2, frameon=False)
fig.savefig(f"{OUT}/Fig_certified.pdf"); plt.close(fig)
LOG.close()
