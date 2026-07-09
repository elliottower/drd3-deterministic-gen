"""Generate fig1_crossover + fig2_trajectory in 4 palette variants for comparison."""

import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
    "font.size": 8, "axes.labelsize": 9, "axes.titlesize": 10,
    "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7.5,
    "figure.dpi": 300, "savefig.dpi": 300, "savefig.bbox": "tight",
    "savefig.pad_inches": 0.05, "axes.linewidth": 0.6,
    "xtick.major.width": 0.5, "ytick.major.width": 0.5,
    "xtick.major.size": 3, "ytick.major.size": 3, "lines.linewidth": 1.2,
    "axes.spines.top": False, "axes.spines.right": False,
    "pdf.fonttype": 42, "ps.fonttype": 42,
})

PALETTES = {
    # Custom options
    "A_indigo_amber_sage":   ("#5C6BC0", "#F4A259", "#7DB88F"),
    "B_slate_coral_ocean":   ("#8C9BAA", "#E8836B", "#3D7EA6"),
    "C_plum_gold_teal":      ("#8E6C8A", "#D4A843", "#2A9D8F"),
    "D_charcoal_peach_sea":  ("#505050", "#F0967D", "#6BC5B8"),
    # Venue conventions
    "E_neurips_style":       ("#4477AA", "#EE6677", "#228833"),  # Tol bright (colorblind-safe, common at NeurIPS/ICML)
    "F_nature_style":        ("#0072B2", "#D55E00", "#009E73"),  # Okabe-Ito (Nature recommended, colorblind-safe)
    "G_jcheminf_style":      ("#3182BD", "#E6550D", "#31A354"),  # ColorBrewer dark, common in JCIM/JCheminf
}

RESULTS_DIR = "results/dockstring_sweep"
BUDGETS = [100, 500, 1000, 5000]
SEEDS = [20260707, 20260708, 20260709]
METHODS = ["retrieval_only", "spec_e", "spec_e_plus"]
METHOD_LABELS = {"retrieval_only": "Retrieval", "spec_e": "Expansion",
                 "spec_e_plus": "Iterative"}
EXCLUDE = {"multiobjective_F2_QED", "selectivity", "PPARD"}


def _targets():
    return sorted([d for d in os.listdir(RESULTS_DIR)
                   if os.path.isdir(os.path.join(RESULTS_DIR, d))
                   and d not in EXCLUDE])


def load_top1(target, method, seed, budget):
    fpath = os.path.join(RESULTS_DIR, target,
                         f"{method}_budget{budget}_seed{seed}.json")
    if not os.path.exists(fpath):
        return None
    with open(fpath) as f:
        return json.load(f)["summary"]["top1"]


def get_mean_top1(target, method, budget):
    vals = [v for s in SEEDS if (v := load_top1(target, method, s, budget)) is not None]
    return float(np.mean(vals)) if vals else None


def make_pair(palette_name, colors):
    c_ret, c_exp, c_iter = colors
    method_colors = {"retrieval_only": c_ret, "spec_e": c_exp, "spec_e_plus": c_iter}
    targets = _targets()

    # ── Fig 1: crossover stacked bar ──
    win_counts = {m: [] for m in METHODS}
    for budget in BUDGETS:
        counts = {m: 0 for m in METHODS}
        total = 0
        for target in targets:
            best_score, best_method = None, None
            for method in METHODS:
                s = get_mean_top1(target, method, budget)
                if s is not None and (best_score is None or s < best_score):
                    best_score, best_method = s, method
            if best_method:
                counts[best_method] += 1
                total += 1
        for m in METHODS:
            win_counts[m].append(counts[m] / total * 100 if total else 0)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.5, 2.8))

    x = np.arange(len(BUDGETS))
    width = 0.52
    bottom = np.zeros(len(BUDGETS))
    for method in METHODS:
        vals = np.array(win_counts[method])
        ax1.bar(x, vals, width, bottom=bottom, label=METHOD_LABELS[method],
                color=method_colors[method], edgecolor="white", linewidth=0.4, zorder=3)
        for i, v in enumerate(vals):
            if v > 8:
                ax1.text(x[i], bottom[i] + v / 2, f"{v:.0f}%",
                         ha="center", va="center", fontsize=7,
                         fontweight="bold", color="white")
        bottom += vals

    ax1.set_xticks(x)
    ax1.set_xticklabels([str(b) for b in BUDGETS])
    ax1.set_xlabel("Oracle budget")
    ax1.set_ylabel("Targets won (%)")
    ax1.set_ylim(0, 103)
    ax1.set_yticks([0, 25, 50, 75, 100])
    ax1.legend(loc="upper center", ncol=3, frameon=False,
               bbox_to_anchor=(0.5, 1.12), columnspacing=1.0)
    for y in [25, 50, 75]:
        ax1.axhline(y, color="#E8E8E8", lw=0.4, zorder=1)

    # ── Fig 2: score trajectory ──
    for method in METHODS:
        means, sems = [], []
        for budget in BUDGETS:
            tm = [s for t in targets if (s := get_mean_top1(t, method, budget)) is not None]
            means.append(np.mean(tm))
            sems.append(np.std(tm) / np.sqrt(len(tm)))
        means, sems = np.array(means), np.array(sems)
        ax2.plot(BUDGETS, means, "o-", label=METHOD_LABELS[method],
                 color=method_colors[method], markersize=4, zorder=3)
        ax2.fill_between(BUDGETS, means - sems, means + sems,
                         alpha=0.12, color=method_colors[method], zorder=2)

    ax2.set_xscale("log")
    ax2.set_xticks(BUDGETS)
    ax2.set_xticklabels([str(b) for b in BUDGETS])
    ax2.minorticks_off()
    ax2.set_xlabel("Oracle budget")
    ax2.set_ylabel("Mean top-1 Vina score (kcal/mol)")
    ax2.legend(frameon=False)
    ax2.invert_yaxis()
    for y in ax2.get_yticks():
        ax2.axhline(y, color="#E8E8E8", lw=0.3, zorder=1)

    label = palette_name.replace("_", " ").upper()
    fig.suptitle(label, fontsize=11, fontweight="bold", y=1.08)
    fig.tight_layout()
    fig.savefig(f"figures/palette_{palette_name}.pdf")
    fig.savefig(f"figures/palette_{palette_name}.png")
    plt.close(fig)
    print(f"  {palette_name} done")


if __name__ == "__main__":
    os.makedirs("figures", exist_ok=True)
    for name, colors in PALETTES.items():
        make_pair(name, colors)
