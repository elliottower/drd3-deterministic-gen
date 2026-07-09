"""
Generate all figures for the nonparametric floor paper.

Main paper:
  figures/fig1_crossover.pdf   — stacked bar: which method wins per budget
  figures/fig2_trajectory.pdf  — score trajectory across budgets (± SEM)

Supplementary:
  figures/figS1_heatmap.pdf    — full 57-target × 4-budget categorical heatmap
  figures/figS2_per_target.pdf — grouped bars at B=5000
  figures/figS3_margin.pdf     — continuous improvement margin heatmap
"""

import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

# ── NeurIPS-quality style (matching DI paper) ─────────────────────
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
    "font.size": 8,
    "axes.labelsize": 9,
    "axes.titlesize": 10,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5,
    "legend.fontsize": 7.5,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.05,
    "axes.linewidth": 0.6,
    "xtick.major.width": 0.5,
    "ytick.major.width": 0.5,
    "xtick.major.size": 3,
    "ytick.major.size": 3,
    "lines.linewidth": 1.2,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

# ── Palette (ColorBrewer dark — J. Cheminformatics convention) ────
C_RET = "#3182BD"      # retrieval — blue
C_EXP = "#E6550D"      # expansion — orange
C_ITER = "#31A354"     # iterative — green
C_GRID = "#E8E8E8"     # grid lines
C_TEXT = "#333333"      # annotation text

RESULTS_DIR = "results/dockstring_sweep"
BUDGETS = [100, 500, 1000, 5000]
SEEDS = [20260701, 20260702, 20260703, 20260704, 20260705,
         20260706, 20260707, 20260708, 20260709, 20260710]
METHODS = ["retrieval_only", "spec_e", "spec_e_plus"]
METHOD_LABELS = {"retrieval_only": "Retrieval", "spec_e": "Expansion",
                 "spec_e_plus": "Iterative"}
METHOD_COLORS = {"retrieval_only": C_RET, "spec_e": C_EXP,
                 "spec_e_plus": C_ITER}
EXCLUDE_TARGETS = {"multiobjective_F2_QED", "selectivity", "PPARD"}

OUT = "figures"


def _targets():
    return sorted([
        d for d in os.listdir(RESULTS_DIR)
        if os.path.isdir(os.path.join(RESULTS_DIR, d))
        and d not in EXCLUDE_TARGETS
    ])


def load_top1(target, method, seed, budget):
    fname = f"{method}_budget{budget}_seed{seed}.json"
    fpath = os.path.join(RESULTS_DIR, target, fname)
    if not os.path.exists(fpath):
        return None
    with open(fpath) as f:
        data = json.load(f)
    return data["summary"]["top1"]


def get_mean_top1(target, method, budget):
    vals = [v for s in SEEDS if (v := load_top1(target, method, s, budget)) is not None]
    return float(np.mean(vals)) if vals else None


def _save(fig, name):
    fig.savefig(os.path.join(OUT, f"{name}.pdf"))
    fig.savefig(os.path.join(OUT, f"{name}.png"))
    plt.close(fig)
    print(f"  {name} done")


# ═══════════════════════════════════════════════════════════════════
# FIGURE 1 — Compact crossover: which method wins per budget
# ═══════════════════════════════════════════════════════════════════
def fig1_crossover():
    targets = _targets()

    target_scores = {}
    for budget in BUDGETS:
        budget_scores = {}
        for target in targets:
            scores = {}
            for method in METHODS:
                s = get_mean_top1(target, method, budget)
                if s is not None:
                    scores[method] = s
            if len(scores) == len(METHODS):
                budget_scores[target] = scores
        target_scores[budget] = budget_scores

    win_counts = {m: [] for m in METHODS}
    ci_lo = {m: [] for m in METHODS}
    ci_hi = {m: [] for m in METHODS}
    rng = np.random.default_rng(42)
    n_boot = 10000

    for budget in BUDGETS:
        bs = target_scores[budget]
        valid_targets = list(bs.keys())
        n = len(valid_targets)

        counts = {m: 0 for m in METHODS}
        for t in valid_targets:
            winner = min(bs[t], key=bs[t].get)
            counts[winner] += 1

        for m in METHODS:
            win_counts[m].append(counts[m] / n * 100)

        boot_fracs = {m: [] for m in METHODS}
        for _ in range(n_boot):
            idx = rng.choice(n, size=n, replace=True)
            boot_wins = {m: 0 for m in METHODS}
            for i in idx:
                t = valid_targets[i]
                winner = min(bs[t], key=bs[t].get)
                boot_wins[winner] += 1
            for m in METHODS:
                boot_fracs[m].append(boot_wins[m] / n * 100)

        for m in METHODS:
            ci_lo[m].append(np.percentile(boot_fracs[m], 2.5))
            ci_hi[m].append(np.percentile(boot_fracs[m], 97.5))

    fig, ax = plt.subplots(figsize=(3.8, 2.8))
    x = np.arange(len(BUDGETS))
    width = 0.52
    bottom = np.zeros(len(BUDGETS))

    for method in METHODS:
        vals = np.array(win_counts[method])
        lo = np.array(ci_lo[method])
        hi = np.array(ci_hi[method])
        ax.bar(x, vals, width, bottom=bottom, label=METHOD_LABELS[method],
               color=METHOD_COLORS[method], edgecolor="white", linewidth=0.4,
               zorder=3)
        err_lo = vals - lo
        err_hi = hi - vals
        ax.errorbar(x, bottom + vals, yerr=[err_lo, err_hi],
                    fmt="none", ecolor="black", elinewidth=0.6,
                    capsize=2, capthick=0.6, zorder=4)
        for i, v in enumerate(vals):
            if v > 8:
                ax.text(x[i], bottom[i] + v / 2, f"{v:.0f}%",
                        ha="center", va="center", fontsize=7,
                        fontweight="bold", color="white")
        bottom += vals

    ax.set_xticks(x)
    ax.set_xticklabels([str(b) for b in BUDGETS])
    ax.set_xlabel("Oracle budget")
    ax.set_ylabel("Targets won (%)")
    ax.set_ylim(0, 103)
    ax.set_yticks([0, 25, 50, 75, 100])

    ax.legend(loc="upper center", ncol=3, frameon=False,
              bbox_to_anchor=(0.5, 1.12), columnspacing=1.0)

    for y in [25, 50, 75]:
        ax.axhline(y, color=C_GRID, lw=0.4, zorder=1)

    _save(fig, "fig1_crossover")

    for j, b in enumerate(BUDGETS):
        parts = ", ".join(
            f"{METHOD_LABELS[m]}={win_counts[m][j]:.0f}% [{ci_lo[m][j]:.0f}-{ci_hi[m][j]:.0f}]"
            for m in METHODS if win_counts[m][j] > 0)
        print(f"    B={b}: {parts}")


# ═══════════════════════════════════════════════════════════════════
# FIGURE 2 — Score trajectory across budgets
# ═══════════════════════════════════════════════════════════════════
def fig2_trajectory():
    targets = _targets()

    fig, ax = plt.subplots(figsize=(3.8, 2.8))
    for method in METHODS:
        means, sems = [], []
        for budget in BUDGETS:
            target_means = [s for t in targets
                            if (s := get_mean_top1(t, method, budget)) is not None]
            means.append(np.mean(target_means))
            sems.append(np.std(target_means) / np.sqrt(len(target_means)))

        means, sems = np.array(means), np.array(sems)
        ax.plot(BUDGETS, means, "o-", label=METHOD_LABELS[method],
                color=METHOD_COLORS[method], markersize=4, zorder=3)
        ax.fill_between(BUDGETS, means - sems, means + sems,
                        alpha=0.12, color=METHOD_COLORS[method], zorder=2)

    ax.set_xscale("log")
    ax.set_xticks(BUDGETS)
    ax.set_xticklabels([str(b) for b in BUDGETS])
    ax.minorticks_off()
    ax.set_xlabel("Oracle budget")
    ax.set_ylabel("Mean top-1 Vina score (kcal/mol)")

    ax.legend(frameon=False)
    ax.invert_yaxis()

    for y in ax.get_yticks():
        ax.axhline(y, color=C_GRID, lw=0.3, zorder=1)

    _save(fig, "fig2_trajectory")


# ═══════════════════════════════════════════════════════════════════
# FIGURE S1 — Full crossover heatmap (57 targets × 4 budgets)
# ═══════════════════════════════════════════════════════════════════
def figS1_heatmap():
    from matplotlib.colors import ListedColormap, BoundaryNorm

    targets = _targets()
    winner_matrix = np.full((len(targets), len(BUDGETS)), np.nan)
    score_matrix = {m: np.full((len(targets), len(BUDGETS)), np.nan) for m in METHODS}

    for i, target in enumerate(targets):
        for j, budget in enumerate(BUDGETS):
            best_score, best_idx = None, None
            for k, method in enumerate(METHODS):
                s = get_mean_top1(target, method, budget)
                if s is not None:
                    score_matrix[method][i, j] = s
                    if best_score is None or s < best_score:
                        best_score, best_idx = s, k
            if best_idx is not None:
                winner_matrix[i, j] = best_idx

    sort_key = score_matrix["spec_e_plus"][:, 0].copy()
    sort_key[np.isnan(sort_key)] = 0
    sort_order = np.argsort(sort_key)
    sorted_targets = [targets[i] for i in sort_order]
    sorted_winners = winner_matrix[sort_order]

    # Muted versions for large heatmap blocks (blend 30% white)
    def mute(hex_color, factor=0.15):
        r, g, b = int(hex_color[1:3], 16), int(hex_color[3:5], 16), int(hex_color[5:7], 16)
        r = int(r + (255 - r) * factor)
        g = int(g + (255 - g) * factor)
        b = int(b + (255 - b) * factor)
        return f"#{r:02x}{g:02x}{b:02x}"

    cmap = ListedColormap([mute(METHOD_COLORS[m]) for m in METHODS])
    norm = BoundaryNorm([-0.5, 0.5, 1.5, 2.5], cmap.N)

    # Horizontal: targets on x, budgets on y
    fig, ax = plt.subplots(figsize=(10, 1.8))
    ax.imshow(sorted_winners.T, aspect="auto", cmap=cmap, norm=norm,
              interpolation="nearest")

    ax.set_yticks(range(len(BUDGETS)))
    ax.set_yticklabels([str(b) for b in BUDGETS], fontsize=7)
    ax.set_ylabel("Budget")
    ax.set_xticks(range(len(sorted_targets)))
    ax.set_xticklabels(sorted_targets, rotation=90, fontsize=4.5)
    ax.tick_params(axis="x", length=0, pad=2)

    legend_elements = [
        mpatches.Patch(facecolor=mute(METHOD_COLORS[m]), label=METHOD_LABELS[m])
        for m in METHODS
    ]
    ax.legend(handles=legend_elements, loc="upper right", fontsize=6,
              framealpha=0.95, edgecolor="0.8", ncol=3,
              bbox_to_anchor=(1.0, 1.55))

    _save(fig, "figS1_heatmap")
    return sort_order, sorted_targets


# ═══════════════════════════════════════════════════════════════════
# FIGURE S2 — Per-target grouped bars at B=5000
# ═══════════════════════════════════════════════════════════════════
def figS2_per_target(sorted_targets):
    fig, ax = plt.subplots(figsize=(7, 3.0))

    x = np.arange(len(sorted_targets))
    width = 0.26

    for k, method in enumerate(METHODS):
        means, stds = [], []
        for target in sorted_targets:
            vals = [v for s in SEEDS
                    if (v := load_top1(target, method, s, 5000)) is not None]
            means.append(np.mean(vals) if vals else np.nan)
            stds.append(np.std(vals) if vals else 0)

        means, stds = np.array(means), np.array(stds)
        offset = (k - 1) * width
        ax.bar(x + offset, means, width, yerr=stds,
               label=METHOD_LABELS[method], color=METHOD_COLORS[method],
               alpha=0.85, edgecolor="white", linewidth=0.3,
               error_kw={"linewidth": 0.4, "capsize": 1.0}, zorder=3)

    ax.set_xticks(x)
    ax.set_xticklabels(sorted_targets, rotation=90, fontsize=4.5)
    ax.set_ylabel("Top-1 Vina score (kcal/mol)")

    all_vals = [v for m in METHODS for t in sorted_targets
                for s in SEEDS if (v := load_top1(t, m, s, 5000)) is not None]
    if all_vals:
        ax.set_ylim(min(all_vals) - 0.5, max(all_vals) + 0.5)

    ax.legend(frameon=False, ncol=3, loc="upper center",
              bbox_to_anchor=(0.5, 1.10))

    _save(fig, "figS2_per_target")


# ═══════════════════════════════════════════════════════════════════
# FIGURE S3 — Improvement margin (continuous diverging heatmap)
# ═══════════════════════════════════════════════════════════════════
def figS3_margin(sort_order, sorted_targets):
    targets = _targets()
    improvement = np.full((len(targets), len(BUDGETS)), np.nan)
    for i, target in enumerate(targets):
        for j, budget in enumerate(BUDGETS):
            ret = get_mean_top1(target, "retrieval_only", budget)
            exp = get_mean_top1(target, "spec_e", budget)
            itr = get_mean_top1(target, "spec_e_plus", budget)
            if ret is not None and exp is not None and itr is not None:
                improvement[i, j] = ret - min(exp, itr)

    sorted_imp = improvement[sort_order]

    # Horizontal: targets on x, budgets on y
    fig, ax = plt.subplots(figsize=(10, 1.8))
    vmax = np.nanmax(np.abs(sorted_imp))
    im = ax.imshow(sorted_imp.T, aspect="auto", cmap="RdBu",
                   vmin=-vmax, vmax=vmax, interpolation="nearest")
    ax.set_yticks(range(len(BUDGETS)))
    ax.set_yticklabels([str(b) for b in BUDGETS], fontsize=7)
    ax.set_ylabel("Budget")
    ax.set_xticks(range(len(sorted_targets)))
    ax.set_xticklabels(sorted_targets, rotation=90, fontsize=4.5)
    ax.tick_params(axis="x", length=0, pad=2)

    cbar = plt.colorbar(im, ax=ax, orientation="horizontal",
                        shrink=0.3, pad=0.35, aspect=25)
    cbar.set_label("Gain over retrieval (kcal/mol)", fontsize=7)
    cbar.ax.tick_params(labelsize=6)

    _save(fig, "figS3_margin")


# ═══════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    print("Generating figures...")
    fig1_crossover()
    fig2_trajectory()
    sort_order, sorted_targets = figS1_heatmap()
    figS2_per_target(sorted_targets)
    figS3_margin(sort_order, sorted_targets)
    print("All figures done.")
