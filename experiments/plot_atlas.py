"""
Plot the budget-crossover atlas as publication-quality figures.

Produces:
  1. Heatmap: SPEC-E+ top-100 scores across 58 targets × budgets
  2. Delta heatmap: SPEC-E+ improvement over SPEC-E
  3. Summary bar chart: win rates at each budget
"""

import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def load_atlas(path: str) -> dict:
    with open(path) as f:
        return json.load(f)


def plot_score_heatmap(atlas: dict, out_path: str):
    targets = atlas["targets"]
    budgets = [int(b) for b in sorted(atlas["budgets"], key=int)]
    matrix = atlas["matrix"]["spec_e_plus"]

    data = np.full((len(targets), len(budgets)), np.nan)
    for i, target in enumerate(targets):
        for j, budget in enumerate(budgets):
            val = matrix.get(target, {}).get(str(budget))
            if val is not None:
                data[i, j] = val

    fig, ax = plt.subplots(figsize=(6, max(14, len(targets) * 0.28)))
    im = ax.imshow(data, aspect="auto", cmap="RdYlGn_r",
                   interpolation="nearest")
    ax.set_xticks(range(len(budgets)))
    ax.set_xticklabels([str(b) for b in budgets], fontsize=9)
    ax.set_yticks(range(len(targets)))
    ax.set_yticklabels(targets, fontsize=7)
    ax.set_xlabel("Oracle Budget", fontsize=11)
    ax.set_title("SPEC-E+ Top-100 Mean Docking Score (kcal/mol)", fontsize=12)

    cbar = plt.colorbar(im, ax=ax, shrink=0.6)
    cbar.set_label("Top-100 mean (kcal/mol, lower = better)", fontsize=9)

    for i in range(len(targets)):
        for j in range(len(budgets)):
            if not np.isnan(data[i, j]):
                color = "white" if data[i, j] < np.nanmedian(data) else "black"
                ax.text(j, i, f"{data[i, j]:.1f}", ha="center", va="center",
                        fontsize=5.5, color=color)

    plt.tight_layout()
    plt.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"Saved score heatmap to {out_path}")


def plot_improvement_heatmap(atlas: dict, out_path: str):
    targets = atlas["targets"]
    budgets = [int(b) for b in sorted(atlas["budgets"], key=int)]
    improvement = atlas["improvement"]

    data = np.full((len(targets), len(budgets)), np.nan)
    for i, target in enumerate(targets):
        for j, budget in enumerate(budgets):
            val = improvement.get(target, {}).get(str(budget))
            if val is not None:
                data[i, j] = val

    vmax = max(abs(np.nanmin(data)), abs(np.nanmax(data)))

    fig, ax = plt.subplots(figsize=(6, max(14, len(targets) * 0.28)))
    im = ax.imshow(data, aspect="auto", cmap="RdBu",
                   vmin=-vmax, vmax=vmax, interpolation="nearest")
    ax.set_xticks(range(len(budgets)))
    ax.set_xticklabels([str(b) for b in budgets], fontsize=9)
    ax.set_yticks(range(len(targets)))
    ax.set_yticklabels(targets, fontsize=7)
    ax.set_xlabel("Oracle Budget", fontsize=11)
    ax.set_title("SPEC-E+ vs SPEC-E Improvement (kcal/mol)", fontsize=12)

    cbar = plt.colorbar(im, ax=ax, shrink=0.6)
    cbar.set_label("SPEC-E+ - SPEC-E (negative = SPEC-E+ better)", fontsize=9)

    for i in range(len(targets)):
        for j in range(len(budgets)):
            if not np.isnan(data[i, j]):
                color = "white" if abs(data[i, j]) > vmax * 0.5 else "black"
                ax.text(j, i, f"{data[i, j]:+.2f}", ha="center", va="center",
                        fontsize=5, color=color)

    plt.tight_layout()
    plt.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"Saved improvement heatmap to {out_path}")


def plot_win_rate_bar(atlas: dict, out_path: str):
    targets = atlas["targets"]
    budgets = [int(b) for b in sorted(atlas["budgets"], key=int)]
    matrix_e = atlas["matrix"]["spec_e"]
    matrix_ep = atlas["matrix"]["spec_e_plus"]

    win_rates = []
    for budget in budgets:
        ep_wins = 0
        e_wins = 0
        total = 0
        for target in targets:
            e = matrix_e.get(target, {}).get(str(budget))
            ep = matrix_ep.get(target, {}).get(str(budget))
            if e is not None and ep is not None:
                total += 1
                if ep < e - 0.01:
                    ep_wins += 1
                elif e < ep - 0.01:
                    e_wins += 1
        if total > 0:
            win_rates.append({
                "budget": budget,
                "spec_e_plus_pct": ep_wins / total * 100,
                "spec_e_pct": e_wins / total * 100,
                "tie_pct": (total - ep_wins - e_wins) / total * 100,
                "total": total,
            })

    fig, ax = plt.subplots(figsize=(8, 4))
    x = range(len(win_rates))
    width = 0.3

    ep_pcts = [w["spec_e_plus_pct"] for w in win_rates]
    e_pcts = [w["spec_e_pct"] for w in win_rates]
    tie_pcts = [w["tie_pct"] for w in win_rates]

    ax.bar([i - width for i in x], ep_pcts, width, label="SPEC-E+ wins",
           color="#2196F3")
    ax.bar(x, tie_pcts, width, label="Tie", color="#9E9E9E")
    ax.bar([i + width for i in x], e_pcts, width, label="SPEC-E wins",
           color="#FF9800")

    ax.set_xticks(x)
    ax.set_xticklabels([f"B={w['budget']}\n(n={w['total']})" for w in win_rates])
    ax.set_ylabel("% of Targets")
    ax.set_title("SPEC-E+ vs SPEC-E Win Rate by Budget")
    ax.legend()
    ax.set_ylim(0, 105)

    for i, w in enumerate(win_rates):
        ax.text(i - width, w["spec_e_plus_pct"] + 1,
                f"{w['spec_e_plus_pct']:.0f}%", ha="center", fontsize=8)

    plt.tight_layout()
    plt.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"Saved win rate bar chart to {out_path}")


def main():
    atlas_path = "results/dockstring_sweep/sweep_all_budgets.json"
    fig_dir = "results/figures"
    os.makedirs(fig_dir, exist_ok=True)

    print("Loading atlas data...")
    atlas = load_atlas(atlas_path)
    print(f"  {len(atlas['targets'])} targets, budgets: {atlas['budgets']}")

    plot_score_heatmap(atlas, os.path.join(fig_dir, "atlas_scores.png"))
    plot_improvement_heatmap(atlas, os.path.join(fig_dir, "atlas_improvement.png"))
    plot_win_rate_bar(atlas, os.path.join(fig_dir, "win_rate_by_budget.png"))

    print("\nAll figures saved to results/figures/")


if __name__ == "__main__":
    main()
