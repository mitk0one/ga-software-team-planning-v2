"""Make the tables and the figure from the saved scores."""
import argparse
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import page_trend_test, wilcoxon

from planning import settings as s
from planning.rules import RULES

ROOT = Path(__file__).resolve().parent


def load(path):
    """Return {method: scores[level, data set]}. The runs of a method are averaged."""
    scores = defaultdict(list)
    with open(path, newline="", encoding="utf-8") as file:
        for r in csv.DictReader(file):
            scores[r["method"], int(r["level"]), int(r["dataset"])].append(float(r["score"]))
    methods, levels, datasets = (sorted({k[i] for k in scores}) for i in range(3))
    return {m: np.array([[np.mean(scores[m, a, d]) for d in datasets] for a in levels]) for m in methods}


def compare(scores, base):
    """Mean advantage in percent for each level, wins and the Wilcoxon test (two-sided, Holm)."""
    gain = 100 * (scores / base - 1)
    p = [wilcoxon(g).pvalue if np.abs(g).max() > 1e-9 else 1.0 for g in gain]
    adjusted, highest = [0.0] * len(p), 0.0
    for k, i in enumerate(np.argsort(p)):
        highest = max(highest, min(1.0, (len(p) - k) * p[i]))
        adjusted[i] = highest
    return gain, (gain > 1e-6).sum(axis=1), (gain < -1e-6).sum(axis=1), adjusted


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", default=ROOT / "results" / "final.csv", type=Path)
    args = parser.parse_args()
    scores = load(args.results)
    rules = np.stack([scores[r] for r in RULES])
    best_rule = rules.max(axis=0)       # the best of the seven rules, separately for each data set

    out = args.results.parent
    with open(out / f"summary_{args.results.stem}.csv", "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["method", "level", "mean_score", "mean_best_rule", "mean_advantage_percent",
                         "median_advantage_percent", "min_percent", "max_percent", "better", "worse", "p_holm"])
        for method in [m for m in ("ga", "ga_2024", "local_search") if m in scores] + list(RULES):
            gain, better, worse, p = compare(scores[method], best_rule)
            for level in s.LEVELS:
                g = gain[level]
                row = [method, level, f"{scores[method][level].mean():.2f}", f"{best_rule[level].mean():.2f}",
                       f"{g.mean():.2f}", f"{np.median(g):.2f}", f"{g.min():.2f}", f"{g.max():.2f}",
                       better[level], worse[level], f"{p[level]:.2g}"]
                writer.writerow(row)
                print(*row, sep="\t")

    gain = compare(scores["ga"], best_rule)[0]
    trend = page_trend_test(gain.T)
    print(f"Trend of the advantage over the levels (Page): L = {trend.statistic:.0f}, p = {trend.pvalue:.2g}")
    for a in range(1, len(gain)):
        print(f"Level {a} against level {a - 1}: p = {wilcoxon(gain[a], gain[a - 1]).pvalue:.2g}")

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.boxplot(gain.T, widths=0.5, showmeans=True, medianprops={"color": "#1f4e79", "linewidth": 2},
               meanprops={"marker": "D", "markerfacecolor": "#c55a11", "markeredgecolor": "#c55a11", "markersize": 6},
               flierprops={"markersize": 4})
    ax.axhline(0, color="#404040", linestyle="--", linewidth=1)
    ax.set_xticks(range(1, 5), ["Ниво 0\nпървоначална\nзадача", "Ниво 1\nобща работа и\nпо-малко време",
                                "Ниво 2\n+ зависимости", "Ниво 3\n+ функционалности"])
    ax.set_ylabel("Предимство пред най-доброто\nбизнес правило, %")
    ax.grid(axis="y", alpha=0.3)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(out / f"advantage_{args.results.stem}.png", dpi=200)


if __name__ == "__main__":
    main()
