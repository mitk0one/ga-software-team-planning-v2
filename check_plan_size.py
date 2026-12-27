"""Additional check after the final experiment: how many stories enter the plan at each level.

At level 0 almost all stories fit into the capacity, so there is little to choose from. That is why
the trend of the advantage is also tested for levels 1-3 only, where the capacity is the same.
"""
import csv
from pathlib import Path

import numpy as np
from scipy.stats import page_trend_test

from analyse_results import compare, load
from planning import settings as s
from planning.rules import RULES, apply_rule
from planning.scoring import Task
from planning.search import genetic_algorithm
from planning.stories import load_stories

ROOT = Path(__file__).resolve().parent


def main():
    datasets = load_stories(ROOT / "data" / "stories.csv")
    rows = []
    for level in s.LEVELS:
        for number, stories in datasets.items():
            task = Task(stories, level)
            plans = {"ga": genetic_algorithm(task, number * 100 + 1, **s.GA_SETTINGS["ga"]),
                     "best_rule": max((apply_rule(task, rule) for rule in RULES), key=lambda result: result[1])}
            for method, (plan, _) in plans.items():
                enough = (task.level_days[plan].sum(axis=0) >= task.minimum)[1:].all()
                rows.append([level, number, method, int(plan.sum()), int(enough),
                             f"{100 * task.days.sum() / task.capacity.sum():.1f}"])
        for method in ("ga", "best_rule"):
            group = [r for r in rows if r[0] == level and r[2] == method]
            print(f"Level {level}, {method}: {np.mean([r[3] for r in group]):.1f} of {s.N_STORIES} stories in the plan, "
                  f"80% condition met in {sum(r[4] for r in group)} of {len(group)} data sets, "
                  f"all stories need {np.mean([float(r[5]) for r in group]):.0f}% of the capacity")

    scores = load(ROOT / "final_results" / "final.csv")
    gain = compare(scores["ga"], np.stack([scores[rule] for rule in RULES]).max(axis=0))[0]
    print(f"Trend of the advantage over levels 1-3 only (Page): p = {page_trend_test(gain[1:].T).pvalue:.2g}")

    out = ROOT / "results" / "plan_size.csv"
    out.parent.mkdir(exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["level", "dataset", "method", "stories_in_plan", "condition_80_met", "all_stories_percent_of_capacity"])
        writer.writerows(rows)
    print(f"File saved: {out}")


if __name__ == "__main__":
    main()
