"""Create one plan and save it as a CSV file."""
import argparse
import csv
import time
from pathlib import Path

import numpy as np

from planning import settings as s
from planning.rules import RULES, apply_rule
from planning.scoring import Task
from planning.search import genetic_algorithm
from planning.stories import load_stories

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=int, choices=s.DATASETS, default=1, metavar="1-30")
    parser.add_argument("--level", type=int, choices=list(s.LEVELS), default=3)
    parser.add_argument("--method", choices=list(s.GA_SETTINGS) + list(RULES), default="ga")
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()

    task = Task(load_stories(ROOT / "data" / "stories.csv")[args.dataset], args.level)
    start = time.perf_counter()
    if args.method in RULES:
        plan, score = apply_rule(task, args.method)
    else:
        plan, score = genetic_algorithm(task, args.seed, **s.GA_SETTINGS[args.method])
    seconds = time.perf_counter() - start

    used = task.level_days[plan].sum(axis=0)
    finished = sum(plan[task.feature == f].all() for f in range(task.feature.max() + 1))
    print(f"Score:             {score:.2f}")
    print(f"Stories in plan:   {plan.sum()} of {task.n}")
    print(f"Complete features: {finished} of {task.feature.max() + 1}")
    for i, name in ((2, "Senior"), (1, "Mid"), (0, "Junior")):
        print(f"{name + ' days:':<18} {used[i] / 10:.1f} of {task.capacity[i] / 10:.0f}")
    print(f"80% condition:     {'met' if (used >= task.minimum)[1:].all() else 'not met (score is halved)'}")
    print(f"Time:              {seconds:.2f} s")

    out = ROOT / "results" / f"plan_dataset_{args.dataset}_level_{args.level}_{args.method}.csv"
    out.parent.mkdir(exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["story", "included"])
        writer.writerows((i + 1, int(x)) for i, x in enumerate(np.asarray(plan)))
    print(f"File saved: {out}")


if __name__ == "__main__":
    main()
