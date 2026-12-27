"""Compare the business rules with the genetic algorithm.

Final comparison: 30 data sets, 4 levels of difficulty, 5 runs of the genetic algorithm.
Trial (--trial): the data sets used to choose the task and the settings, one run, with local search.
"""
import argparse
import csv
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from planning import settings as s
from planning.rules import RULES, apply_rule
from planning.scoring import Task
from planning.search import genetic_algorithm, local_search
from planning.stories import generate_stories, load_stories

ROOT = Path(__file__).resolve().parent


def run_dataset(number, stories, trial):
    rows = []
    for level in s.LEVELS:
        task = Task(stories, level)
        rows += [(level, number, rule, 0, apply_rule(task, rule)[1]) for rule in RULES]
        for method, settings in s.GA_SETTINGS.items():
            for run in range(1, 2 if trial else s.RUNS + 1):
                seed = number * 100 + run
                rows.append((level, number, method, run, genetic_algorithm(task, seed, **settings)[1]))
        if trial:
            rows.append((level, number, "local_search", 1, local_search(task, number * 100 + 1)[1]))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trial", action="store_true")
    parser.add_argument("--processes", type=int, default=2)
    args = parser.parse_args()
    if args.trial:
        datasets = {d: generate_stories(d) for d in s.TRIAL_DATASETS}
    else:
        datasets = load_stories(ROOT / "data" / "stories.csv")

    rows = []
    with ProcessPoolExecutor(args.processes) as pool:
        jobs = [pool.submit(run_dataset, d, stories, args.trial) for d, stories in datasets.items()]
        for k, job in enumerate(as_completed(jobs), 1):
            rows += job.result()
            print(f"Data set {k} of {len(jobs)} is ready", flush=True)
    out = ROOT / "results" / ("trial.csv" if args.trial else "final.csv")
    out.parent.mkdir(exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["level", "dataset", "method", "run", "score"])
        writer.writerows((*r[:4], f"{r[4]:.3f}") for r in sorted(rows))
    print(f"File saved: {out}")


if __name__ == "__main__":
    main()
