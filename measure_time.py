"""Measure the time for one plan with the ready program: ten times for each method and level."""
import csv
import statistics
import time
from pathlib import Path

from planning import settings as s
from planning.rules import RULES, apply_rule
from planning.scoring import Task
from planning.search import genetic_algorithm
from planning.stories import load_stories

ROOT = Path(__file__).resolve().parent
REPEATS = 10


def main():
    stories = load_stories(ROOT / "data" / "stories.csv")
    start = time.perf_counter()
    genetic_algorithm(Task(stories[1], 3), 0, 1, 0.01, True, True)
    print(f"First start of the program (compilation or loading): {time.perf_counter() - start:.2f} s")
    methods = {"one_rule": lambda task, k: apply_rule(task, "value_per_day"),
               "all_rules": lambda task, k: [apply_rule(task, r) for r in RULES],
               "ga": lambda task, k: genetic_algorithm(task, k, **s.GA_SETTINGS["ga"])}
    out = ROOT / "results" / "time.csv"
    out.parent.mkdir(exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["level", "method", "dataset", "seconds"])
        for level in s.LEVELS:
            for name, method in methods.items():
                seconds = []
                for k in range(1, REPEATS + 1):
                    start = time.perf_counter()
                    method(Task(stories[k], level), k)
                    seconds.append(time.perf_counter() - start)
                    writer.writerow([level, name, k, f"{seconds[-1]:.4f}"])
                print(f"Level {level}, {name}: mean {statistics.mean(seconds):.3f} s, "
                      f"from {min(seconds):.3f} to {max(seconds):.3f} s")
    print(f"File saved: {out}")


if __name__ == "__main__":
    main()
