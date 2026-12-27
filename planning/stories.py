"""Create, save and load the stories."""
import csv
from dataclasses import dataclass

import numpy as np

from . import settings as s

COLUMNS = ["important", "urgent", "business_value", "complexity", "blocking_risk", "estimate_days",
           "junior_days", "mid_days", "senior_days", "feature", "needs_1", "needs_2"]


@dataclass
class Stories:
    important: np.ndarray
    urgent: np.ndarray
    business_value: np.ndarray
    complexity: np.ndarray      # 0 - low, 1 - medium, 2 - high
    blocking_risk: np.ndarray   # 0 - low, 1 - medium, 2 - high
    estimate_days: np.ndarray
    junior_days: np.ndarray     # work of each level, used from level 1 of difficulty
    mid_days: np.ndarray
    senior_days: np.ndarray
    feature: np.ndarray         # number of the feature, from 1
    needs_1: np.ndarray         # number of a story that must be in the plan, 0 - none
    needs_2: np.ndarray

    def __len__(self):
        return len(self.important)


def generate_stories(seed, n=s.N_STORIES):
    rng = np.random.default_rng(seed)

    def limited_normal(p):
        return np.clip(np.round(rng.normal(p["mean"], p["sd"], n), 1), p["min"], p["max"])

    important, urgent = rng.integers(0, 2, n), rng.integers(0, 2, n)
    value = limited_normal(s.BUSINESS_VALUE)
    complexity = rng.choice(3, n, p=s.COMPLEXITY_SHARES)
    risk = rng.integers(0, 3, n)
    estimate = limited_normal(s.ESTIMATE)

    # Work of the three levels in tenths of a day. The sum is equal to the estimate.
    total = np.rint(estimate * 10).astype(int)
    level_days = np.zeros((n, 3), int)
    for i in range(n):
        others = [level for level in range(3) if level != complexity[i]]
        other_days = int(round(total[i] * rng.uniform(*s.OTHER_LEVELS_SHARE)))
        first = int(round(other_days * rng.random()))
        level_days[i, others] = first, other_days - first
        level_days[i, complexity[i]] = total[i] - other_days

    feature, number = np.zeros(n, int), 0
    start = 0
    while start < n:
        number += 1
        size = int(rng.integers(s.FEATURE_SIZE[0], s.FEATURE_SIZE[1] + 1))
        feature[start:start + size] = number
        start += size

    needs = np.zeros((n, 2), int)
    for i in range(n):
        same = np.flatnonzero(feature[:i] == feature[i])
        earlier = np.flatnonzero(feature[:i] < feature[i])
        if len(same) and rng.random() < s.DEPENDENCY_IN_FEATURE:
            needs[i, 0] = rng.choice(same) + 1
        if len(earlier) and rng.random() < s.DEPENDENCY_ON_OTHER:
            needs[i, 1] = rng.choice(earlier) + 1
    return Stories(important, urgent, value, complexity, risk, estimate, *(level_days.T / 10), feature, *needs.T)


def save_stories(datasets, path):
    """Save {number of the data set: stories} in one CSV file."""
    with open(path, "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["dataset", "story"] + COLUMNS)
        for number, stories in datasets.items():
            for i in range(len(stories)):
                writer.writerow([number, i + 1] + [getattr(stories, c)[i] for c in COLUMNS])


def load_stories(path):
    with open(path, newline="", encoding="utf-8-sig") as file:
        rows = list(csv.DictReader(file))
    decimal = {"business_value", "estimate_days", "junior_days", "mid_days", "senior_days"}
    datasets = {}
    for row in rows:
        datasets.setdefault(int(row["dataset"]), []).append(row)
    return {number: Stories(**{c: np.array([(float if c in decimal else int)(r[c]) for r in part]) for c in COLUMNS})
            for number, part in datasets.items()}
