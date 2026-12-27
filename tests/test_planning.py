"""Check the data, the score, the limits, the rules and the genetic algorithm."""
import csv
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from planning import settings as s
from planning.rules import RULES, apply_rule
from planning.scoring import Task
from planning.search import genetic_algorithm
from planning.stories import Stories, generate_stories, load_stories

DATA = load_stories(ROOT / "data" / "stories.csv")
SMALL_GA = {**s.GA_SETTINGS["ga"], "generations": 5, "population_size": 200}


def slow_score(task, plan):
    """The score written in a different, simple way. Checks all limits."""
    st, (shared, dependencies, features) = task.stories, s.LEVELS[task.level]
    chosen = np.flatnonzero(plan)
    days, risk = st.estimate_days[chosen].sum(), st.blocking_risk[chosen].mean()
    share = s.AVAILABLE_TIME if shared else 1
    assert days * max(1, risk) <= 490 * share + 1e-6
    used = []
    for level, (name, people) in enumerate(s.TEAM.items()):
        if shared:
            used.append(getattr(st, name + "_days")[chosen].sum())
        else:
            used.append(st.estimate_days[chosen][st.complexity[chosen] == level].sum())
        assert used[-1] <= people * 70 * share + 1e-6
    if dependencies:
        for i in chosen:
            assert all(j == 0 or plan[j - 1] for j in (st.needs_1[i], st.needs_2[i]))
    score = 0
    for i in chosen:
        value = st.business_value[i] * s.PRIORITY_WEIGHTS[int(st.important[i]), int(st.urgent[i])]
        score += value * (1 if not features or plan[st.feature == st.feature[i]].all() else 0.5)
    enough = used[1] >= 0.8 * 210 * share - 1e-6 and used[2] >= 0.8 * 140 * share - 1e-6
    return score if enough else score / 2


def test_data():
    assert list(DATA) == list(s.DATASETS) and not set(s.DATASETS) & set(s.TRIAL_DATASETS)
    for number in (1, 30):
        new = generate_stories(number)
        for column in vars(new):
            assert np.allclose(getattr(DATA[number], column), getattr(new, column))
    for st in DATA.values():
        assert len(st) == 140
        assert np.allclose(st.junior_days + st.mid_days + st.senior_days, st.estimate_days)
        numbers = np.arange(1, 141)
        assert (st.needs_1 < numbers).all() and (st.needs_2 < numbers).all()


@pytest.mark.parametrize("level", s.LEVELS)
def test_plans_keep_limits_and_scores_are_correct(level):
    for number in (1, 2, 3):
        task = Task(DATA[number], level)
        plans = [apply_rule(task, rule) for rule in RULES] + [genetic_algorithm(task, 1, **SMALL_GA)]
        for plan, score in plans:
            assert score == pytest.approx(slow_score(task, plan))


def test_small_example():
    def task(level, needs, feature):
        n = 3
        zeros, ones = np.zeros(n, int), np.ones(n, int)
        return Task(Stories(ones, ones, np.array([1.0, 2.0, 3.0]), np.array([2, 1, 1]), zeros,
                            np.array([80.0, 60.0, 60.0]), np.zeros(n), np.array([0.0, 60.0, 60.0]),
                            np.array([80.0, 0.0, 0.0]), np.array(feature), np.array(needs), zeros), level)

    order = np.arange(3)
    assert task(1, [0, 0, 0], [1, 1, 1]).plan(order)[1] == 24           # (1 + 2 + 3) x 4
    assert task(2, [0, 3, 0], [1, 1, 1]).plan(order)[1] == 8            # story 2 needs story 3; below 80%
    assert task(3, [0, 0, 0], [1, 2, 2]).plan(order, [1, 1, 0])[1] == 4     # (4 + 8 / 2) / 2


def test_same_seed_gives_same_plan():
    task = Task(DATA[1], 3)
    first, second = genetic_algorithm(task, 1, **SMALL_GA), genetic_algorithm(task, 1, **SMALL_GA)
    assert np.array_equal(first[0], second[0]) and first[1] == second[1]


def test_saved_results():
    """The scores of the rules and one run of the genetic algorithm match the saved results."""
    with open(ROOT / "final_results" / "final.csv", newline="", encoding="utf-8") as file:
        saved = {(int(r["level"]), int(r["dataset"]), r["method"], int(r["run"])): float(r["score"])
                 for r in csv.DictReader(file)}
    assert len(saved) == 4 * 30 * (7 + 2 * s.RUNS)
    for level in s.LEVELS:
        for number in (1, 15, 30):
            for rule in RULES:
                assert apply_rule(Task(DATA[number], level), rule)[1] == pytest.approx(saved[level, number, rule, 0], abs=0.001)
    score = genetic_algorithm(Task(DATA[1], 3), 101, **s.GA_SETTINGS["ga"])[1]
    assert score == pytest.approx(saved[3, 1, "ga", 1], abs=0.001)
