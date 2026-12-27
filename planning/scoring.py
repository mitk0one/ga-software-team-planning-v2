"""The task at a given level of difficulty: making a plan from selected stories and its score.

The values are whole numbers (tenths of a day, hundredths of a point), so the results are
the same on every computer.
"""
import numpy as np
from numba import njit

from . import settings as s


@njit(cache=True)
def make_plan(selected, order, value, days, level_days, risk, feature, needs, capacity, unfinished, penalty,
              minimum, plan):
    """Go through the selected stories in the given order and add each one that keeps the limits.

    A story is left out if a level has no capacity, if the time adjusted for risk is more than the
    capacity of the team, or if a story it needs is not in the plan. Returns the score.
    """
    used = np.zeros(3)
    total = total_risk = count = 0.0
    team_capacity = capacity.sum()
    plan[:] = False
    for i in order:
        if not selected[i]:
            continue
        if (needs[i, 0] >= 0 and not plan[needs[i, 0]]) or (needs[i, 1] >= 0 and not plan[needs[i, 1]]):
            continue
        if (used[0] + level_days[i, 0] > capacity[0] or used[1] + level_days[i, 1] > capacity[1]
                or used[2] + level_days[i, 2] > capacity[2]):
            continue
        # With average risk above 1, the days are multiplied by the average risk.
        if (total + days[i]) * max(count + 1, total_risk + risk[i]) > team_capacity * (count + 1):
            continue
        plan[i] = True
        used += level_days[i]
        total += days[i]
        total_risk += risk[i]
        count += 1
    missing = np.zeros(feature.max() + 1)
    for i in range(len(plan)):
        if not plan[i]:
            missing[feature[i]] += 1
    score = 0.0
    for i in range(len(plan)):
        if plan[i]:
            score += value[i] * (unfinished if missing[feature[i]] > 0 else 1.0)
    if used[1] < minimum[1] or used[2] < minimum[2]:
        score *= penalty
    return score / 100


@njit(cache=True)
def score_many(population, order, *task):
    plan = np.zeros(population.shape[1], np.bool_)
    scores = np.zeros(len(population))
    for k in range(len(population)):
        scores[k] = make_plan(population[k], order, *task, plan)
    return scores


class Task:
    def __init__(self, stories, level):
        shared_work, dependencies, features = s.LEVELS[level]
        n = len(stories)
        self.stories, self.level, self.n = stories, level, n
        self.weight = np.array([s.PRIORITY_WEIGHTS[int(i), int(u)]
                                for i, u in zip(stories.important, stories.urgent)])
        self.value = np.rint(stories.business_value * 10) * np.rint(self.weight * 10)
        self.days = np.rint(stories.estimate_days * 10)
        if shared_work:
            by_level = np.stack([stories.junior_days, stories.mid_days, stories.senior_days], axis=1)
            self.level_days = np.rint(by_level * 10)
        else:
            self.level_days = self.days[:, None] * (stories.complexity[:, None] == np.arange(3))
        self.risk = stories.blocking_risk.astype(float)
        self.feature = stories.feature.astype(np.int64) - 1
        needs = np.stack([stories.needs_1, stories.needs_2], axis=1).astype(np.int64) - 1
        self.needs = needs if dependencies else np.full((n, 2), -1, np.int64)
        people = np.array([s.TEAM["junior"], s.TEAM["mid"], s.TEAM["senior"]])
        self.capacity = np.rint(people * s.WORKING_DAYS * 10 * (s.AVAILABLE_TIME if shared_work else 1.0))
        self.minimum = np.ceil(self.capacity * s.MIN_USED_CAPACITY - 1e-6)
        self.arguments = (self.value, self.days, self.level_days, self.risk, self.feature, self.needs, self.capacity,
                          s.UNFINISHED_FEATURE if features else 1.0, s.PENALTY, self.minimum)

    def plan(self, order, selected=None):
        """Return the plan and its score."""
        plan = np.zeros(self.n, bool)
        selected = np.ones(self.n, bool) if selected is None else np.asarray(selected, bool)
        score = make_plan(selected, np.asarray(order, np.int64), *self.arguments, plan)
        return plan, float(score)

    def scores(self, population, order):
        return score_many(population, order, *self.arguments)

    def with_needed(self, order):
        """Put the stories that are needed by a story right before it."""
        result, added = [], set()

        def add(i):
            if i not in added:
                for j in self.needs[i]:
                    if j >= 0:
                        add(int(j))
                added.add(i)
                result.append(i)

        for i in order:
            add(int(i))
        return np.array(result, np.int64)

    def value_per_day_order(self):
        return self.with_needed(np.argsort(-self.value / self.days, kind="stable"))
