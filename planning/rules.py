"""Seven business rules. Every rule orders the stories and adds them to the plan while there is capacity.

If a plan does not use 80% of the senior and mid capacity, enough work for these levels is put
first and the rule is applied again, as a careful planner would do. The best plan is kept.
"""
import numpy as np


def _needed(task, story, done):
    """The story and the stories it needs that are not in the plan yet."""
    result, stack = [], [int(story)]
    while stack:
        i = stack.pop()
        if i not in done and i not in result:
            result.append(i)
            stack.extend(int(j) for j in task.needs[i] if j >= 0)
    return result


def _features(task):
    return [np.flatnonzero(task.feature == f) for f in range(task.feature.max() + 1)]


def highest_value(task):
    return np.argsort(-task.value, kind="stable")


def highest_priority(task):
    """Urgent and important first, then by value."""
    return np.lexsort((-task.value, -task.weight))


def value_per_day(task):
    return np.argsort(-task.value / task.days, kind="stable")


def value_per_scarce_day(task):
    """Value divided by the largest share of the capacity of a level that the story takes."""
    return np.argsort(-task.value / (task.level_days / task.capacity).max(axis=1), kind="stable")


def value_per_day_with_needed(task):
    """Value per day of a story together with all stories it needs."""
    order, done = [], set()
    while len(order) < task.n:
        groups = [_needed(task, i, done) for i in range(task.n) if i not in done]
        best = max(groups, key=lambda g: task.value[g].sum() / task.days[g].sum())
        order += sorted(best)
        done.update(best)
    return np.array(order)


def whole_features(task):
    """Features by value per day, inside a feature the stories by value per day."""
    features = sorted(_features(task), key=lambda f: -task.value[f].sum() / task.days[f].sum())
    return np.concatenate([f[np.argsort(-task.value[f] / task.days[f], kind="stable")] for f in features])


def whole_features_that_fit(task):
    """The feature with the best value per remaining day, with everything it needs, if it fits complete.
    The remaining capacity is filled by value per day."""
    order, done, left = [], set(), _features(task)
    while left:
        best = None
        for k, feature in enumerate(left):
            new = set()
            for i in feature:
                new.update(_needed(task, i, done | new))
            ratio = task.value[feature].sum() / max(task.days[list(new)].sum(), 1)
            if best is None or ratio > best[0]:
                best = (ratio, k, sorted(new))
        left.pop(best[1])
        candidate = order + best[2]
        selected = np.isin(np.arange(task.n), candidate)
        if task.plan(candidate, selected)[0].sum() == len(candidate):
            order, done = candidate, set(candidate)
    return np.array(order + [i for i in value_per_day(task) if i not in done], np.int64)


RULES = {rule.__name__: rule for rule in (highest_value, highest_priority, value_per_day, value_per_scarce_day,
                                          value_per_day_with_needed, whole_features, whole_features_that_fit)}


def apply_rule(task, name):
    """Return the plan and its score."""
    order = task.with_needed(RULES[name](task))
    best = task.plan(order)
    for share in (0.82, 0.86, 0.90):
        for levels in ((2, 1), (1, 2), (2,), (1,)):
            first, used = [], np.zeros(3)
            for level in levels:
                for i in order:
                    if used[level] >= share * task.capacity[level]:
                        break
                    if task.stories.complexity[i] == level and i not in first:
                        new = _needed(task, i, set(first))
                        first += sorted(new)
                        used += task.level_days[new].sum(axis=0)
            rest = [i for i in order if i not in set(first)]
            candidate = task.plan(np.array(first + rest, np.int64))
            if candidate[1] > best[1]:
                best = candidate
    return best
