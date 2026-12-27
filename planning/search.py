"""The genetic algorithm and, for the trial only, a simple local search.

A solution has one value (0 or 1) for each story, as in version 1. The plan is made from the
selected stories. A story that breaks a limit is left out, so every plan is feasible.
"""
import numpy as np

from . import settings as s


def genetic_algorithm(task, seed, generations, mutation, swap_features, value_order,
                      population_size=s.POPULATION_SIZE):
    """Return the best plan and its score."""
    rng = np.random.default_rng(seed)
    order = task.value_per_day_order() if value_order else np.arange(task.n)
    n_selected = int(s.SELECTED_SHARE * population_size)
    group = population_size // n_selected
    pairs = (population_size - n_selected + 1) // 2
    n_features = task.feature.max() + 1

    population = rng.random((population_size, task.n)) < 0.5
    scores = task.scores(population, order)
    best, best_score = population[scores.argmax()].copy(), scores.max()
    for _ in range(generations):
        # Tournament: the best plan of every random group is selected
        groups = rng.permutation(population_size)[:n_selected * group].reshape(n_selected, group)
        parents = population[groups[np.arange(n_selected), scores[groups].argmax(axis=1)]]
        # Crossover: whole features are swapped, or the first half of the stories as in 2024
        a = rng.integers(0, n_selected, pairs)
        b = (a + rng.integers(1, n_selected, pairs)) % n_selected
        if swap_features:
            from_first = (rng.random((pairs, n_features)) < 0.5)[:, task.feature]
        else:
            from_first = np.arange(task.n)[None, :] < task.n // 2
        children = [np.where(from_first, parents[a], parents[b]), np.where(from_first, parents[b], parents[a])]
        population = np.vstack([parents] + children)[:population_size]
        # Mutation: with the given probability a value is chosen again at random
        chosen = rng.random(population.shape) < mutation
        population = np.where(chosen, rng.random(population.shape) < 0.5, population)
        scores = task.scores(population, order)
        if scores.max() > best_score:
            best, best_score = population[scores.argmax()].copy(), scores.max()
    return task.plan(order, best)


def local_search(task, seed, evaluations=505_000, patience=5000):
    """Change one to three stories at random and keep the change if the plan is not worse."""
    rng = np.random.default_rng(seed)
    order, best, done = task.value_per_day_order(), (None, -1.0), 0
    while done < evaluations:
        current = rng.random(task.n) < 0.5
        score, idle = task.plan(order, current)[1], 0
        while idle < patience and done < evaluations:
            new = current.copy()
            for i in rng.integers(0, task.n, rng.integers(1, 4)):
                new[i] = not new[i]
            new_score = task.scores(new[None, :], order)[0]
            idle = 0 if new_score > score else idle + 1
            if new_score >= score:
                current, score = new, new_score
            done += 1
        if score > best[1]:
            best = task.plan(order, current)
    return best
