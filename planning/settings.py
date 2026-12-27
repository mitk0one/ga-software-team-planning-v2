"""Settings of the task and of the genetic algorithm. Fixed before the final experiment."""

# Task (the same as in version 1)
N_STORIES = 140
WORKING_DAYS = 70
TEAM = {"junior": 2, "mid": 3, "senior": 2}
MIN_USED_CAPACITY = 0.8     # preferred share of the used senior and mid capacity
PENALTY = 0.5               # the score is halved when the preferred condition is not met
PRIORITY_WEIGHTS = {(1, 1): 4.0, (0, 1): 2.5, (1, 0): 2.0, (0, 0): 1.0}     # (important, urgent)
BUSINESS_VALUE = {"mean": 5, "sd": 3, "min": 0.1, "max": 10.0}
ESTIMATE = {"mean": 3, "sd": 3, "min": 0.3, "max": 10.0}

# Harder task
COMPLEXITY_SHARES = [2 / 7, 3 / 7, 2 / 7]   # low, medium, high: the same shares as in the team
AVAILABLE_TIME = 0.7                        # the rest is for meetings and support
OTHER_LEVELS_SHARE = (0.2, 0.6)             # part of a story done by the other two levels
FEATURE_SIZE = (3, 7)                       # stories in a feature
DEPENDENCY_IN_FEATURE = 0.5                 # chance to need an earlier story of the same feature
DEPENDENCY_ON_OTHER = 0.2                   # chance to need a story of an earlier feature
UNFINISHED_FEATURE = 0.5                    # part of the value while the feature is not complete

# Levels of difficulty: (shared work and 70% of the time, dependencies, features)
LEVELS = {0: (False, False, False), 1: (True, False, False), 2: (True, True, False), 3: (True, True, True)}

# Genetic algorithm
POPULATION_SIZE = 5000
SELECTED_SHARE = 0.2
GA_SETTINGS = {
    "ga": {"generations": 100, "mutation": 0.01, "swap_features": True, "value_order": True},
    "ga_2024": {"generations": 50, "mutation": 0.08, "swap_features": False, "value_order": False},
}

# Experiment
DATASETS = range(1, 31)             # final comparison
TRIAL_DATASETS = range(1001, 1023)  # used to choose the task and the settings
RUNS = 5                            # runs of the genetic algorithm for each data set
