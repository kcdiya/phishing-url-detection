import numpy as np

from src.models.genetic_algorithm import GAConfig, GeneticFeatureSelector


def test_ga_selects_at_least_one_feature():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(120, 8))
    y = (X[:, 0] + rng.normal(scale=0.1, size=120) > 0).astype(int)

    cfg = GAConfig(population_size=8, generations=3, tournament_k=3, cv_folds=2, seed=0)
    selector = GeneticFeatureSelector(cfg)
    chromosome = selector.fit(X, y)

    assert chromosome.sum() >= 1
    assert len(selector.selected_indices()) == int(chromosome.sum())


def test_ga_fitness_history_recorded():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(60, 4))
    y = (X[:, 1] > 0).astype(int)

    cfg = GAConfig(population_size=6, generations=2, tournament_k=2, cv_folds=2, seed=1)
    selector = GeneticFeatureSelector(cfg)
    selector.fit(X, y)

    assert len(selector.history) == cfg.generations
