"""
Genetic Algorithm feature selection (Sec 2.5 / 3.5, matching the
specification: population=100, generations=50, tournament k=5, two-point
crossover, bit-flip mutation p=0.01, fitness = F1 - lambda*(k/total)).

Operates over the CONCATENATED feature space (CNN deep features + CAE
anomaly score + lexical features) to select a compact discriminative
subset for the final ensemble classifier.
"""
from __future__ import annotations

import random
from dataclasses import dataclass, field

import numpy as np
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold


@dataclass
class GAConfig:
    population_size: int = 100
    generations: int = 50
    tournament_k: int = 5
    mutation_rate: float = 0.01
    lambda_penalty: float = 0.02
    cv_folds: int = 3
    seed: int = 42


class GeneticFeatureSelector:
    """Binary-chromosome GA: each gene indicates whether a feature column
    is included. Fitness = F1(selected features) - lambda * (k / total)."""

    def __init__(self, config: GAConfig):
        self.cfg = config
        self.rng = random.Random(config.seed)
        self.np_rng = np.random.default_rng(config.seed)
        self.history: list[float] = []

    # ---- core GA operators -----------------------------------------
    def _init_population(self, n_features: int) -> np.ndarray:
        pop = self.np_rng.integers(0, 2, size=(self.cfg.population_size, n_features))
        # guard against an all-zero chromosome (no features selected)
        for i in range(len(pop)):
            if pop[i].sum() == 0:
                pop[i, self.rng.randrange(n_features)] = 1
        return pop

    def _tournament_select(self, pop: np.ndarray, fitness: np.ndarray) -> np.ndarray:
        idx = self.rng.sample(range(len(pop)), self.cfg.tournament_k)
        best = max(idx, key=lambda i: fitness[i])
        return pop[best].copy()

    def _two_point_crossover(self, p1: np.ndarray, p2: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        n = len(p1)
        if n < 3:
            return p1.copy(), p2.copy()
        pt1, pt2 = sorted(self.rng.sample(range(1, n), 2))
        c1 = np.concatenate([p1[:pt1], p2[pt1:pt2], p1[pt2:]])
        c2 = np.concatenate([p2[:pt1], p1[pt1:pt2], p2[pt2:]])
        return c1, c2

    def _mutate(self, chromosome: np.ndarray) -> np.ndarray:
        mask = self.np_rng.random(len(chromosome)) < self.cfg.mutation_rate
        chromosome = chromosome.copy()
        chromosome[mask] = 1 - chromosome[mask]
        if chromosome.sum() == 0:
            chromosome[self.rng.randrange(len(chromosome))] = 1
        return chromosome

    def _fitness(self, chromosome: np.ndarray, X: np.ndarray, y: np.ndarray) -> float:
        selected = np.where(chromosome == 1)[0]
        if len(selected) == 0:
            return -1.0
        Xs = X[:, selected]
        skf = StratifiedKFold(n_splits=self.cfg.cv_folds, shuffle=True, random_state=self.cfg.seed)
        f1s = []
        for train_idx, test_idx in skf.split(Xs, y):
            clf = GradientBoostingClassifier(random_state=self.cfg.seed, n_estimators=50, max_depth=3)
            clf.fit(Xs[train_idx], y[train_idx])
            preds = clf.predict(Xs[test_idx])
            f1s.append(f1_score(y[test_idx], preds))
        mean_f1 = float(np.mean(f1s))
        penalty = self.cfg.lambda_penalty * (len(selected) / X.shape[1])
        return mean_f1 - penalty

    # ---- public API ---------------------------------------------------
    def fit(self, X: np.ndarray, y: np.ndarray) -> np.ndarray:
        n_features = X.shape[1]
        pop = self._init_population(n_features)

        best_chromosome = pop[0]
        best_fitness = -np.inf

        for gen in range(self.cfg.generations):
            fitness = np.array([self._fitness(ind, X, y) for ind in pop])
            gen_best_idx = int(np.argmax(fitness))
            if fitness[gen_best_idx] > best_fitness:
                best_fitness = fitness[gen_best_idx]
                best_chromosome = pop[gen_best_idx].copy()
            self.history.append(float(fitness.mean()))

            new_pop = [best_chromosome.copy()]  # elitism: keep best
            while len(new_pop) < self.cfg.population_size:
                p1 = self._tournament_select(pop, fitness)
                p2 = self._tournament_select(pop, fitness)
                c1, c2 = self._two_point_crossover(p1, p2)
                new_pop.append(self._mutate(c1))
                if len(new_pop) < self.cfg.population_size:
                    new_pop.append(self._mutate(c2))
            pop = np.array(new_pop)

        self.best_chromosome_ = best_chromosome
        self.best_fitness_ = best_fitness
        return best_chromosome

    def selected_indices(self) -> np.ndarray:
        return np.where(self.best_chromosome_ == 1)[0]
