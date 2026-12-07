"""CLONALG para o TSPTW: clonagem pela afinidade, hipermutação e troca dos piores anticorpos.

Afinidade = 1 / (1 + F); clones dos anticorpos piores sofrem mais mutações.
"""
from __future__ import annotations

import math

import numpy as np

from .operators import random_mutation
from .problem import Evaluator


def run_clonalg(evaluator: Evaluator, rng: np.random.Generator, *,
                pop_size: int, n_select: int, clone_factor: float,
                mutation_decay: float, max_mutations: int,
                n_replace: int) -> dict:
    n = evaluator.inst.n
    cities = np.arange(1, n + 1)

    pop, fit = [], []
    while len(pop) < pop_size and not evaluator.exhausted:
        ab = rng.permutation(cities)
        pop.append(ab)
        fit.append(evaluator(ab))
    fit = np.array(fit)

    n_clones = [max(1, round(clone_factor * pop_size / i))
                for i in range(1, n_select + 1)]
    generations = 0

    while not evaluator.exhausted:
        order = np.argsort(fit)
        clones, clone_fit = [], []
        for rank, idx in enumerate(order[:n_select]):
            a = 1.0 - rank / max(1, n_select - 1)          # afinidade normalizada
            n_mut = max(1, round(max_mutations * math.exp(-mutation_decay * a)))
            for _ in range(n_clones[rank]):
                if evaluator.exhausted:
                    break
                c = pop[idx]
                for _ in range(n_mut):
                    c = random_mutation(c, rng)
                clones.append(c)
                clone_fit.append(evaluator(c))

        # seleção: população + clones -> N melhores
        all_ab = pop + clones
        all_fit = np.concatenate([fit, clone_fit]) if clones else fit
        keep = np.argsort(all_fit, kind="stable")[:pop_size]
        pop = [all_ab[i] for i in keep]
        fit = all_fit[keep]

        # metadinâmica: substitui os d piores por anticorpos aleatórios
        for j in range(1, n_replace + 1):
            if evaluator.exhausted:
                break
            ab = rng.permutation(cities)
            pop[-j] = ab
            fit[-j] = evaluator(ab)
        generations += 1

    return {"iterations": generations}
