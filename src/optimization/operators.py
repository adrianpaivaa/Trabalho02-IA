"""Operadores sobre permutações usados pelo AG e pelo CLONALG; todos mantêm a rota válida."""
from __future__ import annotations

import numpy as np


def inversion(route: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Inverte um segmento [i..j] (movimento 2-opt)."""
    r = route.copy()
    i, j = sorted(rng.choice(len(r), size=2, replace=False))
    r[i:j + 1] = r[i:j + 1][::-1]
    return r


def swap(route: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Troca duas cidades de posição."""
    r = route.copy()
    i, j = rng.choice(len(r), size=2, replace=False)
    r[i], r[j] = r[j], r[i]
    return r


def insertion(route: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Remove uma cidade e a reinsere em outra posição (útil para
    antecipar/adiar uma visita e corrigir janelas de tempo)."""
    i, j = rng.choice(len(route), size=2, replace=False)
    r = np.delete(route, i)
    return np.insert(r, j, route[i])


MUTATIONS = (inversion, swap, insertion)


def random_mutation(route: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Aplica um dos três operadores, sorteado com igual probabilidade."""
    return MUTATIONS[rng.integers(len(MUTATIONS))](route, rng)


def order_crossover(p1: np.ndarray, p2: np.ndarray,
                    rng: np.random.Generator) -> np.ndarray:
    """Order Crossover (OX): copia um trecho de p1 e completa, circularmente, na ordem de p2."""
    n = len(p1)
    i, j = sorted(rng.choice(n, size=2, replace=False))
    child = np.empty_like(p1)
    child[i:j + 1] = p1[i:j + 1]
    used = np.zeros(n + 1, dtype=bool)
    used[p1[i:j + 1]] = True
    rolled = np.roll(p2, -(j + 1))
    fill = rolled[~used[rolled]]
    positions = np.r_[j + 1:n, 0:i]
    child[positions] = fill
    return child


def linear_order_crossover(p1: np.ndarray, p2: np.ndarray,
                           rng: np.random.Generator) -> np.ndarray:
    """Linear Order Crossover (LOX): como o OX, mas completa da esquerda para a direita, mantendo a posição das cidades."""
    n = len(p1)
    i, j = sorted(rng.choice(n, size=2, replace=False))
    child = np.empty_like(p1)
    child[i:j + 1] = p1[i:j + 1]
    used = np.zeros(n + 1, dtype=bool)
    used[p1[i:j + 1]] = True
    fill = p2[~used[p2]]
    positions = np.r_[0:i, j + 1:n]
    child[positions] = fill
    return child
