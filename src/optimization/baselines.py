"""
Referências simples para contextualizar a qualidade das soluções
(exigidas no enunciado, não substituem os três meta-heurísticos):

  * random_route      : permutação aleatória
  * nearest_neighbor  : construtiva gulosa por distância (ignora janelas)
  * earliest_deadline : construtiva ordenando pelo fim da janela l_i
  * brute_force       : ótimo exato por enumeração (só para n <= 10);
                        usa uma implementação VETORIZADA e independente
                        do avaliador escalar (serve para validá-lo).
"""
from __future__ import annotations

import itertools

import numpy as np

from .problem import (LAMBDA_SOFT, PEN_CITY, PEN_TIME, TSPTWInstance,
                      evaluate)


def random_route(inst: TSPTWInstance, rng: np.random.Generator) -> list[int]:
    return [int(c) for c in rng.permutation(np.arange(1, inst.n + 1))]


def nearest_neighbor(inst: TSPTWInstance) -> list[int]:
    D = inst.D
    unvisited = set(range(1, inst.n + 1))
    route, cur = [], 0
    while unvisited:
        nxt = min(unvisited, key=lambda j: (D[cur, j], j))
        route.append(nxt)
        unvisited.remove(nxt)
        cur = nxt
    return route


def earliest_deadline(inst: TSPTWInstance) -> list[int]:
    return [int(c) for c in np.argsort(inst.l[1:], kind="stable") + 1]


def fitness_batch(inst: TSPTWInstance, routes: np.ndarray) -> np.ndarray:
    """Avaliação vetorizada de várias rotas (k, n) -> fitness (k,).

    Reimplementação independente da mesma fórmula de problem.evaluate.
    """
    k, n = routes.shape
    D, e, l, s, m = inst.D, inst.e, inst.l, inst.s, inst.mandatory
    t = np.zeros(k)
    dist = np.zeros(k)
    soft = np.zeros(k)
    hard = np.zeros(k)
    nhard = np.zeros(k)
    prev = np.zeros(k, dtype=int)
    for pos in range(n):
        c = routes[:, pos]
        step = D[prev, c]
        dist += step
        t = np.maximum(t + step, e[c])
        late = t - l[c]
        is_late = late > 1e-9
        late = np.where(is_late, late, 0.0)
        hard += np.where(m[c], late, 0.0)
        nhard += (m[c] & is_late)
        soft += np.where(m[c], 0.0, late)
        t += s[c]
        prev = c
    dist += D[prev, 0]
    return dist + LAMBDA_SOFT * soft + PEN_CITY * nhard + PEN_TIME * hard


def brute_force(inst: TSPTWInstance) -> tuple[list[int], float, int]:
    """Ótimo exato por enumeração de todas as n! rotas (n <= 10)."""
    n = inst.n
    if n > 10:
        raise ValueError("força bruta só é viável para n <= 10")
    best_f, best_r, total = np.inf, None, 0
    cities = list(range(1, n + 1))
    for first in cities:            # blocos de (n-1)! rotas
        rest = [c for c in cities if c != first]
        perms = np.array(list(itertools.permutations(rest)), dtype=np.int64)
        routes = np.hstack([np.full((len(perms), 1), first), perms])
        f = fitness_batch(inst, routes)
        i = int(np.argmin(f))
        total += len(routes)
        if f[i] < best_f:
            best_f, best_r = float(f[i]), [int(c) for c in routes[i]]
    return best_r, best_f, total


def baseline_table(inst: TSPTWInstance, n_random: int = 10, seed: int = 0):
    """Avalia as referências; retorna lista de dicts."""
    rows = []
    rng = np.random.default_rng(seed)
    rand = [evaluate(inst, random_route(inst, rng)) for _ in range(n_random)]
    rows.append({"referencia": f"aleatória (média de {n_random})",
                 "custo": float(np.mean([r.cost for r in rand])),
                 "fitness": float(np.mean([r.fitness for r in rand])),
                 "viavel": f"{sum(r.feasible for r in rand)}/{n_random}"})
    for label, route in [("vizinho mais próximo", nearest_neighbor(inst)),
                         ("menor prazo (EDD)", earliest_deadline(inst)),
                         ("rota de referência do gerador", inst.reference_route)]:
        ev = evaluate(inst, route)
        rows.append({"referencia": label, "custo": ev.cost,
                     "fitness": ev.fitness, "viavel": "sim" if ev.feasible else "não"})
    return rows
