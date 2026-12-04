"""Testes dos operadores e dos três meta-heurísticos."""
import numpy as np
import pytest

from src.optimization.baselines import brute_force
from src.optimization.config import ACO_PARAMS, CLONALG_PARAMS, GA_PARAMS
from src.optimization.genetic import run_ga
from src.optimization.immune import run_clonalg
from src.optimization.instances import load_instance
from src.optimization.operators import (MUTATIONS, linear_order_crossover,
                                        order_crossover)
from src.optimization.problem import Evaluator, check_permutation, evaluate
from src.optimization.swarm import run_aco

ALGS = {"AG": (run_ga, GA_PARAMS), "ACO": (run_aco, ACO_PARAMS),
        "CLONALG": (run_clonalg, CLONALG_PARAMS)}


def _is_perm(r, n):
    return sorted(int(c) for c in r) == list(range(1, n + 1))


@pytest.mark.parametrize("op", MUTATIONS, ids=lambda f: f.__name__)
def test_mutations_preserve_permutation(op):
    rng = np.random.default_rng(1)
    r = np.arange(1, 21)
    for _ in range(500):
        r = op(r, rng)
        assert _is_perm(r, 20)


@pytest.mark.parametrize("xo", [order_crossover, linear_order_crossover],
                         ids=lambda f: f.__name__)
def test_crossovers_preserve_permutation(xo):
    rng = np.random.default_rng(2)
    for _ in range(500):
        p1, p2 = rng.permutation(np.arange(1, 16)), rng.permutation(np.arange(1, 16))
        assert _is_perm(xo(p1, p2, rng), 15)


def test_lox_example():
    """LOX: segmento de p1 fixo, resto preenchido na ordem de p2, da esquerda."""
    class FixedRng:
        def choice(self, n, size, replace):
            return np.array([2, 4])               # segmento = posições 2..4
    p1 = np.array([1, 2, 3, 4, 5, 6, 7])
    p2 = np.array([3, 7, 5, 1, 6, 2, 4])
    # LOX: restante de p2 (7,1,6,2) preenche da esquerda p/ direita
    assert linear_order_crossover(p1, p2, FixedRng()).tolist() == [7, 1, 3, 4, 5, 6, 2]
    # OX: começa após o segmento e dá a volta -> cidades mudam de posição
    assert order_crossover(p1, p2, FixedRng()).tolist() == [1, 6, 3, 4, 5, 2, 7]


@pytest.mark.parametrize("alg", ALGS)
def test_algorithm_respects_budget_and_returns_valid_route(alg):
    inst = load_instance("tsptw_n50")
    fn, params = ALGS[alg]
    ev = Evaluator(inst, 2000)
    fn(ev, np.random.default_rng(0), **params)
    assert ev.n_evals == 2000                     # usa exatamente o orçamento
    assert not check_permutation(inst, ev.best_route)
    assert evaluate(inst, ev.best_route).fitness == pytest.approx(ev.best_fitness)


@pytest.mark.parametrize("alg", ALGS)
def test_reproducible_with_same_seed(alg):
    inst = load_instance("tsptw_n10")
    fn, params = ALGS[alg]
    res = []
    for _ in range(2):
        ev = Evaluator(inst, 1000)
        fn(ev, np.random.default_rng(42), **params)
        res.append((ev.best_fitness, ev.best_route, ev.history.tolist()))
    assert res[0] == res[1]


@pytest.mark.parametrize("alg", ALGS)
def test_never_better_than_exact_optimum(alg):
    """Nenhum método pode 'superar' o ótimo exato (checa o avaliador)."""
    inst = load_instance("tsptw_n10")
    _, opt, _ = brute_force(inst)
    fn, params = ALGS[alg]
    ev = Evaluator(inst, 3000)
    fn(ev, np.random.default_rng(0), **params)
    assert ev.best_fitness >= opt - 1e-9
