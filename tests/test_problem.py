"""Testes do avaliador e das restrições (critérios mínimos de validação)."""
import itertools

import numpy as np
import pytest

from src.optimization.baselines import brute_force, fitness_batch
from src.optimization.config import INSTANCES
from src.optimization.instances import load_instance
from src.optimization.problem import (PEN_CITY, PEN_TIME, BudgetExhausted,
                                      Evaluator, TSPTWInstance, evaluate)


@pytest.fixture
def tiny():
    """Instância controlada de 3 cidades, calculável à mão.

        3 (0,4) ---- 2 (3,4)
        |            |
        0 (0,0) ---- 1 (3,0)        (0 = depósito)

    janelas: 1:[5,10] flexível | 2:[0,8] OBRIGATÓRIA | 3:[0,12] flexível
    serviço: 1 unidade em cada cidade
    """
    return TSPTWInstance(
        name="tiny", coords=[[0, 0], [3, 0], [3, 4], [0, 4]],
        e=[0, 5, 0, 0], l=[1e9, 10, 8, 12], s=[0, 1, 1, 1],
        mandatory=[False, False, True, False])


def test_hand_computed_infeasible(tiny):
    # rota 1-2-3: espera em 1 até t=5; chega em 2 em t=10 (atraso 2, OBRIGATÓRIA);
    # chega em 3 em t=14 (atraso 2, flexível); volta em t=19.
    ev = evaluate(tiny, [1, 2, 3])
    assert ev.valid_permutation
    assert ev.distance == pytest.approx(14.0)
    assert ev.lateness_hard == pytest.approx(2.0)
    assert ev.lateness_soft == pytest.approx(2.0)
    assert ev.return_time == pytest.approx(19.0)
    assert ev.cost == pytest.approx(16.0)                       # 14 + 2
    assert ev.penalty == pytest.approx(PEN_CITY * 1 + PEN_TIME * 2)
    assert ev.fitness == pytest.approx(ev.cost + ev.penalty)
    assert not ev.feasible


def test_hand_computed_feasible(tiny):
    # rota 3-2-1: chega em 2 exatamente em t=8 (no limite: sem atraso);
    # chega em 1 em t=13 (atraso 3, flexível -> continua viável).
    ev = evaluate(tiny, [3, 2, 1])
    assert ev.feasible
    assert ev.distance == pytest.approx(14.0)
    assert ev.lateness_soft == pytest.approx(3.0)
    assert ev.cost == pytest.approx(17.0)
    assert ev.penalty == 0 and ev.fitness == pytest.approx(17.0)


def test_brute_force_tiny_matches_enumeration(tiny):
    route, f, total = brute_force(tiny)
    all_f = [evaluate(tiny, p).fitness for p in itertools.permutations([1, 2, 3])]
    assert total == 6
    assert f == pytest.approx(min(all_f))
    assert evaluate(tiny, route).fitness == pytest.approx(f)


@pytest.mark.parametrize("bad", [
    [1, 1, 3],          # cidade repetida
    [1, 2],             # cidade faltando
    [1, 2, 3, 4],       # cidade inexistente / tamanho errado
    [0, 1, 2],          # depósito dentro da rota
])
def test_invalid_routes(tiny, bad):
    ev = evaluate(tiny, bad)
    assert not ev.valid_permutation
    assert not ev.feasible
    assert ev.fitness == float("inf")
    assert ev.violations


@pytest.mark.parametrize("spec", INSTANCES, ids=lambda s: s["name"])
def test_reference_route_is_feasible(spec):
    """Cada instância tem uma solução sabidamente viável (rota do gerador)."""
    inst = load_instance(spec["name"])
    ev = evaluate(inst, inst.reference_route)
    assert ev.feasible and ev.lateness_hard == 0 and ev.lateness_soft == 0


@pytest.mark.parametrize("spec", INSTANCES, ids=lambda s: s["name"])
def test_scalar_and_vectorized_evaluators_agree(spec):
    """Duas implementações independentes da função objetivo concordam."""
    inst = load_instance(spec["name"])
    rng = np.random.default_rng(0)
    routes = np.array([rng.permutation(np.arange(1, inst.n + 1)) for _ in range(200)])
    vec = fitness_batch(inst, routes)
    sca = np.array([evaluate(inst, r).fitness for r in routes])
    np.testing.assert_allclose(vec, sca, rtol=1e-9)


def test_mandatory_violation_makes_infeasible():
    inst = load_instance("tsptw_n50")
    # rota de referência invertida: as últimas cidades obrigatórias chegam cedo
    # demais (espera) e as primeiras chegam muito tarde
    ev = evaluate(inst, inst.reference_route[::-1])
    assert not ev.feasible and ev.n_late_hard > 0 and ev.penalty > 0
    # o custo original não inclui a penalidade
    assert ev.cost == pytest.approx(ev.distance + ev.lateness_soft)


def test_evaluator_budget_and_history(tiny):
    ev = Evaluator(tiny, budget=4)
    for r in ([1, 2, 3], [3, 2, 1], [2, 1, 3], [1, 3, 2]):
        ev(r)
    assert ev.n_evals == 4 and ev.exhausted
    with pytest.raises(BudgetExhausted):
        ev([1, 2, 3])
    assert np.all(np.diff(ev.history) <= 0)          # melhor-até-agora não piora
    assert ev.best_fitness == min(evaluate(tiny, r).fitness
                                  for r in ([1, 2, 3], [3, 2, 1], [2, 1, 3], [1, 3, 2]))
    assert ev.first_feasible_at == 2


def test_decode_is_identity_on_permutations(tiny):
    """decode(): candidato interno (vetor NumPy) -> rota comparável (lista)."""
    from src.optimization.problem import decode
    cand = np.array([3, 2, 1])
    assert decode(cand) == [3, 2, 1]
    assert evaluate(tiny, cand).fitness == evaluate(tiny, [3, 2, 1]).fitness
