"""
Algoritmo Genético (implementação própria) para o TSPTW.

  Codificação  : permutação das cidades 1..n
  Inicialização: pop_size permutações aleatórias
  Fitness      : F(x) do avaliador comum (minimizar)
  Seleção      : torneio de tamanho k
  Cruzamento   : Linear Order Crossover (LOX) -- ou OX -- prob. crossover_rate.
                 Na calibração o LOX foi muito melhor que o OX: o OX "gira"
                 a ordem de p2 e desloca as cidades no tempo; o LOX preserva
                 a posição absoluta, que define o horário de chegada.
  Mutação      : inversão / troca / inserção (sorteada), prob. mutation_rate
  Substituição : geracional com elitismo (os `elitism` melhores passam direto)
  Parada       : orçamento de avaliações da função objetivo esgotado
"""
from __future__ import annotations

import numpy as np

from .operators import (linear_order_crossover, order_crossover,
                        random_mutation)
from .problem import Evaluator

CROSSOVERS = {"OX": order_crossover, "LOX": linear_order_crossover}


def run_ga(evaluator: Evaluator, rng: np.random.Generator, *, pop_size: int,
           tournament_k: int, crossover_rate: float, mutation_rate: float,
           elitism: int, crossover: str = "LOX") -> dict:
    xover = CROSSOVERS[crossover]
    n = evaluator.inst.n
    cities = np.arange(1, n + 1)

    pop, fit = [], []
    while len(pop) < pop_size and not evaluator.exhausted:
        ind = rng.permutation(cities)
        pop.append(ind)
        fit.append(evaluator(ind))
    fit = np.array(fit)

    def tournament() -> int:
        idx = rng.choice(len(pop), size=tournament_k, replace=False)
        return int(idx[np.argmin(fit[idx])])

    generations = 0
    while not evaluator.exhausted:
        order = np.argsort(fit)
        new_pop = [pop[i] for i in order[:elitism]]
        new_fit = [fit[i] for i in order[:elitism]]
        while len(new_pop) < pop_size and not evaluator.exhausted:
            i1, i2 = tournament(), tournament()
            p1, p2 = pop[i1], pop[i2]
            changed = False
            if rng.random() < crossover_rate:
                child = xover(p1, p2, rng)
                changed = True
            else:
                child = p1.copy()
            if rng.random() < mutation_rate:
                child = random_mutation(child, rng)
                changed = True
            if changed:
                f = evaluator(child)
            else:   # cópia idêntica do pai: fitness já conhecido, sem nova avaliação
                f = fit[i1]
            new_pop.append(child)
            new_fit.append(f)
        pop, fit = new_pop, np.array(new_fit)
        generations += 1

    return {"iterations": generations}
