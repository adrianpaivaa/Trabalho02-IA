"""
Problema 1 da lista oficial: Caixeiro Viajante (TSP) com restrições
(janelas de tempo e cidades obrigatórias)  -->  TSPTW.

Este módulo contém a definição ÚNICA do problema, usada pelos três
meta-heurísticos (AG, ACO e CLONALG):

  * TSPTWInstance  : dados de uma instância (coordenadas, janelas, ...)
  * decode()       : converte o candidato interno de qualquer método na
                     solução comparável (lista de cidades); como os três
                     métodos já usam permutações, é a identidade + checagem
  * evaluate()     : avaliador único -> distância, atrasos, violações,
                     custo original, penalidade, fitness e viabilidade
  * Evaluator      : "embrulha" o avaliador, conta avaliações da função
                     objetivo (orçamento comum) e registra a convergência

Formulação
----------
Cidades 1..n e um depósito 0. Uma solução é uma permutação das cidades
1..n; a rota sai do depósito no tempo 0, visita as cidades nessa ordem e
volta ao depósito. Tempo de viagem = distância euclidiana (velocidade 1).

  chegada_i  = saida_anterior + d(anterior, i)
  inicio_i   = max(chegada_i, e_i)          (chegar cedo -> esperar)
  atraso_i   = max(0, inicio_i - l_i)       (chegar tarde -> atraso)
  saida_i    = inicio_i + s_i               (s_i = tempo de serviço)

Cidades obrigatórias (conjunto M) têm janela RÍGIDA: atraso > 0 nelas
torna a solução INVIÁVEL. Nas demais a janela é flexível: o atraso entra
no custo.

  custo original  C(x) = distância(x) + LAMBDA_SOFT * sum_{i not in M} atraso_i
  penalidade      P(x) = PEN_CITY * #{i in M : atraso_i > 0}
                         + PEN_TIME * sum_{i in M} atraso_i
  fitness         F(x) = C(x) + P(x)                       (minimizar)
  viável          <=> x é permutação de 1..n  e  P(x) = 0
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

# Pesos da função objetivo (iguais para todos os algoritmos)
LAMBDA_SOFT = 1.0     # 1 unidade de atraso "custa" 1 unidade de distância
PEN_CITY = 1000.0     # penalidade fixa por cidade obrigatória atrasada
PEN_TIME = 10.0       # penalidade por unidade de atraso em cidade obrigatória


@dataclass
class TSPTWInstance:
    name: str
    coords: np.ndarray          # (n+1, 2), linha 0 = depósito
    e: np.ndarray               # início da janela (n+1,)
    l: np.ndarray               # fim da janela (n+1,)
    s: np.ndarray               # tempo de serviço (n+1,)
    mandatory: np.ndarray       # bool (n+1,), True = janela rígida
    seed: int = 0
    reference_route: list[int] | None = None   # rota viável conhecida
    meta: dict = field(default_factory=dict)

    def __post_init__(self):
        self.coords = np.asarray(self.coords, dtype=float)
        self.e = np.asarray(self.e, dtype=float)
        self.l = np.asarray(self.l, dtype=float)
        self.s = np.asarray(self.s, dtype=float)
        self.mandatory = np.asarray(self.mandatory, dtype=bool)
        diff = self.coords[:, None, :] - self.coords[None, :, :]
        self.D = np.sqrt((diff ** 2).sum(-1))
        # cópias em listas Python: o laço escalar fica bem mais rápido
        self._D = self.D.tolist()
        self._e = self.e.tolist()
        self._l = self.l.tolist()
        self._s = self.s.tolist()
        self._m = self.mandatory.tolist()

    @property
    def n(self) -> int:
        """Número de cidades (sem contar o depósito)."""
        return len(self.coords) - 1

    # ------------------------------------------------------------ E/S JSON
    def to_json(self, path: str | Path) -> None:
        data = {
            "name": self.name, "seed": self.seed,
            "coords": self.coords.round(4).tolist(),
            "e": self.e.round(4).tolist(), "l": self.l.round(4).tolist(),
            "s": self.s.round(4).tolist(),
            "mandatory": self.mandatory.astype(int).tolist(),
            "reference_route": self.reference_route, "meta": self.meta,
        }
        Path(path).write_text(json.dumps(data, indent=1))

    @classmethod
    def from_json(cls, path: str | Path) -> "TSPTWInstance":
        d = json.loads(Path(path).read_text())
        return cls(name=d["name"], coords=d["coords"], e=d["e"], l=d["l"],
                   s=d["s"], mandatory=d["mandatory"], seed=d["seed"],
                   reference_route=d.get("reference_route"),
                   meta=d.get("meta", {}))


@dataclass
class Evaluation:
    valid_permutation: bool
    distance: float
    lateness_soft: float
    lateness_hard: float
    n_late_soft: int
    n_late_hard: int
    return_time: float
    cost: float          # custo ORIGINAL (distância + atraso flexível)
    penalty: float       # penalidade por violar janelas rígidas
    fitness: float       # cost + penalty  (o que os algoritmos minimizam)
    feasible: bool
    violations: list = field(default_factory=list)


def check_permutation(inst: TSPTWInstance, route) -> list[str]:
    """Lista de violações estruturais (vazia se a rota for permutação válida)."""
    problems = []
    n = inst.n
    r = list(route)
    if len(r) != n:
        problems.append(f"tamanho {len(r)} != {n}")
    seen = set()
    for c in r:
        if not (1 <= c <= n):
            problems.append(f"cidade inexistente: {c}")
        elif c in seen:
            problems.append(f"cidade repetida: {c}")
        seen.add(c)
    missing = set(range(1, n + 1)) - seen
    if missing:
        problems.append(f"cidades faltando: {sorted(missing)}")
    return problems


def decode(candidate) -> list[int]:
    """Interface decode(candidate) do Apêndice B.

    AG, ACO e CLONALG representam internamente a solução como permutação
    (vetor NumPy) das cidades 1..n, então a decodificação é direta: vira uma
    lista de inteiros. A validade estrutural é verificada em evaluate().
    Não há repair(): os operadores nunca produzem permutações inválidas e a
    violação de janela rígida é tratada por penalidade (igual nos 3 métodos).
    """
    return [int(c) for c in candidate]


def evaluate(inst: TSPTWInstance, route) -> Evaluation:
    """Avaliador único do problema (usado por todos os algoritmos)."""
    route = decode(route)
    structural = check_permutation(inst, route)
    if structural:
        inf = float("inf")
        return Evaluation(False, inf, inf, inf, 0, 0, inf, inf, inf, inf,
                          False, structural)

    D, e, l, s, m = inst._D, inst._e, inst._l, inst._s, inst._m
    t = 0.0
    dist = 0.0
    late_soft = late_hard = 0.0
    n_soft = n_hard = 0
    viol = []
    prev = 0
    for c in route:
        d = D[prev][c]
        dist += d
        t += d
        if t < e[c]:
            t = e[c]
        late = t - l[c]
        if late > 1e-9:
            if m[c]:
                late_hard += late
                n_hard += 1
                viol.append(f"cidade obrigatória {c} atrasada {late:.2f}")
            else:
                late_soft += late
                n_soft += 1
        t += s[c]
        prev = c
    d = D[prev][0]
    dist += d
    t += d

    cost = dist + LAMBDA_SOFT * late_soft
    penalty = PEN_CITY * n_hard + PEN_TIME * late_hard
    return Evaluation(True, dist, late_soft, late_hard, n_soft, n_hard, t,
                      cost, penalty, cost + penalty, n_hard == 0, viol)


def fitness(inst: TSPTWInstance, route) -> float:
    return evaluate(inst, route).fitness


class BudgetExhausted(Exception):
    pass


class Evaluator:
    """Conta avaliações da função objetivo e registra a convergência.

    TODA avaliação de solução completa feita por qualquer algoritmo
    (população inicial, filhos, formigas, clones, novos anticorpos)
    passa por aqui e consome 1 unidade do orçamento.
    """

    def __init__(self, inst: TSPTWInstance, budget: int):
        self.inst = inst
        self.budget = int(budget)
        self.n_evals = 0
        self.best_fitness = float("inf")
        self.best_route: list[int] | None = None
        self.best_eval: Evaluation | None = None
        # melhor fitness após cada avaliação (curva de convergência)
        self.history = np.full(self.budget, np.inf)
        # melhor custo VIÁVEL após cada avaliação (nan = ainda não achou)
        self.history_feasible = np.full(self.budget, np.nan)
        self._best_feasible_cost = np.nan
        self.first_feasible_at: int | None = None

    @property
    def remaining(self) -> int:
        return self.budget - self.n_evals

    @property
    def exhausted(self) -> bool:
        return self.n_evals >= self.budget

    def __call__(self, route) -> float:
        if self.exhausted:
            raise BudgetExhausted
        ev = evaluate(self.inst, route)
        i = self.n_evals
        self.n_evals += 1
        if ev.fitness < self.best_fitness:
            self.best_fitness = ev.fitness
            self.best_route = list(route)
            self.best_eval = ev
        if ev.feasible and not (ev.cost >= self._best_feasible_cost):
            self._best_feasible_cost = ev.cost
            if self.first_feasible_at is None:
                self.first_feasible_at = self.n_evals
        self.history[i] = self.best_fitness
        self.history_feasible[i] = self._best_feasible_cost
        return ev.fitness
