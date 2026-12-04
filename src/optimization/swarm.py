"""
Inteligência de Enxame: Otimização por Colônia de Formigas (ACO),
implementação própria, variante Elitist Ant System com limites de
feromônio (estilo MAX-MIN) para o TSPTW.

Por que ACO (e não PSO)? A solução é uma ROTA. O ACO constrói a rota
cidade a cidade, escolhendo só entre cidades ainda não visitadas, então
toda formiga gera uma permutação válida por construção; não é preciso
"arredondar" posições contínuas como num PSO discreto.

Espaço de construção : grafo completo dirigido (depósito 0 + cidades)
Feromônio            : tau[i, j] na aresta i -> j (dirigido: o tempo faz
                       a ordem importar)
Heurística (dinâmica): eta_j = 1 / (eps + tempo_ate_j + kappa * folga_j)
                         tempo_ate_j = max(t + d(i,j), e_j) - t   (viagem + espera)
                         folga_j     = max(0, l_j - inicio_j)       (quanto falta
                                       para a janela de j fechar)
                       -> prefere cidades próximas (incluindo a espera) e,
                          com kappa > 0, cidades cuja janela está para fechar.
                       Na calibração kappa = 0 foi melhor; o termo de tempo
                       (viagem + espera até e_j) já considera as janelas.
Transição            : p(i->j) = tau_ij^alpha * eta_j^beta / soma (j não visitado)
Atualização          : evaporação tau <- (1-rho) tau; cada formiga deposita
                       1/F(rota); a melhor rota global deposita elite_weight/F*;
                       tau limitado em [tau_min, tau_max], tau_max = 1/(rho F*).
Custo                : cada formiga que completa uma rota = 1 avaliação.
"""
from __future__ import annotations

import numpy as np

from .problem import Evaluator


def _construct(inst, tau_alpha, rng, k, beta, kappa, eps=1e-6):
    """Constrói k rotas em paralelo (vetorizado entre formigas)."""
    n = inst.n
    D, e, l, s = inst.D, inst.e, inst.l, inst.s
    unvisited = np.ones((k, n + 1), dtype=bool)
    unvisited[:, 0] = False
    cur = np.zeros(k, dtype=int)
    t = np.zeros(k)
    routes = np.empty((k, n), dtype=int)
    rows = np.arange(k)
    for step in range(n):
        start = np.maximum(t[:, None] + D[cur], e[None, :])     # (k, n+1)
        time_to = start - t[:, None]
        slack = np.maximum(0.0, l[None, :] - start)
        eta = 1.0 / (eps + time_to + kappa * slack)
        w = tau_alpha[cur] * eta ** beta
        w[~unvisited] = 0.0
        cum = np.cumsum(w, axis=1)
        r = rng.random(k) * cum[:, -1]
        nxt = (cum < r[:, None]).sum(axis=1)
        nxt = np.minimum(nxt, n)
        # salvaguarda numérica: se caiu numa cidade já visitada, pega a 1ª livre
        bad = ~unvisited[rows, nxt]
        if bad.any():
            nxt[bad] = unvisited[bad].argmax(axis=1)
        routes[:, step] = nxt
        unvisited[rows, nxt] = False
        t = start[rows, nxt] + s[nxt]
        cur = nxt
    return routes


def _deposit(tau, route, amount):
    path = np.concatenate([[0], route, [0]])
    tau[path[:-1], path[1:]] += amount


def run_aco(evaluator: Evaluator, rng: np.random.Generator, *, n_ants: int,
            alpha: float, beta: float, rho: float, kappa: float,
            elite_weight: float, tau_min_ratio: float) -> dict:
    inst = evaluator.inst
    n = inst.n
    # feromônio inicial ~ 1/(rho * L), L estimado por n * distância média
    # (estimativa que não consome avaliações da função objetivo)
    mean_d = inst.D[inst.D > 0].mean()
    tau0 = 1.0 / (rho * n * mean_d)
    tau = np.full((n + 1, n + 1), tau0)
    best_route, best_f = None, np.inf
    iterations = 0

    while not evaluator.exhausted:
        k = min(n_ants, evaluator.remaining)
        routes = _construct(inst, tau ** alpha, rng, k, beta, kappa)
        fits = np.array([evaluator(r) for r in routes])

        i = int(np.argmin(fits))
        if fits[i] < best_f:
            best_f, best_route = fits[i], routes[i].copy()

        tau *= (1.0 - rho)                         # evaporação
        for r, f in zip(routes, fits):             # depósito das formigas
            _deposit(tau, r, 1.0 / f)
        _deposit(tau, best_route, elite_weight / best_f)   # reforço elitista
        tau_max = 1.0 / (rho * best_f)
        np.clip(tau, tau_max * tau_min_ratio, tau_max, out=tau)
        iterations += 1

    return {"iterations": iterations}
