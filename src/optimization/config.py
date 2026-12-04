"""
Configuração experimental da Parte 2, fixada ANTES de rodar os experimentos
(instâncias, orçamentos, sementes e hiperparâmetros).
"""

# Instâncias (geradas por instances.py a partir destas sementes)
# width = meia-largura média da janela como fração da duração da rota de
# referência; mandatory_frac = fração de cidades com janela rígida.
WINDOW_WIDTH = 0.20
MANDATORY_FRAC = 0.25
INSTANCES = [
    {"name": "tsptw_n10", "n": 10, "seed": 101},    # pequena: ótimo por força bruta
    {"name": "tsptw_n50", "n": 50, "seed": 202},
    {"name": "tsptw_n100", "n": 100, "seed": 303},
]

# Sementes usadas SOMENTE na calibração piloto (calibration.py),
# diferentes das sementes dos experimentos finais.
PILOT_SEEDS = [998, 999]

# Orçamento comum de avaliações da função objetivo POR EXECUÇÃO
BUDGET = {"tsptw_n10": 5_000, "tsptw_n50": 25_000, "tsptw_n100": 50_000}

# 10 execuções independentes por algoritmo e instância
SEEDS = list(range(10))

# Hiperparâmetros (iguais para todas as instâncias)
# (valores escolhidos na calibração piloto -- ver calibration.py)
GA_PARAMS = {
    "pop_size": 50,
    "tournament_k": 5,
    "crossover": "LOX",        # Linear Order Crossover ("OX" também disponível)
    "crossover_rate": 0.9,
    "mutation_rate": 0.5,      # prob. de aplicar mutação ao filho
    "elitism": 2,
}

ACO_PARAMS = {
    "n_ants": 20,
    "alpha": 1.0,              # peso do feromônio
    "beta": 3.0,               # peso da informação heurística
    "rho": 0.1,                # taxa de evaporação
    "kappa": 0.0,              # peso da folga da janela na heurística (0 = desligado;
                               # a calibração mostrou que 0.5 piorava o ACO)
    "elite_weight": 5.0,       # reforço extra da melhor rota global (EAS)
    "tau_min_ratio": 0.01,     # tau_min = tau_max * ratio (evita estagnação)
}

CLONALG_PARAMS = {
    "pop_size": 50,            # N anticorpos
    "n_select": 10,            # n melhores selecionados para clonagem
    "clone_factor": 0.5,       # beta: Nc_i = round(beta * N / i)
    "mutation_decay": 3.0,     # rho: taxa = exp(-rho * afinidade_normalizada)
    "max_mutations": 5,        # máx. de operações de hipermutação por clone
    "n_replace": 5,            # d piores substituídos por aleatórios a cada geração
}
