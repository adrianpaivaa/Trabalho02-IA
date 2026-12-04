"""
Calibração piloto (feita ANTES dos experimentos finais).

Testa poucas configurações de cada algoritmo nas instâncias n50 e n100,
com sementes de calibração (config.PILOT_SEEDS), diferentes das sementes
dos experimentos finais, e com o mesmo orçamento. Serve para justificar
os hiperparâmetros de config.py -- inclusive a troca do OX pelo LOX no AG.

Uso: python -m src.optimization.calibration
Saída: results/tables/p2_calibracao.csv
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from . import config
from .genetic import run_ga
from .immune import run_clonalg
from .instances import load_instance
from .problem import Evaluator
from .swarm import run_aco

ROOT = Path(__file__).resolve().parents[2]

GA, ACO, CL = config.GA_PARAMS, config.ACO_PARAMS, config.CLONALG_PARAMS
GRID = [
    ("AG", run_ga, "OX, pop=100, pm=0.3, k=3",
     {**GA, "crossover": "OX", "pop_size": 100, "mutation_rate": 0.3, "tournament_k": 3}),
    ("AG", run_ga, "OX, pop=50, pm=0.5, k=5", {**GA, "crossover": "OX"}),
    ("AG", run_ga, "LOX, pop=100, pm=0.3, k=3",
     {**GA, "pop_size": 100, "mutation_rate": 0.3, "tournament_k": 3}),
    ("AG", run_ga, "LOX, pop=50, pm=0.5, k=5 (escolhida)", GA),
    ("ACO", run_aco, "beta=3, kappa=0.5 (heurística com folga da janela)",
     {**ACO, "kappa": 0.5}),
    ("ACO", run_aco, "beta=3, kappa=0 (escolhida)", ACO),
    ("ACO", run_aco, "beta=2, kappa=0", {**ACO, "beta": 2.0}),
    ("ACO", run_aco, "beta=5, kappa=0", {**ACO, "beta": 5.0}),
    ("ACO", run_aco, "beta=3, kappa=0, rho=0.2", {**ACO, "rho": 0.2}),
    ("CLONALG", run_clonalg, "M=5, beta=0.5 (escolhida)", CL),
    ("CLONALG", run_clonalg, "M=2, beta=0.5", {**CL, "max_mutations": 2}),
    ("CLONALG", run_clonalg, "M=10, beta=0.5", {**CL, "max_mutations": 10}),
]


def main():
    rows = []
    for name in ["tsptw_n50", "tsptw_n100"]:
        inst = load_instance(name)
        for alg, fn, label, params in GRID:
            fits, feas = [], []
            for seed in config.PILOT_SEEDS:
                ev = Evaluator(inst, config.BUDGET[name])
                fn(ev, np.random.default_rng(seed), **params)
                fits.append(ev.best_eval.fitness)
                feas.append(ev.best_eval.feasible)
            rows.append({"instancia": name, "algoritmo": alg, "configuracao": label,
                         "F_media": round(float(np.mean(fits)), 1),
                         "F_por_semente": " / ".join(f"{f:.1f}" for f in fits),
                         "viaveis": f"{sum(feas)}/{len(feas)}"})
            print(rows[-1], flush=True)
    out = ROOT / "results" / "tables"
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out / "p2_calibracao.csv", index=False)


if __name__ == "__main__":
    main()
