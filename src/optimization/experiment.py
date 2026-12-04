"""
Executa o protocolo experimental da Parte 2:
3 algoritmos x 3 instâncias x 10 sementes, com o MESMO orçamento de
avaliações da função objetivo por instância.

Uso (a partir da raiz do repositório):
    python -m src.optimization.experiment                 # tudo
    python -m src.optimization.experiment --instances tsptw_n10 --seeds 0 1
    python -m src.optimization.experiment --quick         # teste rápido (orçamento/10)

Saídas:
    results/raw/p2_runs_<instancia>.csv     uma linha por execução
    results/raw/p2_curves_<instancia>.csv   curvas de convergência amostradas
    results/raw/p2_baselines_<instancia>.csv
    results/raw/p2_log_experimento.txt   ambiente + uma linha por execução
"""
from __future__ import annotations

import argparse
import platform
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import config
from .baselines import baseline_table, brute_force
from .genetic import run_ga
from .immune import run_clonalg
from .instances import load_instance
from .problem import Evaluator, evaluate
from .swarm import run_aco

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "results" / "raw"

ALGORITHMS = {
    "AG": (run_ga, config.GA_PARAMS),
    "ACO": (run_aco, config.ACO_PARAMS),
    "CLONALG": (run_clonalg, config.CLONALG_PARAMS),
}
CURVE_POINTS = 300


def run_one(inst, alg: str, seed: int, budget: int):
    fn, params = ALGORITHMS[alg]
    rng = np.random.default_rng(seed)
    ev = Evaluator(inst, budget)
    t0 = time.perf_counter()
    info = fn(ev, rng, **params)
    elapsed = time.perf_counter() - t0
    best = evaluate(inst, ev.best_route)   # reavaliação independente da melhor
    assert abs(best.fitness - ev.best_fitness) < 1e-6
    row = {
        "instance": inst.name, "algorithm": alg, "seed": seed,
        "budget": budget, "n_evals": ev.n_evals,
        "iterations": info["iterations"], "time_s": round(elapsed, 3),
        "fitness": best.fitness, "cost": best.cost,
        "distance": best.distance, "lateness_soft": best.lateness_soft,
        "lateness_hard": best.lateness_hard, "n_late_hard": best.n_late_hard,
        "n_late_soft": best.n_late_soft, "feasible": best.feasible,
        "first_feasible_at": ev.first_feasible_at,
        "route": " ".join(map(str, ev.best_route)),
    }
    idx = np.unique(np.linspace(0, budget - 1, CURVE_POINTS).astype(int))
    curve = pd.DataFrame({
        "instance": inst.name, "algorithm": alg, "seed": seed,
        "evals": idx + 1, "best_fitness": ev.history[idx],
        "best_feasible_cost": ev.history_feasible[idx]})
    return row, curve


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--instances", nargs="*",
                    default=[s["name"] for s in config.INSTANCES])
    ap.add_argument("--algorithms", nargs="*", default=list(ALGORITHMS))
    ap.add_argument("--seeds", nargs="*", type=int, default=config.SEEDS)
    ap.add_argument("--quick", action="store_true",
                    help="orçamento dividido por 10 (só para testar)")
    args = ap.parse_args(argv)
    RAW.mkdir(parents=True, exist_ok=True)
    log = open(RAW / ("p2_log_experimento_quick.txt" if args.quick
                      else "p2_log_experimento.txt"), "w", encoding="utf-8")

    def say(msg):
        print(msg, flush=True)
        log.write(msg + "\n")

    say(f"Python {platform.python_version()} | numpy {np.__version__} | "
        f"{platform.platform()} | {platform.processor() or platform.machine()}")
    for name in args.instances:
        inst = load_instance(name)
        budget = config.BUDGET[name] // (10 if args.quick else 1)

        base = baseline_table(inst)
        if inst.n <= 10:
            route, f, total = brute_force(inst)
            ev = evaluate(inst, route)
            base.append({"referencia": f"ótimo exato (força bruta, {total} rotas)",
                         "custo": ev.cost, "fitness": ev.fitness,
                         "viavel": "sim" if ev.feasible else "não"})
        suffix = "_quick" if args.quick else ""
        pd.DataFrame(base).to_csv(RAW / f"p2_baselines_{name}{suffix}.csv", index=False)

        rows, curves = [], []
        for alg in args.algorithms:
            for seed in args.seeds:
                row, curve = run_one(inst, alg, seed, budget)
                rows.append(row)
                curves.append(curve)
                say(f"{name:11s} {alg:8s} seed={seed:2d} F={row['fitness']:10.2f} "
                    f"custo={row['cost']:9.2f} viável={row['feasible']!s:5s} "
                    f"t={row['time_s']:6.2f}s evals={row['n_evals']}")
        pd.DataFrame(rows).to_csv(RAW / f"p2_runs_{name}{suffix}.csv", index=False)
        pd.concat(curves).to_csv(RAW / f"p2_curves_{name}{suffix}.csv", index=False)
    log.close()


if __name__ == "__main__":
    main()
