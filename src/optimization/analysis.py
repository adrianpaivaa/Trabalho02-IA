"""
Gera as tabelas e figuras da Parte 2 a partir de results/raw/.

Uso: python -m src.optimization.analysis
Saídas: results/tables/*.csv|*.md  e  results/figures/*.png
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from . import config
from .instances import load_instance
from .problem import evaluate

ROOT = Path(__file__).resolve().parents[2]
RAW, TAB, FIG = (ROOT / "results" / d for d in ("raw", "tables", "figures"))

ALGS = ["AG", "ACO", "CLONALG"]
# paleta categórica validada (ordem fixa) + estilo de linha como 2ª codificação
COLOR = {"AG": "#257de0", "ACO": "#f47230", "CLONALG": "#00b894"}
STYLE = {"AG": "-", "ACO": "--", "CLONALG": "-."}
INK, INK2, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK,
    "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.8, "legend.frameon": False, "figure.dpi": 150,
    "savefig.bbox": "tight",
})


def load():
    names = [s["name"] for s in config.INSTANCES]
    runs = pd.concat([pd.read_csv(RAW / f"p2_runs_{n}.csv") for n in names])
    curves = pd.concat([pd.read_csv(RAW / f"p2_curves_{n}.csv") for n in names])
    base = {n: pd.read_csv(RAW / f"p2_baselines_{n}.csv") for n in names}
    return names, runs, curves, base


def summary_table(runs: pd.DataFrame, base: dict) -> pd.DataFrame:
    rows = []
    for (inst, alg), g in runs.groupby(["instance", "algorithm"], sort=False):
        f = g["fitness"]
        q1, q3 = np.percentile(f, [25, 75])
        row = {
            "instancia": inst, "algoritmo": alg, "execucoes": len(g),
            "melhor_F": f.min(), "media_F": f.mean(), "desvio_F": f.std(ddof=1),
            "mediana_F": f.median(), "IQR_F": q3 - q1,
            "pior_F": f.max(),
            "media_distancia": g["distance"].mean(),
            "media_atraso_flex": g["lateness_soft"].mean(),
            "taxa_viaveis_%": 100 * g["feasible"].mean(),
            "avaliacoes": int(g["n_evals"].iloc[0]),
            "aval_1a_viavel_media": g["first_feasible_at"].mean(),
            "tempo_medio_s": g["time_s"].mean(),
        }
        b = base[inst]
        opt = b[b["referencia"].str.startswith("ótimo")]
        if len(opt):
            o = float(opt["fitness"].iloc[0])
            row["acertos_otimo"] = int((np.abs(f - o) < 1e-6).sum())
            row["gap_medio_%"] = 100 * (f.mean() - o) / o
        rows.append(row)
    return pd.DataFrame(rows)


def stat_tests(runs: pd.DataFrame) -> pd.DataFrame:
    """Kruskal-Wallis (3 grupos) + Mann-Whitney par a par com correção de Holm."""
    rows = []
    for inst, g in runs.groupby("instance", sort=False):
        groups = {a: g.loc[g.algorithm == a, "fitness"].values for a in ALGS}
        try:
            kw = stats.kruskal(*groups.values()).pvalue
        except ValueError:          # todos os valores idênticos
            kw = 1.0
        pairs = [("AG", "ACO"), ("AG", "CLONALG"), ("ACO", "CLONALG")]
        ps = []
        for a, b in pairs:
            if np.ptp(np.concatenate([groups[a], groups[b]])) == 0:
                ps.append(1.0)
            else:
                ps.append(stats.mannwhitneyu(groups[a], groups[b],
                                             alternative="two-sided").pvalue)
        order = np.argsort(ps)                 # Holm
        adj = np.empty(3)
        running = 0.0
        for k, i in enumerate(order):
            running = max(running, min(1.0, (3 - k) * ps[i]))
            adj[i] = running
        for (a, b), p, pa in zip(pairs, ps, adj):
            rows.append({"instancia": inst, "kruskal_wallis_p": kw,
                         "par": f"{a} x {b}",
                         "mediana_a": np.median(groups[a]),
                         "mediana_b": np.median(groups[b]),
                         "mann_whitney_p": p, "p_holm": pa,
                         "diferenca_significativa_5%": pa < 0.05})
    return pd.DataFrame(rows)


def fig_convergence(names, curves, base):
    fig, axes = plt.subplots(1, len(names), figsize=(4.6 * len(names), 3.8))
    for ax, name in zip(axes, names):
        c = curves[curves.instance == name]
        for alg in ALGS:
            piv = c[c.algorithm == alg].pivot(index="evals", columns="seed",
                                              values="best_fitness")
            x = piv.index.values
            med = piv.median(axis=1).values
            q1, q3 = piv.quantile(0.25, axis=1).values, piv.quantile(0.75, axis=1).values
            ax.fill_between(x, q1, q3, color=COLOR[alg], alpha=0.15, linewidth=0)
            ax.plot(x, med, STYLE[alg], color=COLOR[alg], lw=2, label=alg)
        b = base[name]
        ref = b[b.referencia.str.startswith("rota de ref")]["fitness"].iloc[0]
        ax.axhline(ref, color=INK2, lw=1, ls=":")
        ax.annotate("rota de referência", (x[-1], ref), xytext=(0, 3),
                    textcoords="offset points", ha="right", va="bottom",
                    color=INK2, fontsize=8)
        opt = b[b.referencia.str.startswith("ótimo")]
        if len(opt):
            o = opt["fitness"].iloc[0]
            ax.axhline(o, color=INK, lw=1, ls=(0, (4, 2)))
            ax.annotate("ótimo exato", (x[-1], o), xytext=(0, -3),
                        textcoords="offset points", ha="right", va="top",
                        color=INK, fontsize=8)
        ax.set_yscale("log")
        ax.set_title(f"{name} (n = {name.split('n')[-1]})", color=INK)
        ax.set_xlabel("avaliações da função objetivo")
        ax.set_ylabel("melhor F até o momento (u.d., escala log)")
    axes[0].legend(loc="upper right")
    fig.suptitle("Convergência: mediana de 10 execuções (faixa = intervalo interquartil)",
                 color=INK, y=1.02)
    fig.savefig(FIG / "p2_convergencia.png")
    plt.close(fig)

    # versão ampliada do trecho final (escala linear, só soluções viáveis)
    fig, axes = plt.subplots(1, len(names), figsize=(4.6 * len(names), 3.8))
    for ax, name in zip(axes, names):
        c = curves[curves.instance == name]
        for alg in ALGS:
            piv = c[c.algorithm == alg].pivot(index="evals", columns="seed",
                                              values="best_feasible_cost")
            med = piv.median(axis=1)
            ax.plot(piv.index, med, STYLE[alg], color=COLOR[alg], lw=2, label=alg)
        b = base[name]
        ref = b[b.referencia.str.startswith("rota de ref")]["custo"].iloc[0]
        ax.axhline(ref, color=INK2, lw=1, ls=":", label="rota de referência")
        opt = b[b.referencia.str.startswith("ótimo")]
        if len(opt):
            ax.axhline(opt["custo"].iloc[0], color=INK, lw=1, ls=(0, (4, 2)),
                       label="ótimo exato")
        lo = c[c.evals > c.evals.max() * 0.2]["best_feasible_cost"].min()
        ax.set_ylim(lo * 0.95, ref * 1.6)
        ax.set_title(f"{name}", color=INK)
        ax.set_xlabel("avaliações da função objetivo")
        ax.set_ylabel("melhor custo viável C (u.d., mediana)")
    axes[0].legend(loc="upper right", fontsize=8)
    fig.suptitle("Convergência do custo original entre soluções viáveis",
                 color=INK, y=1.02)
    fig.savefig(FIG / "p2_convergencia_viaveis.png")
    plt.close(fig)


def fig_boxplots(names, runs, base):
    fig, axes = plt.subplots(1, len(names), figsize=(4.6 * len(names), 3.6))
    rng = np.random.default_rng(0)
    for ax, name in zip(axes, names):
        g = runs[runs.instance == name]
        data = [g.loc[g.algorithm == a, "fitness"].values for a in ALGS]
        bp = ax.boxplot(data, widths=0.5, patch_artist=True, showfliers=False,
                        medianprops={"color": INK, "lw": 1.5})
        for patch, alg in zip(bp["boxes"], ALGS):
            patch.set_facecolor(COLOR[alg] + "40")
            patch.set_edgecolor(COLOR[alg])
        for i, (alg, d) in enumerate(zip(ALGS, data), start=1):
            ax.scatter(i + rng.uniform(-0.12, 0.12, len(d)), d, s=18,
                       color=COLOR[alg], edgecolor="white", linewidth=0.8, zorder=3)
        ax.set_xticks(range(1, 4), ALGS)
        b = base[name]
        opt = b[b.referencia.str.startswith("ótimo")]
        if len(opt):
            ax.axhline(opt["fitness"].iloc[0], color=INK, lw=1, ls=(0, (4, 2)))
            ax.annotate("ótimo exato", (3.45, opt["fitness"].iloc[0]),
                        xytext=(0, 3), textcoords="offset points", ha="right",
                        fontsize=8, color=INK)
        ax.set_title(name, color=INK)
        ax.set_ylabel("F final (u.d.; = custo C se viável)")
        ax.grid(axis="x", visible=False)
    fig.suptitle("Distribuição do melhor valor final em 10 execuções", color=INK, y=1.02)
    fig.savefig(FIG / "p2_boxplot_final.png")
    plt.close(fig)


def fig_best_routes(names, runs):
    for name in names:
        inst = load_instance(name)
        g = runs[runs.instance == name].sort_values("fitness")
        best = g.iloc[0]
        route = [int(c) for c in best["route"].split()]
        ev = evaluate(inst, route)
        path = [0] + route + [0]
        xy = inst.coords[path]
        fig, ax = plt.subplots(figsize=(5.2, 5.2))
        ax.plot(xy[:, 0], xy[:, 1], "-", color=COLOR[best["algorithm"]], lw=1.2,
                zorder=1)
        m = inst.mandatory
        ax.scatter(inst.coords[1:][~m[1:], 0], inst.coords[1:][~m[1:], 1], s=28,
                   color="white", edgecolor=INK, zorder=2, label="janela flexível")
        ax.scatter(inst.coords[m, 0], inst.coords[m, 1], s=40, marker="s",
                   color=INK, zorder=3, label="obrigatória (janela rígida)")
        ax.scatter(*inst.coords[0], s=120, marker="*", color="#f2a600",
                   edgecolor=INK, zorder=4, label="depósito")
        if inst.n <= 50:
            for c in range(1, inst.n + 1):
                ax.annotate(str(c), inst.coords[c], xytext=(3, 3),
                            textcoords="offset points", fontsize=6, color=INK2)
        ax.set_aspect("equal")
        ax.set_xlabel("x (u.d.)")
        ax.set_ylabel("y (u.d.)")
        ax.set_title(f"{name}: melhor rota ({best['algorithm']}, semente "
                     f"{best['seed']})\ndistância = {ev.distance:.1f}, atraso flexível = "
                     f"{ev.lateness_soft:.1f}, viável = {'sim' if ev.feasible else 'não'}",
                     color=INK, fontsize=9)
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=3, fontsize=8)
        fig.savefig(FIG / f"p2_melhor_rota_{name}.png")
        plt.close(fig)


def to_md(df: pd.DataFrame, floatfmt=".2f") -> str:
    df = df.copy()
    for c in df.columns:
        if df[c].dtype.kind == "f":
            df[c] = df[c].map(lambda v: "" if pd.isna(v) else f"{v:{floatfmt}}")
    head = "| " + " | ".join(df.columns) + " |"
    sep = "|" + "---|" * len(df.columns)
    body = ["| " + " | ".join(str(v) for v in r) + " |" for r in df.values]
    return "\n".join([head, sep, *body])


def main():
    TAB.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    names, runs, curves, base = load()

    summ = summary_table(runs, base)
    summ.to_csv(TAB / "p2_resumo_metaheuristicas.csv", index=False)
    tests = stat_tests(runs)
    tests.to_csv(TAB / "p2_testes_estatisticos.csv", index=False)
    allbase = pd.concat([b.assign(instancia=n) for n, b in base.items()])
    allbase = allbase[["instancia", "referencia", "custo", "fitness", "viavel"]]
    allbase.to_csv(TAB / "p2_referencias.csv", index=False)
    runs.drop(columns="route").to_csv(TAB / "p2_todas_execucoes.csv", index=False)
    # melhor solução de cada algoritmo em cada instância (saída exigida no 4.3)
    best = (runs.sort_values(["instance", "algorithm", "fitness", "seed"])
                .groupby(["instance", "algorithm"], sort=False).head(1)
                [["instance", "algorithm", "seed", "cost", "distance",
                  "lateness_soft", "feasible", "route"]])
    best.to_csv(TAB / "p2_melhores_solucoes.csv", index=False)

    md = ["# Resultados da Parte 2 (gerado por analysis.py)\n",
          "## Meta-heurísticas (10 execuções por algoritmo e instância)\n",
          to_md(summ), "\n## Referências simples\n", to_md(allbase),
          "\n## Melhor solução de cada algoritmo (rota = ordem de visita após o depósito 0)\n",
          to_md(best),
          "\n## Testes estatísticos (Kruskal-Wallis e Mann-Whitney/Holm sobre F)\n",
          to_md(tests, ".4g")]
    calib = TAB / "p2_calibracao.csv"
    if calib.exists():
        md += ["\n## Calibração piloto (sementes 998 e 999)\n",
               to_md(pd.read_csv(calib), ".1f")]
    (TAB / "p2_resultados.md").write_text("\n".join(md) + "\n")

    fig_convergence(names, curves, base)
    fig_boxplots(names, runs, base)
    fig_best_routes(names, runs)
    print((TAB / "p2_resultados.md").read_text())


if __name__ == "__main__":
    main()
