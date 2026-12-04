"""Análise exploratória (EDA) da base NBA. Gera figuras em results/figures/ e imprime no terminal os números da análise.

Uso (a partir da raiz do repositório):
    python -m src.supervised.eda
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from src.supervised.preprocess import (
    FEATURES, MIN_GAMES, MIN_MPG, PER_GAME_CSV, POSITIONS, ROOT, SEASON_MAX, SEASON_MIN, group_split, load_raw,
)

FIG = ROOT / "results" / "figures"
COLORS = dict(zip(POSITIONS, ["#4c72b0", "#55a868", "#c44e52", "#8172b3", "#dd8452"]))


def funil(pg: pd.DataFrame) -> pd.DataFrame:
    """Quantas linhas sobram após cada filtro (rastreabilidade das decisões)."""
    etapas = [("Linhas brutas (Player Per Game)", pg)]
    d = pg[pg["lg"] == "NBA"]; etapas.append(("Somente NBA (sem ABA/BAA)", d))
    d = d[d["season"].between(SEASON_MIN, SEASON_MAX)]; etapas.append((f"Temporadas {SEASON_MIN}-{SEASON_MAX}", d))
    d = d[d["pos"].isin(POSITIONS)]; etapas.append(("Posição preenchida", d))
    agg = d["team"].str.fullmatch(r"\dTM")
    tem = d.assign(a=agg).groupby(["season", "player_id"])["a"].transform("any")
    d = d[agg | ~tem]; etapas.append(("Uma linha por jogador-temporada", d))
    d = d[(d["g"] >= MIN_GAMES) & (d["mp_per_game"] >= MIN_MPG)]
    etapas.append((f">= {MIN_GAMES} jogos e >= {MIN_MPG:g} min/jogo", d))
    return pd.DataFrame({"etapa": [e for e, _ in etapas], "linhas": [len(x) for _, x in etapas],
                         "jogadores": [x["player_id"].nunique() for _, x in etapas]})


def main() -> None:
    FIG.mkdir(parents=True, exist_ok=True)

    df = load_raw()
    print("Funil de filtros:\n", funil(pd.read_csv(PER_GAME_CSV)).to_string(index=False))

    # ---- Resumo: tamanho, duplicidades, divisão e (para a limitação de era) média de arremessos de 3 -----
    treino, teste = group_split(df)
    resumo = {
        "linhas_finais (jogador-temporada)": len(df),
        "jogadores_distintos": df["player_id"].nunique(),
        "temporadas": f"{df['season'].min()}-{df['season'].max()}",
        "atributos (todos numéricos)": len(FEATURES),
        "linhas_duplicadas": int(df.duplicated(["season", "player_id"]).sum()),
        "treino (linhas / jogadores)": f"{len(treino)} / {treino['player_id'].nunique()}",
        "teste (linhas / jogadores)": f"{len(teste)} / {teste['player_id'].nunique()}",
        "jogadores_em_treino_e_teste": len(set(treino["player_id"]) & set(teste["player_id"])),
        "tentativas_de_3_por_jogo, media 1980-1989": round(df.loc[df["season"] < 1990, "x3pa_per_game"].mean(), 2),
        "tentativas_de_3_por_jogo, media 2020-2026": round(df.loc[df["season"] >= 2020, "x3pa_per_game"].mean(), 2),
    }
    print("\nResumo:\n", pd.Series(resumo).to_string())

    # ---- Alvo ------------------------------------------------------------------------------------
    dist = df["pos"].value_counts().reindex(POSITIONS)
    print("\nDistribuição da posição (%):\n", (100 * dist / dist.sum()).round(2).to_string())
    fig, ax = plt.subplots(figsize=(5.5, 3.6))
    ax.bar(POSITIONS, dist.values, color=[COLORS[p] for p in POSITIONS])
    for i, v in enumerate(dist.values):
        ax.text(i, v, f"{100 * v / dist.sum():.1f}%", ha="center", va="bottom", fontsize=8)
    ax.set(title="Distribuição da posição (alvo)", xlabel="Posição", ylabel="Nº de jogador-temporadas")
    fig.tight_layout()
    fig.savefig(FIG / "eda_alvo.png", dpi=150)
    plt.close(fig)

    # ---- Ausentes e extremos ------------------------------------------------------------------------
    aus = df[FEATURES].isna().mean().mul(100).round(2)
    print("\nAusentes (%):\n", aus[aus > 0].to_string())

    q1, q3 = df[FEATURES].quantile(.25), df[FEATURES].quantile(.75)
    iqr = q3 - q1
    out = (((df[FEATURES] < q1 - 1.5 * iqr) | (df[FEATURES] > q3 + 1.5 * iqr)).mean() * 100).round(1)
    print("\nAtributos com mais de 5% de outliers (regra de 1,5 x IQR), em %:\n",
          out[out > 5].sort_values(ascending=False).to_string())

    # ---- Como as posições se separam nos atributos mais informativos ----------------------------------
    mostrar = [("ht_cm", "Altura (cm)"), ("wt_kg", "Peso (kg)"), ("trb_per_game", "Rebotes por jogo"),
               ("ast_per_game", "Assistências por jogo"), ("blk_per_game", "Tocos por jogo"),
               ("x3pa_per_game", "Tentativas de 3 por jogo")]
    fig, axes = plt.subplots(2, 3, figsize=(11, 6))
    for ax, (c, t) in zip(axes.ravel(), mostrar):
        data = [df.loc[df["pos"] == p, c].dropna() for p in POSITIONS]
        bp = ax.boxplot(data, tick_labels=POSITIONS, patch_artist=True, showfliers=False)
        for patch, p in zip(bp["boxes"], POSITIONS):
            patch.set_facecolor(COLORS[p]); patch.set_alpha(0.75)
        ax.set(title=t, xlabel="Posição", ylabel=t)
    fig.suptitle("Como as posições se separam em alguns atributos (outliers omitidos no gráfico)", y=1.0)
    fig.tight_layout()
    fig.savefig(FIG / "eda_posicao_vs_atributos.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
