"""Carga, filtros e pré-processamento da base NBA (Parte 1).

Divisão treino/teste e validação cruzada agrupadas por jogador, para evitar vazamento.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
PER_GAME_CSV = RAW / "Player Per Game.csv"
ADVANCED_CSV = RAW / "Advanced.csv"
CAREER_CSV = RAW / "Player Career Info.csv"

SEED = 42
SEASON_MIN, SEASON_MAX = 1980, 2026
MIN_GAMES, MIN_MPG = 20, 10.0
POSITIONS = ["PG", "SG", "SF", "PF", "C"]  # ordem "natural" da quadra (usada nos gráficos)

# --- Grupos de atributos ------------------------------------------------------
PER_GAME = [
    "age", "mp_per_game", "start_rate",
    "fga_per_game", "fg_percent", "x3pa_per_game", "x3p_percent", "x2pa_per_game", "x2p_percent",
    "e_fg_percent", "fta_per_game", "ft_percent",
    "orb_per_game", "drb_per_game", "trb_per_game", "ast_per_game", "stl_per_game",
    "blk_per_game", "tov_per_game", "pf_per_game", "pts_per_game",
]
ADVANCED = [
    "per", "ts_percent", "x3p_ar", "f_tr", "orb_percent", "drb_percent", "trb_percent",
    "ast_percent", "stl_percent", "blk_percent", "tov_percent", "usg_percent",
    "ows", "dws", "ws", "ws_48", "obpm", "dbpm", "bpm", "vorp",
]
BODY = ["ht_cm", "wt_kg"]  # altura (cm) e peso (kg), convertidos de polegadas e libras em load_raw()
IN_TO_CM, LB_TO_KG = 2.54, 0.45359237

# 43 atributos: médias por jogo, avançadas, altura e peso
FEATURES = PER_GAME + ADVANCED + BODY


def load_raw() -> pd.DataFrame:
    """Lê e junta Per Game + Advanced + altura/peso, filtrando como descrito no módulo."""
    pg = pd.read_csv(PER_GAME_CSV)
    adv = pd.read_csv(ADVANCED_CSV)
    ci = pd.read_csv(CAREER_CSV)

    key = ["season", "lg", "player_id", "team"]
    adv = adv.drop(columns=["player", "age", "pos", "g", "gs"])
    df = pg.merge(adv, on=key, how="inner", validate="one_to_one")
    df = df.merge(ci[["player_id", "ht_in_in", "wt"]], on="player_id", how="left", validate="many_to_one")

    df = df[(df["lg"] == "NBA") & df["season"].between(SEASON_MIN, SEASON_MAX) & df["pos"].isin(POSITIONS)]

    # uma linha por jogador-temporada: preferir a linha agregada (2TM, 3TM...) quando existe
    agregada = df["team"].str.fullmatch(r"\dTM")
    tem_agregada = df.assign(a=agregada).groupby(["season", "player_id"])["a"].transform("any")
    df = df[agregada | ~tem_agregada]

    df = df[(df["g"] >= MIN_GAMES) & (df["mp_per_game"] >= MIN_MPG)].copy()
    df["start_rate"] = df["gs"] / df["g"]  # fração dos jogos como titular
    df["ht_cm"] = df["ht_in_in"] * IN_TO_CM  # a base traz altura em polegadas e peso em libras
    df["wt_kg"] = df["wt"] * LB_TO_KG
    return df.sort_values(["season", "player_id"]).reset_index(drop=True)


def group_split(df: pd.DataFrame, n_splits: int = 4):
    """Treino/teste (75/25) estratificado por posição e agrupado por jogador."""
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=SEED)
    tr, te = next(sgkf.split(df, df["pos"], groups=df["player_id"]))
    return df.iloc[tr].reset_index(drop=True), df.iloc[te].reset_index(drop=True)


def cv_splitter(n_splits: int = 5) -> StratifiedGroupKFold:
    """Validação cruzada do treino: estratificada por posição e agrupada por jogador."""
    return StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=SEED)


def build_preprocessor(columns: list[str], scale: bool) -> ColumnTransformer:
    """Imputação pela mediana com indicador de ausência; padroniza se scale=True (KNN e SVM)."""
    steps = [("imp", SimpleImputer(strategy="median", add_indicator=True))]
    if scale:
        steps.append(("sc", StandardScaler()))
    return ColumnTransformer([("num", Pipeline(steps), columns)])


def prepare():
    """Retorna (X_train, y_train, groups_train, X_test, y_test, train_df, test_df)."""
    train, test = group_split(load_raw())
    return (train[FEATURES], train["pos"], train["player_id"], test[FEATURES], test["pos"], train, test)
