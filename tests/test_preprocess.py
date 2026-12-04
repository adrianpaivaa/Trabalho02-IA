"""Testes do pré-processamento da Parte 1 (rodam com: pytest -q)."""
import numpy as np
import pytest

from src.supervised.evaluate import adjacent_error_share
from src.supervised.preprocess import (
    FEATURES, MIN_GAMES, MIN_MPG, POSITIONS, SEASON_MAX, SEASON_MIN, build_preprocessor, group_split, load_raw,
)


@pytest.fixture(scope="module")
def df():
    return load_raw()


def test_filtros_aplicados(df):
    assert df["season"].between(SEASON_MIN, SEASON_MAX).all()
    assert (df["g"] >= MIN_GAMES).all() and (df["mp_per_game"] >= MIN_MPG).all()
    assert (df["lg"] == "NBA").all()
    assert set(df["pos"].unique()) == set(POSITIONS)


def test_uma_linha_por_jogador_temporada(df):
    assert not df.duplicated(["season", "player_id"]).any()


def test_jogador_trocado_usa_linha_agregada(df):
    # quem mudou de time na temporada aparece só com a linha agregada (2TM, 3TM...)
    parciais = df[~df["team"].str.fullmatch(r"\dTM")]
    agregadas = df[df["team"].str.fullmatch(r"\dTM")]
    assert not set(zip(parciais["season"], parciais["player_id"])) & set(zip(agregadas["season"], agregadas["player_id"]))
    assert len(agregadas) > 0


def test_divisao_agrupada_por_jogador(df):
    tr, te = group_split(df)
    assert not set(tr["player_id"]) & set(te["player_id"])  # nenhum jogador nos dois conjuntos
    assert abs(len(te) / len(df) - 0.25) < 0.03
    for p in POSITIONS:  # estratificação aproximada por posição
        assert abs((tr["pos"] == p).mean() - (te["pos"] == p).mean()) < 0.03


def test_sem_vazamento_nos_atributos():
    usados = set(FEATURES)
    assert "pos" not in usados and "player_id" not in usados and "player" not in usados
    assert len(usados) == len(FEATURES) == 43


def test_preprocessador_nao_deixa_nan(df):
    tr, te = group_split(df)
    prep = build_preprocessor(FEATURES, scale=True).fit(tr[FEATURES])
    Z = prep.transform(te[FEATURES])
    assert Z.shape[0] == len(te) and not np.isnan(Z).any()


def test_escalonador_ajustado_so_no_treino(df):
    tr, _ = group_split(df)
    prep = build_preprocessor(FEATURES, scale=True).fit(tr[FEATURES])
    assert abs(prep.transform(tr[FEATURES])[:, 0].mean()) < 1e-6  # média ~0 no treino (por construção)


def test_altura_e_peso_em_unidades_do_si(df):
    assert df["ht_cm"].between(150, 240).all()      # ~ 4'11" a 7'10"
    assert df["wt_kg"].between(50, 170).all()       # ~ 110 a 375 lb
    assert np.allclose(df["ht_cm"], df["ht_in_in"] * 2.54)
    assert "ht_cm" in FEATURES and "wt_kg" in FEATURES and "ht_in_in" not in FEATURES


def test_erro_em_posicao_vizinha():
    cm = np.zeros((5, 5), dtype=int)
    cm[0, 1] = 3   # PG previsto como SG: vizinho
    cm[0, 4] = 1   # PG previsto como C: distante
    assert adjacent_error_share(cm) == pytest.approx(75.0)
