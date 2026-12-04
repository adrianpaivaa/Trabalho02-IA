"""Figuras da Árvore de Decisão: versão simplificada (legível, profundidade 3) e versão completa (PDF).

A árvore escolhida pela busca de hiperparâmetros (profundidade 8, 122 folhas) é o modelo da tabela de
resultados. Por ser grande demais para ler, a figura do relatório é uma árvore SEPARADA de profundidade 3
(8 folhas), treinada com o mesmo pré-processamento, que mostra o raciocínio geral. A figura informa o
quanto ela perde em relação à árvore completa.
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import f1_score
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier, plot_tree

from src.supervised.preprocess import FEATURES, SEED, build_preprocessor

CORES = {"PG": "#4c72b0", "SG": "#55a868", "SF": "#c44e52", "PF": "#8172b3", "C": "#dd8452"}
# nome legível, unidade e casas decimais para escrever as perguntas da árvore
NOMES = {
    "ht_cm": ("Altura", " cm", 0), "wt_kg": ("Peso", " kg", 0),
    "ast_percent": ("% de assistências", "", 1), "trb_percent": ("% de rebotes", "", 1),
    "orb_percent": ("% de rebotes ofensivos", "", 1), "drb_percent": ("% de rebotes defensivos", "", 1),
    "blk_percent": ("% de tocos", "", 1), "stl_percent": ("% de roubos", "", 1),
    "x3pa_per_game": ("Tentativas de 3 por jogo", "", 2), "ast_per_game": ("Assistências por jogo", "", 1),
    "trb_per_game": ("Rebotes por jogo", "", 1), "blk_per_game": ("Tocos por jogo", "", 1),
}


def _pergunta(feature: str, limiar: float) -> str:
    nome, unid, casas = NOMES.get(feature, (feature, "", 2))
    return f"{nome} ≤ {limiar:.{casas}f}{unid}?".replace(".", ",")


def _contagens(t, no: int) -> np.ndarray:
    v = t.value[no][0]
    return v * t.n_node_samples[no] if v.sum() <= 1.0001 else v  # versões do sklearn guardam contagens ou proporções


def arvore_simplificada(X_tr, y_tr, g_tr, X_te, y_te, cv, f1_teste_completa: float, path) -> dict:
    """Treina uma árvore de profundidade 3 e a desenha inteira, com perguntas em português."""
    pipe = Pipeline([("prep", build_preprocessor(FEATURES, False)),
                     ("clf", DecisionTreeClassifier(criterion="entropy", max_depth=3, min_samples_leaf=50,
                                                    random_state=SEED))])
    cv_f1 = cross_val_score(pipe, X_tr, y_tr, groups=g_tr, cv=cv, scoring="f1_macro", n_jobs=-1).mean()
    pipe.fit(X_tr, y_tr)
    teste_f1 = f1_score(y_te, pipe.predict(X_te), average="macro")

    clf = pipe.named_steps["clf"]
    t = clf.tree_
    nomes = [n.replace("num__", "") for n in pipe.named_steps["prep"].get_feature_names_out()]
    classes = list(clf.classes_)

    pos, cont = {}, [0]

    def layout(no: int, prof: int) -> float:
        if t.children_left[no] == -1:
            x = float(cont[0]); cont[0] += 1
        else:
            x = (layout(t.children_left[no], prof + 1) + layout(t.children_right[no], prof + 1)) / 2
        pos[no] = (x, -float(prof))
        return x

    layout(0, 0)

    fig, ax = plt.subplots(figsize=(17, 7.6))
    for no, (x, y) in pos.items():
        if t.children_left[no] == -1:
            continue
        for filho, rotulo, dx in ((t.children_left[no], "sim", -0.12), (t.children_right[no], "não", 0.12)):
            xf, yf = pos[filho]
            ax.annotate("", xy=(xf, yf + 0.2), xytext=(x, y - 0.2), arrowprops=dict(arrowstyle="->", color="#555"))
            ax.text((x + xf) / 2 + dx, (y + yf) / 2 + 0.05, rotulo, fontsize=11, color="#333", ha="center",
                    fontweight="bold", bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none"))

    for no, (x, y) in pos.items():
        n = int(t.n_node_samples[no])
        if t.children_left[no] == -1:
            c = _contagens(t, no)
            k = int(np.argmax(c))
            texto = f"Prevê: {classes[k]}\n{100 * c[k] / c.sum():.0f}% dos {n:,}\njogadores são {classes[k]}".replace(",", ".")
            ax.text(x, y, texto, ha="center", va="center", fontsize=10.5, fontweight="bold",
                    bbox=dict(boxstyle="round,pad=0.4", fc=CORES[classes[k]], ec="#333", alpha=0.65))
        else:
            texto = _pergunta(nomes[t.feature[no]], t.threshold[no]) + f"\n({n:,} jogadores)".replace(",", ".")
            ax.text(x, y, texto, ha="center", va="center", fontsize=10.5,
                    bbox=dict(boxstyle="round,pad=0.4", fc="#f2f2f2", ec="#333"))

    ax.set(xlim=(-0.7, cont[0] - 0.3), ylim=(-3.6, 0.55))
    ax.axis("off")
    ax.set_title("Árvore de Decisão simplificada (profundidade 3, 8 folhas)", fontsize=15, pad=8)
    def v(x: float) -> str:  # número com vírgula decimal
        return f"{x:.3f}".replace(".", ",")

    nota = (f"Como ler: comece no topo e responda a pergunta de cada caixa; 'sim' desce pela esquerda e 'não' pela direita; "
            f"a caixa colorida no fim é a posição prevista.\nF1 macro desta versão simplificada: {v(cv_f1)} na validação "
            f"cruzada e {v(teste_f1)} no teste. A árvore completa escolhida (profundidade 8, 122 folhas) tem "
            f"{v(f1_teste_completa)} no teste.")
    fig.text(0.5, 0.02, nota, ha="center", fontsize=10, color="#333")
    fig.subplots_adjust(top=0.92, bottom=0.12, left=0.01, right=0.99)
    fig.savefig(path, dpi=140)
    plt.close(fig)
    print(f"árvore simplificada (profundidade 3): cv_f1={cv_f1:.4f}  teste_f1={teste_f1:.4f}", flush=True)
    return {"cv_f1": cv_f1, "teste_f1": teste_f1}


def arvore_completa(tree: Pipeline, path) -> None:
    """Desenha a árvore selecionada INTEIRA (todos os níveis) em PDF vetorial, para dar zoom."""
    clf = tree.named_steps["clf"]
    nomes = [n.replace("num__", "") for n in tree.named_steps["prep"].get_feature_names_out()]
    fig, ax = plt.subplots(figsize=(max(24.0, 0.6 * clf.get_n_leaves()), 3.4 * clf.get_depth()))
    plot_tree(clf, feature_names=nomes, class_names=list(clf.classes_), filled=True, rounded=True, impurity=False,
              fontsize=7, ax=ax)
    ax.set_title(f"Árvore de Decisão selecionada, completa: profundidade {clf.get_depth()}, {clf.get_n_leaves()} folhas; "
                 "'value' na ordem [C, PF, PG, SF, SG]. Abra o PDF e use o zoom.", fontsize=14)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
