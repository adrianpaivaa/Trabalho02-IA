"""Métricas e figuras comuns da Parte 1 (mesmo protocolo para todos os modelos), 5 classes."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score, f1_score, precision_score, recall_score, roc_auc_score,
)

POSITIONS = ["PG", "SG", "SF", "PF", "C"]  # ordem da quadra: armador -> pivô


def score_matrix(model, X) -> np.ndarray:
    """Pontuação por classe (probabilidade ou função de decisão), colunas na ordem de ``model.classes_``."""
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)
    return model.decision_function(X)


def auc_ovr_macro(y_true, scores: np.ndarray, classes) -> float:
    """ROC-AUC um-contra-todos com média macro. Usa pontuações brutas, então vale também para a SVM."""
    y = np.asarray(y_true)
    aucs = [roc_auc_score((y == c).astype(int), scores[:, i]) for i, c in enumerate(classes)]
    return float(np.mean(aucs))


def metrics_row(name: str, y_true, y_pred, scores=None, classes=None) -> dict:
    """Acurácia, precisão/revocação/F1 macro (+ ROC-AUC OvR macro quando há pontuações)."""
    row = {
        "modelo": name,
        "acuracia": accuracy_score(y_true, y_pred),
        "precisao_macro": precision_score(y_true, y_pred, average="macro", zero_division=0),
        "revocacao_macro": recall_score(y_true, y_pred, average="macro", zero_division=0),
        "f1_macro": f1_score(y_true, y_pred, average="macro", zero_division=0),
    }
    if scores is not None:
        row["roc_auc_ovr_macro"] = auc_ovr_macro(y_true, scores, classes)
    return row


def adjacent_error_share(cm: np.ndarray) -> float:
    """% dos erros que caem numa posição vizinha na ordem PG-SG-SF-PF-C (|i-j| = 1)."""
    n = cm.shape[0]
    erros = adj = 0
    for i in range(n):
        for j in range(n):
            if i != j:
                erros += cm[i, j]
                adj += cm[i, j] if abs(i - j) == 1 else 0
    return 100 * adj / erros if erros else float("nan")


def plot_confusions(cms: dict[str, np.ndarray], path, title: str, labels=POSITIONS) -> None:
    """Matrizes de confusão normalizadas por linha (% de cada posição real), com contagens."""
    n = len(cms)
    fig, axes = plt.subplots(1, n, figsize=(3.3 * n, 3.7))
    axes = np.atleast_1d(axes)
    for ax, (name, cm) in zip(axes, cms.items()):
        pct = cm / cm.sum(axis=1, keepdims=True)
        ax.imshow(pct, cmap="Blues", vmin=0, vmax=1)
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                ax.text(j, i, f"{100 * pct[i, j]:.0f}%\n({cm[i, j]})", ha="center", va="center", fontsize=7,
                        color="white" if pct[i, j] > 0.55 else "black")
        ax.set(title=name, xlabel="Previsto", ylabel="Real")
        ax.set_xticks(range(len(labels)), labels)
        ax.set_yticks(range(len(labels)), labels)
    fig.suptitle(title, y=1.02)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_scaling(abl: pd.DataFrame, path) -> None:
    """Efeito do escalonamento em KNN e SVM: F1 macro na validação cruzada e no teste."""
    abl = abl.copy()
    abl["rotulo"] = abl["modelo"] + "\n" + abl["escala"]
    x = np.arange(len(abl))
    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    ax.bar(x - 0.2, abl["f1_macro_cv"], 0.4, label="Validação cruzada (treino)", color="#4c72b0")
    ax.bar(x + 0.2, abl["f1_macro_teste"], 0.4, label="Teste", color="#dd8452")
    for i, (a, b) in enumerate(zip(abl["f1_macro_cv"], abl["f1_macro_teste"])):
        ax.text(i - 0.2, a, f"{a:.3f}", ha="center", va="bottom", fontsize=7)
        ax.text(i + 0.2, b, f"{b:.3f}", ha="center", va="bottom", fontsize=7)
    ax.set(title="Efeito do escalonamento (StandardScaler) em KNN e SVM", ylabel="F1 macro", ylim=(0, 0.9))
    ax.set_xticks(x, abl["rotulo"], fontsize=8)
    ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
