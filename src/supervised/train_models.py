"""Parte 1: Árvore de Decisão, KNN, SVM, Random Forest e AdaBoost para prever a posição (5 classes).

Protocolo comum (idêntico para os 5 modelos):
  * Divisão treino/teste 75/25 estratificada por posição e AGRUPADA por jogador (sem jogador repetido).
  * Seleção de hiperparâmetros: GridSearchCV com StratifiedGroupKFold(5) SOMENTE no treino,
    métrica de seleção = F1 macro. O teste só é usado ao final.
  * Pré-processamento dentro de Pipeline/ColumnTransformer (sem vazamento entre folds).
  * Semente única: SEED = 42.

Uso (a partir da raiz do repositório):
    python -m src.supervised.train_models
"""
from __future__ import annotations

import json
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import AdaBoostClassifier, RandomForestClassifier
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import GridSearchCV, cross_validate
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from src.supervised.arvore import arvore_completa, arvore_simplificada
from src.supervised.evaluate import (
    POSITIONS, adjacent_error_share, metrics_row, plot_confusions, plot_scaling, score_matrix,
)
from src.supervised.preprocess import FEATURES, ROOT, SEED, build_preprocessor, cv_splitter, prepare

TAB = ROOT / "results" / "tables"
FIG = ROOT / "results" / "figures"
SCORING = {"acc": "accuracy", "prec": "precision_macro", "rec": "recall_macro", "f1": "f1_macro"}
# Hiperparâmetros cuja influência o enunciado pede para investigar; para cada valor, o resumo mostra o
# melhor F1 macro da validação cruzada entre as demais combinações da grade.
INVESTIGAR = {
    "Árvore de Decisão": [("max_depth",), ("criterion",)],
    "KNN": [("n_neighbors",), ("weights",)],
    "SVM": [("kernel", "C")],
    "Random Forest": [("n_estimators",), ("max_depth",), ("min_samples_leaf",)],
    "AdaBoost": [("n_estimators",), ("learning_rate",), ("estimator__max_depth",)],
}


def resumo_grade(name: str, r: dict) -> None:
    """Imprime o melhor F1 macro (CV) para cada valor dos hiperparâmetros investigados."""
    df = pd.DataFrame(r)
    for chaves in INVESTIGAR[name]:
        cols = [f"param_clf__{c}" for c in chaves]
        melhor = df.groupby([df[c].astype(str) for c in cols])["mean_test_f1"].max()

        def ordem(k):  # números em ordem crescente, textos (ex.: 'None', 'rbf') depois
            partes = k if isinstance(k, tuple) else (k,)
            return tuple((0, float(p)) if p.replace(".", "", 1).isdigit() else (1, p) for p in partes)

        melhor = melhor.loc[sorted(melhor.index, key=ordem)]
        itens = [f"{'/'.join(k) if isinstance(k, tuple) else k}={v:.3f}" for k, v in melhor.items()]
        print(f"    {'/'.join(chaves)}: " + " | ".join(itens), flush=True)


def model_specs() -> dict:
    """(pipeline, grade de hiperparâmetros) por modelo. KNN/SVM escalonam; árvores e ensembles não."""
    def pipe(clf, scale):
        return Pipeline([("prep", build_preprocessor(FEATURES, scale)), ("clf", clf)])

    return {
        "Árvore de Decisão": (
            pipe(DecisionTreeClassifier(random_state=SEED), scale=False),
            {"clf__criterion": ["gini", "entropy"], "clf__max_depth": [3, 5, 8, 12, None],
             "clf__min_samples_leaf": [1, 5, 20, 50]},
        ),
        "KNN": (
            pipe(KNeighborsClassifier(), scale=True),
            {"clf__n_neighbors": [3, 5, 11, 21, 41, 81, 161], "clf__weights": ["uniform", "distance"]},
        ),
        "SVM": (
            pipe(SVC(random_state=SEED), scale=True),
            [{"clf__kernel": ["rbf"], "clf__C": [0.3, 1, 3, 10], "clf__gamma": ["scale"]},
             {"clf__kernel": ["linear"], "clf__C": [0.01, 0.03, 0.1, 0.3, 1, 3]}],
        ),
        "Random Forest": (
            pipe(RandomForestClassifier(random_state=SEED, n_jobs=1), scale=False),
            {"clf__n_estimators": [100, 300], "clf__max_depth": [6, 12, None],
             "clf__min_samples_leaf": [1, 3, 10]},
        ),
        "AdaBoost": (
            pipe(AdaBoostClassifier(estimator=DecisionTreeClassifier(random_state=SEED), random_state=SEED),
                 scale=False),
            {"clf__n_estimators": [50, 200, 500, 1000], "clf__learning_rate": [0.1, 0.5, 1.0],
             "clf__estimator__max_depth": [1, 2, 3]},
        ),
    }


def main() -> None:
    TAB.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    X_tr, y_tr, g_tr, X_te, y_te, _, _ = prepare()
    print(f"treino={len(X_tr)} ({g_tr.nunique()} jogadores)  teste={len(X_te)}  atributos={len(FEATURES)}", flush=True)

    cv = cv_splitter(5)
    cv_rows, test_rows, best_params, cms, fitted, cv_tables = [], [], {}, {}, {}, {}

    for name, (pipeline, grid) in model_specs().items():
        t0 = time.time()
        gs = GridSearchCV(pipeline, grid, scoring=SCORING, refit="f1", cv=cv, n_jobs=-1)
        gs.fit(X_tr, y_tr, groups=g_tr)
        i, r = gs.best_index_, gs.cv_results_
        best_params[name] = {k.replace("clf__", ""): v for k, v in gs.best_params_.items()}
        cv_rows.append({
            "modelo": name,
            "acuracia_media": r["mean_test_acc"][i], "acuracia_dp": r["std_test_acc"][i],
            "precisao_macro_media": r["mean_test_prec"][i], "revocacao_macro_media": r["mean_test_rec"][i],
            "f1_macro_media": r["mean_test_f1"][i], "f1_macro_dp": r["std_test_f1"][i],
            "melhores_params": json.dumps(best_params[name], default=str),
        })
        cv_tables[name] = pd.DataFrame(r)

        best = gs.best_estimator_
        pred = best.predict(X_te)
        test_rows.append(metrics_row(name, y_te, pred, score_matrix(best, X_te), best.classes_))
        cms[name] = confusion_matrix(y_te, pred, labels=POSITIONS)
        fitted[name] = best
        print(f"{name:18s} cv_f1={r['mean_test_f1'][i]:.4f}±{r['std_test_f1'][i]:.4f}  "
              f"teste_f1={test_rows[-1]['f1_macro']:.4f}  {best_params[name]}  ({time.time() - t0:.0f}s)", flush=True)
        resumo_grade(name, r)

    cv_df, test_df = pd.DataFrame(cv_rows), pd.DataFrame(test_rows)
    test_df["erros_em_posicao_vizinha_%"] = [round(adjacent_error_share(cms[m]), 1) for m in test_df["modelo"]]
    cv_df.round(4).to_csv(TAB / "p1_cv.csv", index=False)
    test_df.round(4).to_csv(TAB / "p1_teste.csv", index=False)
    (TAB / "p1_melhores_params.json").write_text(json.dumps(best_params, indent=2, default=str), encoding="utf-8")

    plot_confusions(cms, FIG / "p1_matrizes_confusao.png", "Matrizes de confusão no teste (jogadores inéditos)")
    arvore_completa(fitted["Árvore de Decisão"], FIG / "p1_arvore_completa.pdf")
    arvore_simplificada(X_tr, y_tr, g_tr, X_te, y_te, cv,
                        test_df.set_index("modelo").loc["Árvore de Decisão", "f1_macro"], FIG / "p1_arvore.png")
    figura_adaboost(cv_tables)

    abl = pd.DataFrame(escalonamento(cv_tables, X_tr, y_tr, g_tr, X_te, y_te, cv))
    abl.round(4).to_csv(TAB / "p1_escala.csv", index=False)
    plot_scaling(abl, FIG / "p1_escala.png")
    print("\nConcluído.", flush=True)


def escalonamento(cv_tables, X_tr, y_tr, g_tr, X_te, y_te, cv) -> list[dict]:
    """KNN e SVM (rbf) com e sem StandardScaler, mantendo os melhores hiperparâmetros encontrados."""
    knn = cv_tables["KNN"].sort_values("rank_test_f1").iloc[0]
    k, w = int(knn["param_clf__n_neighbors"]), knn["param_clf__weights"]
    svm = cv_tables["SVM"]
    C = float(svm[svm["param_clf__kernel"] == "rbf"].sort_values("rank_test_f1").iloc[0]["param_clf__C"])
    configs = [("KNN", lambda: KNeighborsClassifier(n_neighbors=k, weights=w)),
               ("SVM (rbf)", lambda: SVC(kernel="rbf", C=C, gamma="scale", random_state=SEED))]
    out = []
    for modelo, make in configs:
        for scale in (True, False):
            p = Pipeline([("prep", build_preprocessor(FEATURES, scale)), ("clf", make())])
            r = cross_validate(p, X_tr, y_tr, groups=g_tr, cv=cv, scoring="f1_macro", n_jobs=-1)
            pred = p.fit(X_tr, y_tr).predict(X_te)
            m = metrics_row(modelo, y_te, pred)
            out.append({"modelo": modelo, "escala": "com escala" if scale else "sem escala",
                        "f1_macro_cv": r["test_score"].mean(), "f1_macro_teste": m["f1_macro"],
                        "acuracia_teste": m["acuracia"]})
            print(f"escalonamento: {modelo:10s} {'com' if scale else 'sem'} escala "
                  f"cv_f1={r['test_score'].mean():.4f} teste_f1={m['f1_macro']:.4f}", flush=True)
    return out


def figura_adaboost(cv_tables: dict) -> None:
    """F1 macro (CV) do AdaBoost por nº de estimadores, taxa de aprendizado e profundidade da base."""
    r = cv_tables["AdaBoost"]
    profs = sorted(r["param_clf__estimator__max_depth"].unique())
    fig, axes = plt.subplots(1, len(profs), figsize=(4.2 * len(profs), 3.8), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, d in zip(axes, profs):
        for lr, g in r[r["param_clf__estimator__max_depth"] == d].groupby("param_clf__learning_rate"):
            g = g.sort_values("param_clf__n_estimators")
            ax.plot(g["param_clf__n_estimators"], g["mean_test_f1"], marker="o", label=f"taxa = {lr}")
        ax.set(title=f"Base: árvore de profundidade {d}", xlabel="Nº de estimadores")
    axes[0].set_ylabel("F1 macro (validação cruzada)")
    axes[0].legend(fontsize=7)
    fig.suptitle("AdaBoost: F1 macro por nº de estimadores, taxa de aprendizado e profundidade da base", y=1.02)
    fig.tight_layout()
    fig.savefig(FIG / "p1_adaboost.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
