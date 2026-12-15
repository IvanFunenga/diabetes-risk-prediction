"""Avaliação comum a todos os modelos: 5-fold estratificado × 3 repetições (Parte 2).

Uso de IA: estrutura sugerida pelo Claude (Claude Code), revista e aplicada por mim.
"""
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, make_scorer, precision_score, recall_score
from sklearn.model_selection import RepeatedStratifiedKFold, cross_validate

from diabetes_risk import config

CLASSES = ["Low", "Moderate", "High"]


def specificity_macro(y_true, y_pred) -> float:
    """SP de cada classe (one-vs-rest) = TN / (TN + FP), média simples das 3."""
    cm = confusion_matrix(y_true, y_pred, labels=CLASSES)
    sps = []
    for i in range(len(CLASSES)):
        fp = cm[:, i].sum() - cm[i, i]
        tn = cm.sum() - cm[i, :].sum() - cm[:, i].sum() + cm[i, i]
        sps.append(tn / (tn + fp))
    return float(np.mean(sps))


def make_cv() -> RepeatedStratifiedKFold:
    """O mesmo esquema de validação para todos os modelos."""
    return RepeatedStratifiedKFold(
        n_splits=config.N_SPLITS, n_repeats=config.N_REPEATS, random_state=config.SEED
    )


def make_scoring(with_auc: bool) -> dict:
    scoring = {
        "F1_macro": "f1_macro",
        "BACC": "balanced_accuracy",
        "SS_High": make_scorer(recall_score, labels=["High"], average="macro"),
        "SP_macro": make_scorer(specificity_macro),
        "PR_macro": make_scorer(precision_score, average="macro", zero_division=0),
    }
    if with_auc:
        scoring["ROC_AUC"] = "roc_auc_ovr"
    return scoring


def evaluate(name: str, pipe, X: pd.DataFrame, y: pd.Series) -> tuple[pd.Series, pd.DataFrame]:
    """Corre a validação cruzada e devolve (resumo média ± dp, resultados de cada fold)."""
    with_auc = hasattr(pipe, "predict_proba")
    res = cross_validate(pipe, X, y, cv=make_cv(), scoring=make_scoring(with_auc), n_jobs=-1)
    folds = pd.DataFrame({k[5:]: v for k, v in res.items() if k.startswith("test_")})
    summary = folds.agg(["mean", "std"]).T
    row = pd.Series({m: f"{summary.loc[m, 'mean']:.3f} ± {summary.loc[m, 'std']:.3f}"
                     for m in summary.index}, name=name)
    row["fit_time (s)"] = f"{res['fit_time'].mean():.2f}"
    return row, folds