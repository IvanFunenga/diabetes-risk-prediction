"""Registo dos classificadores do enunciado (3.4) e das grelhas de hiperparâmetros.

Uso de IA: estrutura sugerida pelo Claude (Claude Code), revista e aplicada por mim.
"""
from sklearn.base import clone
from sklearn.discriminant_analysis import (LinearDiscriminantAnalysis,
                                           QuadraticDiscriminantAnalysis)
from sklearn.ensemble import AdaBoostClassifier, RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from diabetes_risk import config
from diabetes_risk.classifiers import MinimumDistanceClassifier
from diabetes_risk.preprocess import build_preprocessor

# nome → (estimador com os parâmetros por omissão, grelha para a afinação)
MODELS = {
    "MDC euclidiano": (MinimumDistanceClassifier("euclidean"), {}),
    "MDC Mahalanobis": (MinimumDistanceClassifier("mahalanobis"), {}),
    "Fisher LDA": (LinearDiscriminantAnalysis(), {}),
    "Bayes gaussiano (QDA)": (QuadraticDiscriminantAnalysis(),
                              {"reg_param": [0.0, 0.01, 0.1, 0.2, 0.5, 0.8, 1.0]}),
    "kNN": (KNeighborsClassifier(),
            {"n_neighbors": [1, 5, 11, 21, 41, 81]}),
    "SVM linear": (SVC(kernel="linear"),
                   {"C": [0.01, 0.1, 1, 10]}),
    "SVM RBF": (SVC(kernel="rbf"),
                {"C": [0.1, 1, 10], "gamma": [0.001, 0.01, 0.1, 1]}),
    "Árvore de decisão": (DecisionTreeClassifier(random_state=config.SEED),
                          {"max_depth": [2, 3, 5, 8, 12, None]}),
    "Random Forest": (RandomForestClassifier(random_state=config.SEED),
                      {"n_estimators": [100, 300], "max_depth": [5, 10, None]}),
    "AdaBoost": (AdaBoostClassifier(random_state=config.SEED),
                 {"n_estimators": [50, 200, 500], "learning_rate": [0.1, 1.0]}),
}


def make_pipeline(name: str) -> Pipeline:
    """Pipeline = pré-processamento (D1–D11) + classificador, sempre uma cópia nova."""
    return Pipeline([("pre", build_preprocessor()), ("clf", clone(MODELS[name][0]))])
