"""Registo dos classificadores do enunciado (3.4) e das grelhas de hiperparâmetros.

Uso de IA: estrutura sugerida pelo Claude (Claude Code), revista e aplicada por mim.
"""
from sklearn.base import clone
from sklearn.decomposition import PCA
from sklearn.feature_selection import SelectKBest
from sklearn.discriminant_analysis import (LinearDiscriminantAnalysis,
                                           QuadraticDiscriminantAnalysis)
from sklearn.ensemble import AdaBoostClassifier, RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from diabetes_risk import config
from diabetes_risk.classifiers import MinimumDistanceClassifier
from diabetes_risk.features import CLINICAL_COLS, add_clinical_features, kw_scores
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


# Variantes de features da fase 3 (enunciado 3.3, Partes 6–7): nome → (transformador, grelha)
REDUCERS = {
    "Todas": ("passthrough", {}),
    "KW top-k": (SelectKBest(kw_scores), {"k": [2, 5, 10]}),
    "PCA(4)": (PCA(n_components=4), {}),
    "PCA(12)": (PCA(n_components=12), {}),
    "LDA(2)": (LinearDiscriminantAnalysis(n_components=2), {}),
}


# Conjuntos de features de entrada: nome → (função sem estado ou None, colunas numéricas novas)
FEATURE_SETS = {
    "base": (None, ()),
    "clínicas": (add_clinical_features, tuple(CLINICAL_COLS)),
}


def make_pipeline(name: str, reducer: str = "Todas", feature_set: str = "base") -> Pipeline:
    """Pipeline = [features clínicas] + pré-processamento (D1–D11) + seleção/redução + classificador.

    Sempre uma cópia nova. A seleção/redução está dentro do Pipeline → é ajustada só ao treino de
    cada fold (R-AVAL-1).
    """
    red = REDUCERS[reducer][0]
    fe_fn, fe_cols = FEATURE_SETS[feature_set]
    steps = [("fe", FunctionTransformer(fe_fn))] if fe_fn else []
    return Pipeline(steps + [("pre", build_preprocessor(fe_cols)),
                     ("red", red if red == "passthrough" else clone(red)),
                     ("clf", clone(MODELS[name][0]))])
