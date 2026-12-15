"""Classificador de distância mínima (MDC), euclidiano e de Mahalanobis (T5).

Uso de IA: estrutura sugerida pelo Claude (Claude Code), revista e aplicada por mim.
"""
import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin


class MinimumDistanceClassifier(ClassifierMixin, BaseEstimator):
    """MDC: protótipo = média de cada classe; escolhe a classe com maior g_k(x).

    g_k(x) = m_kᵀ A x − 0,5 · m_kᵀ A m_k
      euclidiano:  A = I
      Mahalanobis: A = C⁻¹, com C = média das covariâncias das classes (C pooled, T5)
    """

    def __init__(self, metric: str = "euclidean"):
        self.metric = metric

    def fit(self, X, y):
        X, y = np.asarray(X, dtype=float), np.asarray(y)
        self.classes_ = np.unique(y)
        self.means_ = np.array([X[y == c].mean(axis=0) for c in self.classes_])
        if self.metric == "euclidean":
            self.A_ = np.eye(X.shape[1])
        elif self.metric == "mahalanobis":
            C = np.mean([np.cov(X[y == c], rowvar=False) for c in self.classes_], axis=0)
            self.A_ = np.linalg.inv(C)
        else:
            raise ValueError(f"metric desconhecida: {self.metric}")
        return self

    def decision_function(self, X):
        X = np.asarray(X, dtype=float)
        MA = self.means_ @ self.A_                                   # linha k = m_kᵀ A
        return X @ MA.T - 0.5 * np.sum(MA * self.means_, axis=1)    # g_k(x) para cada k

    def predict(self, X):
        return self.classes_[np.argmax(self.decision_function(X), axis=1)]