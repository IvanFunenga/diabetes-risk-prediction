"""Seleção de features dentro do Pipeline (Parte 8, fase 3).

Uso de IA: estrutura sugerida pelo Claude (Claude Code), revista e aplicada por mim.
"""
import numpy as np
from scipy.stats import kruskal


def kw_scores(X, y) -> np.ndarray:
    """H do Kruskal-Wallis de cada coluna (T3), para usar como critério do SelectKBest.

    Chamado em cada fold só com os dados de treino desse fold → o ranking não vê a validação.
    Uma coluna constante no fold não separa nada → H = 0 (o scipy daria erro).
    """
    X, y = np.asarray(X), np.asarray(y)
    classes = np.unique(y)
    scores = np.zeros(X.shape[1])
    for j in range(X.shape[1]):
        try:
            scores[j] = kruskal(*[X[y == c, j] for c in classes]).statistic
        except ValueError:
            scores[j] = 0.0
    return np.nan_to_num(scores)
