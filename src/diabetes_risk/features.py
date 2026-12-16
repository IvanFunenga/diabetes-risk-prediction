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


# --- Features clínicas de nível mais alto (Parte 8, experiência de feature engineering) ---
# Só transformações SEM estado (limiares fixos da literatura, produtos): não aprendem com os dados,
# por isso não há leakage. Combinações lineares (ex.: pressão de pulso = sistólica − diastólica)
# ficam de fora: não trazem informação nova a um modelo linear e tornavam C singular (C⁻¹ no MDC).
CLINICAL_COLS = ["fbs_cat", "hba1c_cat", "risk_count", "age_x_bmi", "fbs_x_hba1c"]


def add_clinical_features(df):
    """Acrescenta as colunas de CLINICAL_COLS a uma cópia do DataFrame.

    fbs_cat / hba1c_cat: 0 normal, 1 pré-diabetes, 2 diabetes (limiares da ADA:
        FBS 100 e 126 mg/dL; HbA1c 5,7 e 6,5 %).
    risk_count: nº de fatores de risco (FBS ≥ 126, HbA1c ≥ 6,5, IMC ≥ 30,
        hipertensão ≥ 140/90, histórico familiar, sedentarismo).
    age_x_bmi, fbs_x_hba1c: interações.
    """
    out = df.copy()
    fbs, a1c = out["fasting_blood_sugar"], out["hba1c_level"]
    out["fbs_cat"] = (fbs >= 100).astype(int) + (fbs >= 126).astype(int)
    out["hba1c_cat"] = (a1c >= 5.7).astype(int) + (a1c >= 6.5).astype(int)
    out["risk_count"] = (
        (fbs >= 126).astype(int) + (a1c >= 6.5).astype(int) + (out["bmi"] >= 30).astype(int)
        + ((out["blood_pressure_systolic"] >= 140) | (out["blood_pressure_diastolic"] >= 90)).astype(int)
        + (out["family_history_diabetes"] == "Yes").astype(int)
        + (out["physical_activity_level"] == "Sedentary").astype(int)
    )
    out["age_x_bmi"] = out["age"] * out["bmi"]
    out["fbs_x_hba1c"] = fbs * a1c
    return out
