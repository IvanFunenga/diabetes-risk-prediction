"""Pré-processamento: limpeza do treino e ColumnTransformer (decisões D1–D11).

Uso de IA: estrutura sugerida pelo Claude (Claude Code), revista e aplicada por mim.
"""
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

from diabetes_risk import config


def remove_impossible_bp(df: pd.DataFrame) -> pd.DataFrame:
    """D3: remove linhas com sistólica <= diastólica. Aplicar SÓ ao treino."""
    ok = df["blood_pressure_systolic"] > df["blood_pressure_diastolic"]
    return df[ok].reset_index(drop=True)


def get_X_y(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Separa as features do alvo (patient_id e city ficam de fora)."""
    X = df[config.NUM_COLS + config.ORD_COLS + config.OHE_COLS]
    y = df[config.TARGET]
    return X, y


def build_preprocessor(extra_num_cols: tuple[str, ...] = ()) -> ColumnTransformer:
    """Transformações que aprendem com os dados: só se ajustam ao treino (dentro do Pipeline).

    extra_num_cols: colunas numéricas criadas antes (ex.: features clínicas), também standardizadas.
    """
    numeric = StandardScaler()                                        # D5
    ordinal = Pipeline([
        ("encode", OrdinalEncoder(categories=config.ORD_CATEGORIES)),  # D8
        ("scale", StandardScaler()),
    ])
    one_hot = Pipeline([
        ("impute", SimpleImputer(strategy="constant", fill_value="Unknown")),     # D1, D2
        ("encode", OneHotEncoder(drop="first", handle_unknown="ignore")),         # D6, D8, D11
    ])
    return ColumnTransformer([
        ("num", numeric, config.NUM_COLS + list(extra_num_cols)),
        ("ord", ordinal, config.ORD_COLS),
        ("ohe", one_hot, config.OHE_COLS),
    ])