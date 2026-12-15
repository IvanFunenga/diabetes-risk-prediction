"""Carregar os dados em bruto e gerir o split treino/teste (feito uma só vez)."""
import pandas as pd
from sklearn.model_selection import train_test_split

from diabetes_risk import config


def load_raw() -> pd.DataFrame:
    """Lê o CSV original (só leitura, nunca é alterado)."""
    return pd.read_csv(config.RAW_CSV)


def make_split() -> None:
    """Cria o split estratificado e guarda os IDs do teste. Corre uma única vez."""
    if config.TEST_IDS.exists():
        raise FileExistsError(f"O split já existe: {config.TEST_IDS}. Não o recries.")
    df = load_raw()
    _, test_df = train_test_split(
        df, test_size=config.TEST_SIZE,
        stratify=df[config.TARGET], random_state=config.SEED,
    )
    config.SPLITS_DIR.mkdir(parents=True, exist_ok=True)
    test_df[[config.ID_COL]].to_csv(config.TEST_IDS, index=False)


def load_split() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Devolve (treino, teste) segundo os IDs guardados."""
    df = load_raw()
    test_ids = set(pd.read_csv(config.TEST_IDS)[config.ID_COL])
    is_test = df[config.ID_COL].isin(test_ids)
    return df[~is_test].reset_index(drop=True), df[is_test].reset_index(drop=True)