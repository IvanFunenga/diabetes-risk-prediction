"""Constantes do projeto: caminhos, seed e parâmetros do protocolo."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RAW_CSV = ROOT / "data" / "raw" / "diabetes_risk.csv"
SPLITS_DIR = ROOT / "data" / "splits"
TEST_IDS = SPLITS_DIR / "test_ids.csv"

SEED = 42
TEST_SIZE = 0.2
TARGET = "diabetes_risk"
ID_COL = "patient_id"