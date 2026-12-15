"""Constantes do projeto: caminhos, seed e parâmetros do protocolo."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RAW_CSV = ROOT / "data" / "raw" / "diabetes_risk.csv"
SPLITS_DIR = ROOT / "data" / "splits"
TEST_IDS = SPLITS_DIR / "test_ids.csv"

SEED = 42
TEST_SIZE = 0.2
N_SPLITS = 5     # folds da validação cruzada
N_REPEATS = 3    # repetições do 5-fold (enunciado 3.5)
TARGET = "diabetes_risk"
ID_COL = "patient_id"

# Colunas por tipo (decisões D6–D8 em reports/DECISIONS.md)
NUM_COLS = [
    "age", "bmi", "hours_sleep_per_night", "stress_level",
    "fasting_blood_sugar", "hba1c_level",
    "blood_pressure_systolic", "blood_pressure_diastolic", "waist_circumference_cm",
]
ORD_COLS = ["physical_activity_level"]
ORD_CATEGORIES = [["Active", "Moderate", "Sedentary"]]   # 0 < 1 < 2
OHE_COLS = [
    "gender", "diet_type", "smoking_status",
    "family_history_diabetes", "alcohol_consumption", "income_bracket",
]
DROP_COLS = ["city"]   # D7