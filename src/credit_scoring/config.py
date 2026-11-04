"""Общая конфигурация проекта: пути к файлам, константы датасета и параметры по умолчанию."""

from pathlib import Path

# Корень репозитория (этот файл расположен в src/credit_scoring/).
PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_RAW_DIR = PROJECT_ROOT / "data" / "raw"
DATA_PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

RAW_DATA_FILE = DATA_RAW_DIR / "default_of_credit_card_clients.xls"
PROCESSED_DATA_FILE = DATA_PROCESSED_DIR / "credit_card_clients.csv"
MODEL_FILE = MODELS_DIR / "model.joblib"
METRICS_FILE = MODELS_DIR / "metrics.json"
PARAMS_FILE = PROJECT_ROOT / "params.yaml"

RANDOM_STATE = 42
TEST_SIZE = 0.2

TARGET_COLUMN = "default"
ID_COLUMN = "ID"

# Группы исходных признаков датасета UCI "Default of Credit Card Clients".
PAY_STATUS_COLUMNS = ["PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"]
BILL_AMOUNT_COLUMNS = [f"BILL_AMT{i}" for i in range(1, 7)]
PAY_AMOUNT_COLUMNS = [f"PAY_AMT{i}" for i in range(1, 7)]
DEMOGRAPHIC_COLUMNS = ["LIMIT_BAL", "SEX", "EDUCATION", "MARRIAGE", "AGE"]

RAW_FEATURE_COLUMNS = (
    DEMOGRAPHIC_COLUMNS + PAY_STATUS_COLUMNS + BILL_AMOUNT_COLUMNS + PAY_AMOUNT_COLUMNS
)

MLFLOW_EXPERIMENT_NAME = "credit-scoring-pd"
