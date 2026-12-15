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

# Пути для нейросетевой модели, ONNX-артефактов и отчётов промышленного контура.
NN_DIR = MODELS_DIR / "nn"
ONNX_DIR = MODELS_DIR / "onnx"
NN_MODEL_FILE = NN_DIR / "model.pt"
NN_PREPROCESSOR_FILE = NN_DIR / "preprocessor.joblib"
NN_METRICS_FILE = NN_DIR / "metrics.json"
NN_METADATA_FILE = NN_DIR / "metadata.json"
ONNX_MODEL_FILE = ONNX_DIR / "nn_model.onnx"
ONNX_QUANTIZED_MODEL_FILE = ONNX_DIR / "nn_model_int8.onnx"
ONNX_VALIDATION_REPORT = ONNX_DIR / "validation_report.json"
ONNX_QUANTIZATION_REPORT = ONNX_DIR / "quantization_report.json"
BENCHMARK_DIR = REPORTS_DIR / "benchmark"
DRIFT_DIR = REPORTS_DIR / "drift"
RETRAINING_DIR = REPORTS_DIR / "retraining"
MLFLOW_NN_EXPERIMENT_NAME = "credit-scoring-nn"
MLFLOW_MODEL_NAME = "credit-scoring-nn"
