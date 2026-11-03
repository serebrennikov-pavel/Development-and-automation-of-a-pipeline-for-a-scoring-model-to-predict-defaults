# Разработка и автоматизация пайплайна для скоринговой модели предсказания дефолта (PD-модель)

Сквозной (end-to-end) автоматизированный MLOps-пайплайн разработки, валидации данных, логирования экспериментов, версионирования данных и моделей, тестирования (CI), контейнеризации (FastAPI + Docker) и мониторинга дрейфа для задачи кредитного скоринга (**Probability of Default, PD**).

- **Домен:** финансы / кредитный скоринг.
- **Датасет:** [Default of Credit Card Clients Dataset (UCI Machine Learning Repository)](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients) — 30 000 записей (после удаления полных дубликатов: **29 965** клиентов, 25 столбцов).
- **Целевая переменная:** `default` (`default.payment.next.month`) — бинарный признак дефолта в следующем месяце (`1` — дефолт, 22.12%; `0` — нет дефолта, 77.88%).

---

## Архитектура и поток данных

```text
[UCI ML Repository (.xls)]
          │
          ▼  (python -m credit_scoring.data.download)
data/raw/default_of_credit_card_clients.xls   ◄── версионируется DVC (.dvc)
          │
          ▼  DVC stage: prepare (src/credit_scoring/data/make_dataset.py)
data/processed/credit_card_clients.csv
          │
          ├──► DVC stage: validate (src/credit_scoring/data/validation.py, Pandera Suite)
          │
          ▼  DVC stage: train (src/credit_scoring/models/train.py + build_features.py)
┌───────────────────────────────────────────────────────────┐
│ Feature Engineering + Sklearn Pipeline (ColumnTransformer │
│ Imputer + StandardScaler / OneHotEncoder + Classifier)    │
│ + GridSearchCV / RandomizedSearchCV                       │
└───────────────┬───────────────────────────────┬───────────┘
                │                               │
                ▼                               ▼
     MLflow Tracking (mlflow.db)       models/model.joblib (DVC)
     - параметры и метрики             models/metrics.json
     - ROC-кривые (reports/figures/)            │
     - артефакты моделей                        ▼
                                    FastAPI (/health, /predict, /predict/batch)
                                    + Docker-контейнер (Dockerfile)
                                                │
                                                ▼
                                    Мониторинг дрейфа (PSI)
                                    monitoring/simulate_drift.py -> reports/drift_report.json
```

---

## Структура репозитория (Cookiecutter Data Science)

```text
├── .github/workflows/ci.yml       # GitHub Actions CI: black, flake8, pytest, Pandera-валидация
├── .dvc/                          # Конфигурация DVC
├── data/
│   ├── raw/                       # Сырой датасет UCI (.xls), отслеживается через DVC
│   └── processed/                 # Очищенный датасет (.csv), выход стадии prepare
├── models/
│   ├── model.joblib               # Обученный Sklearn Pipeline (отслеживается DVC)
│   └── metrics.json               # Метрики лучшей модели на тестовой выборке (DVC metrics)
├── monitoring/
│   └── simulate_drift.py          # Симуляция продакшн-трафика и расчёт PSI дрейфа
├── notebooks/
│   └── 01_eda.ipynb               # Выполненный ноутбук разведочного анализа данных (EDA)
├── reports/
│   ├── figures/                   # Сгенерированные графики ROC-кривых по всем экспериментам
│   └── drift_report.json          # JSON-отчёт мониторинга дрейфа (PSI)
├── scripts/
│   ├── run_api_local.ps1          # Локальный запуск FastAPI-сервиса
│   ├── docker_build.ps1           # Сборка Docker-образа
│   ├── docker_run.ps1             # Запуск контейнера с REST API
│   └── run_monitoring.ps1         # Запуск мониторинга дрейфа
├── src/credit_scoring/
│   ├── config.py                  # Пути, константы, списки признаков
│   ├── data/
│   │   ├── download.py            # Автоматическая загрузка датасета из UCI
│   │   ├── make_dataset.py        # Первичная очистка и нормализация категорий
│   │   └── validation.py          # Набор правил (suite) Pandera для валидации данных
│   ├── features/
│   │   └── build_features.py      # Feature Engineering (агрегаты платежей, утилизация, биннинг возраста)
│   ├── models/
│   │   ├── metrics.py             # Расчёт ROC-AUC, Precision, Recall, F1 и построение ROC-кривой
│   │   ├── train.py               # Sklearn Pipeline, подбор гиперпараметров и логирование в MLflow
│   │   ├── predict.py             # Загрузка модели и функции инференса
│   │   └── run_experiments.py     # Запуск серии из 5 экспериментов разных алгоритмов в MLflow
│   └── api/
│       └── main.py                # FastAPI-приложение (/health, /predict, /predict/batch)
├── tests/                         # Модульные, валидационные и интеграционные тесты (pytest)
├── Dockerfile                     # Образ для развёртывания FastAPI-сервиса
├── dvc.yaml                       # Описание стадий DVC-пайплайна (prepare, validate, train)
├── dvc.lock                       # Зафиксированные хэши данных, параметров и артефактов DVC
├── params.yaml                    # Параметры обучения для DVC
├── pyproject.toml                 # Конфигурация пакета credit-scoring-pd, black и pytest
├── .flake8                        # Конфигурация линтера flake8
├── requirements.txt               # Основные зависимости пайплайна
├── requirements-dev.txt           # Зависимости для разработки, тестирования и ноутбуков
└── requirements-api.txt           # Минимальные зависимости для продакшн Docker-образа
```

---

## Быстрый старт и воспроизведение проекта

### 1. Установка зависимостей

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements-dev.txt
pip install -e .
```

### 2. Загрузка, подготовка и валидация данных (Pandera)

```powershell
# Скачивание исходного датасета из UCI ML Repository в data/raw/
python -m credit_scoring.data.download

# Первичная очистка и нормализация кодов EDUCATION/MARRIAGE -> data/processed/credit_card_clients.csv
python -m credit_scoring.data.make_dataset

# Проверка датасета набором правил Pandera (отсутствие null, типы, диапазоны значений)
python -m credit_scoring.data.validation data/processed/credit_card_clients.csv
```

### 3. Воспроизведение DVC-пайплайна

Пайплайн в `dvc.yaml` включает стадии `prepare`, `validate` и `train`:

```powershell
dvc repro
dvc metrics show
```

### 4. Запуск 5 экспериментов и просмотр в MLflow UI

Скрипт `run_experiments.py` проводит 5 экспериментов (`logistic_baseline`, `logistic_grid`, `gboost_random`, `xgboost_random`, `lightgbm_random`), логируя в MLflow параметры, метрики на отложенной тестовой выборке (`roc_auc`, `precision`, `recall`, `f1`), график ROC-кривой и сериализованный `sklearn.Pipeline`:

```powershell
python -m credit_scoring.models.run_experiments --n-iter 6

# Запуск веб-интерфейса MLflow UI:
mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000
```

После запуска откройте `http://127.0.0.1:5000` в браузере (эксперимент `credit-scoring-pd`).

#### Сводная таблица результатов 5 экспериментов (отложенная тестовая выборка, 20%)

| Эксперимент | Алгоритм и поиск | ROC-AUC | Precision | Recall | F1-Score |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **xgboost_random** | XGBClassifier + RandomizedSearchCV | **0.7764** | 0.4503 | **0.6395** | 0.5285 |
| **gboost_random** | GradientBoostingClassifier + RandomizedSearchCV | 0.7760 | **0.6749** | 0.3507 | 0.4615 |
| **lightgbm_random** | LGBMClassifier + RandomizedSearchCV | 0.7736 | 0.4657 | 0.6192 | **0.5316** |
| **logistic_grid** | LogisticRegression + GridSearchCV | 0.7547 | 0.4425 | 0.6063 | 0.5116 |
| **logistic_baseline** | LogisticRegression (базовая) | 0.7538 | 0.6551 | 0.2979 | 0.4095 |

Лучшая модель по `ROC-AUC` (`xgboost_random`, ROC-AUC = **0.7764**) автоматически экспортируется в `models/model.joblib`.

---

## Тестирование и контроль качества кода (CI)

Набор из **32 автотестов** (`pytest`) проверяет:
- **Pandera-валидацию** (`tests/test_data_validation.py`): подтверждает, что чистые данные проходят проверку, а любые аномалии (`null`, выход возраста за диапазон 18–100, неверные коды образования/таргета, отрицательные платежи, лишние или отсутствующие колонки) вызывают падение теста (`SchemaErrors`);
- **Feature Engineering** (`tests/test_features.py`): агрегаты истории платежей, утилизацию лимита, счётчик просрочек, платёжные коэффициенты и биннинг возраста;
- **Метрики и пайплайн обучения** (`tests/test_metrics.py`, `tests/test_train_pipeline.py`, `tests/test_predict.py`);
- **REST API** (`tests/test_api.py`): эндпоинты `/health`, `/predict`, `/predict/batch` и код `422` на некорректных входных данных.

```powershell
black --check src tests monitoring
flake8 src tests monitoring
pytest -q
```

При каждом `push` / `pull_request` автоматически запускается workflow `.github/workflows/ci.yml` (линтинг, форматирование, юнит-тесты и отдельная стадия валидации данных).

---

## Развёртывание REST API (FastAPI + Docker)

### Вариант А. Локальный запуск

```powershell
.\scripts\run_api_local.ps1
# или:
uvicorn credit_scoring.api.main:app --host 0.0.0.0 --port 8000
```

Swagger-документация доступна по адресу `http://localhost:8000/docs`.

### Вариант Б. Сборка и запуск в Docker

```powershell
# Сборка образа
.\scripts\docker_build.ps1
# или: docker build -t credit-scoring-pd:latest .

# Запуск контейнера
.\scripts\docker_run.ps1
# или: docker run --rm -p 8000:8000 --name credit-scoring-api credit-scoring-pd:latest
```

### Пример запроса к `POST /predict`

```bash
curl -X POST "http://localhost:8000/predict" \
  -H "Content-Type: application/json" \
  -d '{
    "LIMIT_BAL": 200000, "SEX": 2, "EDUCATION": 2, "MARRIAGE": 1, "AGE": 34,
    "PAY_0": 0, "PAY_2": 0, "PAY_3": 0, "PAY_4": 0, "PAY_5": 0, "PAY_6": 0,
    "BILL_AMT1": 50000, "BILL_AMT2": 48000, "BILL_AMT3": 47000,
    "BILL_AMT4": 46000, "BILL_AMT5": 45000, "BILL_AMT6": 44000,
    "PAY_AMT1": 5000, "PAY_AMT2": 5000, "PAY_AMT3": 4000,
    "PAY_AMT4": 4000, "PAY_AMT5": 4500, "PAY_AMT6": 4500
  }'
```

Ответ:
```json
{
  "default_prediction": 0,
  "default_probability": 0.105398
}
```

---

## Мониторинг и обнаружение дрейфа (PSI)

Скрипт `monitoring/simulate_drift.py` имитирует поступление батчей новых данных из отложенной выборки, отправляет их в API (или оценивает локальной моделью) и рассчитывает **Population Stability Index (PSI)** для распределения вероятностей дефолта (`score_psi`) и ключевых признаков (`LIMIT_BAL`, `AGE`, `PAY_0`, `UTILIZATION_mean`, `DELINQUENCY_COUNT`) относительно обучающей выборки:
- `PSI < 0.10` — дрейфа нет (`OK`);
- `0.10 <= PSI < 0.25` — умеренный дрейф (`MODERATE drift`);
- `PSI >= 0.25` — существенный дрейф (`SIGNIFICANT drift`, требуется переобучение модели).

```powershell
# Мониторинг на обычных тестовых батчах (PSI ~ 0.01–0.03, дрейфа нет)
python monitoring/simulate_drift.py --batches 5 --batch-size 500

# Мониторинг через запущенный FastAPI-сервис
python monitoring/simulate_drift.py --api-url http://localhost:8000 --batches 5 --batch-size 500

# Демонстрация срабатывания алерта при искусственном сдвиге данных (PSI > 1.6)
python monitoring/simulate_drift.py --batches 3 --batch-size 500 --inject-drift
```

Отчёт сохраняется в `reports/drift_report.json`.

---

## Публикация репозитория на GitHub

```powershell
git remote add origin https://github.com/<ваш-аккаунт>/<имя-репозитория>.git
git branch -M main
git push -u origin main
```
