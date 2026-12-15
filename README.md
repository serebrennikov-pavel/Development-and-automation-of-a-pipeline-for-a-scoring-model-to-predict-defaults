# Промышленное развертывание кредитной скоринговой системы с полным MLOps-циклом

Я расширил предыдущий учебный проект кредитного скоринга до промышленного MLOps-контура: подготовил нейросетевую модель, сконвертировал её в ONNX, оптимизировал квантизацией, провёл бенчмарки на CPU и GPU, описал инфраструктуру в Terraform, собрал многостадийные Docker-образы, подготовил Kubernetes-манифесты с масштабированием, расширил CI/CD, настроил Prometheus, Grafana, Loki, Alertmanager, мониторинг дрифта через Evidently, A/B-тестирование, shadow deployment и пайплайн переобучения в Airflow.

- **Домен:** финансы, кредитный скоринг.
- **Датасет:** Default of Credit Card Clients (UCI), 29 965 строк после удаления дубликатов, 25 столбцов, доля дефолта 22.12%.
- **Целевая переменная:** `default`.
- **Язык документации и комментариев:** русский, от первого лица единственного числа, без длинного тире.

## Архитектура

```mermaid
flowchart LR
    DVC[Данные и DVC] --> FE[Feature Engineering]
    FE --> NN[PyTorch MLP]
    NN --> ONNX[ONNX FP32]
    ONNX --> Q[ONNX INT8]
    ONNX --> VAL[Валидация конвертации]
    Q --> API[FastAPI ONNX Runtime]
    API --> FE2[Фронтенд nginx]
    API --> PROM[Prometheus метрики]
    API --> LOKI[Loki JSON-логи]
    PROM --> GRAF[Grafana]
    LOKI --> GRAF
    PROM --> AM[Alertmanager]
    DRIFT[Evidently и PSI] --> PROM
    DRIFT --> AIR[AIRFLOW переобучение]
    AIR --> NN
    USER[Пользователь] --> FE2
    USER --> API
```

Основные контуры:

1. **Модель.** PyTorch MLP на сконструированных признаках, экспорт в ONNX FP32, динамическая квантизация в INT8, валидация численного совпадения и бенчмарки на CPU и GPU.
2. **Инфраструктура как код.** Terraform-модули network, kubernetes, storage и monitoring для Yandex Cloud, окружения staging и production, remote state в Object Storage.
3. **Контейнеризация.** Многостадийный Dockerfile backend с отдельной DVC-стадией и минимальным runtime, многостадийный Dockerfile frontend на Node и nginx non-root, общий docker-compose для локального стека.
4. **Kubernetes.** Deployment с RollingUpdate, readiness/liveness/startup probes, HPA, ConfigMap, Secret, Service, Ingress, PDB, NetworkPolicy, ServiceAccount, observability-стек.
5. **CI/CD.** GitHub Actions: build-and-test, security-scan, build-and-push, deploy-staging, deploy-production, canary-release, rollback, monitor-drift.
6. **Мониторинг.** Prometheus-метрики API и инференса, JSON-логи через Promtail в Loki, Grafana-дашборды, Alertmanager и runbook инцидентов.
7. **Дрифт и модели.** Evidently AI, PSI по признакам и скору, мониторинг деградации качества на отложенных метках, версионирование через MLflow Model Registry и metadata, A/B-маршрутизация, shadow deployment.
8. **Переобучение.** Логика триггеров, обучения кандидата, валидации ONNX, квантизации и promotion с проверкой качества, DAG Airflow и локальный dry-run.

## Результаты этапа подготовки модели

Итоговая нейросетевая модель (PyTorch MLP 34 -> 128 -> 64 -> 1, dropout 0.2, trained на GPU RTX 4060 Ti):

| Модель | ROC-AUC | Precision | Recall | F1 | Размер |
| :--- | ---: | ---: | ---: | ---: | ---: |
| PyTorch MLP FP32 | 0.7652 | 0.4493 | 0.6048 | 0.5156 | 56 226 байт (ONNX FP32) |
| ONNX FP32 | 0.7652 | 0.4493 | 0.6048 | 0.5156 | 56 226 байт |
| ONNX INT8 | 0.7650 | 0.4483 | 0.6011 | 0.5135 | 22 526 байт |

- Валидация конвертации прошла: максимальное абсолютное расхождение вероятностей 1.79e-07, доля совпавших классов 99.75% для INT8 и 100% для FP32, AUC не упал.
- Квантизация уменьшила размер модели на 59.94%, ROC-AUC изменился на -0.000134.
- Бенчмарк на CPU: ONNX FP32 на батче 64 показывает около 0.065 мс на батч и пропускную способность около 981 тысячи объектов в секунду (при 2 потоках), PyTorch CPU около 0.25 мс на батч, то есть ONNX в несколько раз быстрее. INT8 быстрее PyTorch и меньше в размере, но на маленькой модели не обгоняет FP32 по задержке.
- Бенчмарк на GPU: PyTorch CUDA на батче 64 около 0.70 мс на батч; ONNX GPU не проверен, потому что установленный onnxruntime имеет только CPUExecutionProvider и AzureExecutionProvider.
- Нагрузочный тест Locust через контейнер API: 50 пользователей, 20 секунд, 859 запросов, 0 ошибок, около 45.7 запроса в секунду, p95 запроса /predict около 1.8 секунды при одном процессе uvicorn.

Подробные таблицы лежат в reports/benchmark/benchmark_report.md, JSON-отчёт в models/onnx/validation_report.json, отчёт квантизации в models/onnx/quantization_report.json.

## Структура репозитория

```text
├── .github/workflows/             # CI/CD: build-and-test, deploy, canary, rollback, monitor-drift
├── airflow/                       # DAG переобучения, Dockerfile и docker-compose для Airflow
├── deployment/
│   ├── docker/                    # backend.Dockerfile, frontend.Dockerfile, frontend, docker-compose
│   ├── k8s/base/                  # базовые манифесты backend, frontend, HPA, Ingress, NetworkPolicy
│   ├── k8s/overlays/              # staging и production (kustomize)
│   ├── k8s/observability/         # Prometheus, Grafana, Loki, Promtail, Alertmanager, node-exporter
│   ├── k8s/istio/                 # пример canary VirtualService
│   └── monitoring/                # конфиги Prometheus, Alertmanager, Loki, Promtail, Grafana
├── docs/                          # архитектура, развёртывание, security, runbook инцидентов
├── infrastructure/                # Terraform: modules/network, kubernetes, storage, monitoring; environments
├── models/                        # nn/ (model.pt, preprocessor.joblib, metadata.json), onnx/ (ONNX, отчёты)
├── monitoring/                    # simulate_drift.py, locustfile.py
├── reports/                       # benchmark/, drift/, retraining/
├── src/credit_scoring/
│   ├── nn/                        # model.py, train.py, export_onnx.py, validate_onnx.py, quantize.py, benchmark.py
│   ├── monitoring/                # metrics.py, logging_config.py, drift_evidently.py, performance_monitor.py
│   ├── retraining/                # triggers.py, promotion.py, pipeline.py
│   └── api/                       # main.py, inference.py
├── tests/                         # pytest: NN, ONNX, API, мониторинг, конфиги
├── Dockerfile                     # старый образ sklearn-версии
├── requirements-api.txt           # зависимости минимального ONNX runtime
├── requirements-mlops.txt         # зависимости MLOps-контура и обучения
├── requirements-gpu.txt           # пример установки PyTorch CUDA
├── params.yaml, dvc.yaml, dvc.lock
└── README.md
```

## Быстрый старт и команды

### Установка зависимостей

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements-dev.txt
pip install -r requirements-mlops.txt
pip install -e .
```

Для GPU-бенчмарков я ставил PyTorch CUDA отдельно:

```powershell
pip install torch==2.9.1+cu128 --extra-index-url https://download.pytorch.org/whl/cu128
```

### Подготовка данных

```powershell
python -m credit_scoring.data.download
python -m credit_scoring.data.make_dataset
python -m credit_scoring.data.validation data/processed/credit_card_clients.csv
```

### Нейросеть, ONNX, валидация и квантизация

```powershell
python -m credit_scoring.nn.train --data data/processed/credit_card_clients.csv --epochs 15 --version nn-v1.0.0 --output-dir models/nn
python -m credit_scoring.nn.export_onnx --model models/nn/model.pt --output models/onnx/nn_model.onnx
python -m credit_scoring.nn.validate_onnx --model models/nn/model.pt --onnx models/onnx/nn_model.onnx --preprocessor models/nn/preprocessor.joblib --data data/processed/credit_card_clients.csv --report models/onnx/validation_report.json
python -m credit_scoring.nn.quantize --fp32 models/onnx/nn_model.onnx --output models/onnx/nn_model_int8.onnx --report models/onnx/quantization_report.json
```

### Бенчмарки и нагрузочный тест

```powershell
python -m credit_scoring.nn.benchmark --data data/processed/credit_card_clients.csv --output-dir reports/benchmark
python -m locust -f monitoring/locustfile.py --headless -u 50 -r 10 -t 20s --host http://127.0.0.1:8000 --csv reports/benchmark/locust_50 --only-summary
```

### Docker и локальный стек

```powershell
docker build -f deployment/docker/backend.Dockerfile -t credit-scoring-backend:local .
docker build -f deployment/docker/frontend.Dockerfile -t credit-scoring-frontend:local .
docker compose -f deployment/docker/docker-compose.yml up -d --no-build
```

Локальные адреса:

- API: http://localhost:8000/docs
- Frontend: http://localhost:8081
- Prometheus: http://localhost:9090
- Grafana: http://localhost:3001 (admin/admin для локального запуска)
- Alertmanager: http://localhost:9093
- Loki: http://localhost:3100

DVC-стадия в backend.Dockerfile умеет забирать модель и препроцессор из DVC remote при сборке: я передаю аргументы DVC_PULL=1 и DVC_REMOTE_URL, а ключи кладу через BuildKit secret dvc_access_key и dvc_secret_key. Без remote стадия использует локальные артефакты из контекста сборки и сохраняет dvc.yaml, dvc.lock и params.yaml в /app/dvc_metadata.

### Terraform

```powershell
cd infrastructure/environments/staging
terraform init -backend=false
terraform validate
cd ../production
terraform init -backend=false
terraform validate
```

Реальный terraform apply я не запускал, потому что у меня нет доступа к облаку Yandex Cloud. Конфигурация прошла terraform fmt -check и terraform validate для staging и production. В модулях описаны VPC, Managed Kubernetes с CPU и GPU node groups, Object Storage с KMS и сервисными аккаунтами, логирование и дашборд Yandex Monitoring, remote state через S3-совместимый backend с use_lockfile.

### Kubernetes

```powershell
kubectl kustomize deployment/k8s/base > base.yaml
kubectl kustomize deployment/k8s/overlays/staging > staging.yaml
kubectl kustomize deployment/k8s/overlays/production > production.yaml
kubectl kustomize deployment/k8s/observability > observability.yaml
kubectl apply -k deployment/k8s/overlays/staging
```

Секреты (backend-secrets, kubeconfig, registry) не коммичу. В base лежит только secret.example.yaml. Манифесты проверены сборкой kustomize для base, staging, production и observability.

### Monitoring, дрифт, A/B и shadow

```powershell
python -m credit_scoring.monitoring.drift_evidently --data data/processed/credit_card_clients.csv --output-dir reports/drift
python -m credit_scoring.monitoring.performance_monitor --data data/processed/credit_card_clients.csv --output-dir reports/drift
python monitoring/simulate_drift.py --api-url http://localhost:8000 --batches 5 --batch-size 500
```

A/B и shadow задаются переменными окружения:

```powershell
$env:MODEL_B_PATH = "models/model.joblib"
$env:MODEL_B_BACKEND = "sklearn"
$env:MODEL_B_VERSION = "challenger-v2"
$env:AB_WEIGHT_B = "0.2"
$env:SHADOW_MODEL_PATH = "models/model.joblib"
$env:SHADOW_MODEL_BACKEND = "sklearn"
```

Заголовок X-AB-Variant позволяет принудительно выбрать A или B, заголовок X-Client-Id задаёт детерминированный хэш для распределения трафика. Модель B и shadow-модель логируют вероятности и расхождения в JSON-лог и Prometheus-метрики.

### Переобучение и Airflow

```powershell
python -m credit_scoring.retraining.pipeline --force --epochs 8 --output-dir reports/retraining
docker compose -f airflow/docker-compose.yml up airflow-init
docker compose -f airflow/docker-compose.yml up -d airflow-webserver airflow-scheduler
```

Подробнее про Airflow я записал в airflow/README.md. В reports/retraining/retrain_report.json лежит результат демонстрационного прогона: триггер сработал по флагу --force, кандидат обучен, сконвертирован в ONNX, провалидирован, квантизован, сравнен с чемпионом и продвинут по порогам ROC-AUC и F1, а в MLflow Registry появилась версия модели.

### Тесты и линтеры

```powershell
black --check src tests monitoring
flake8 src tests monitoring
pytest -q
```

На момент завершения работы все 47 тестов проходят.

## CI/CD

- build-and-test.yml: black, flake8, pytest, bandit, pip-audit, gitleaks, сборка и push образов, Trivy-скан.
- deploy-staging.yml: авто-деплой после успешного build-and-test на main, rollout status, smoke-тест, автоматический rollout undo при ошибке.
- deploy-production.yml: ручной запуск через GitHub Environment production, smoke-тест, автоматический откат.
- canary-release.yml: отдельный canary Deployment, Istio VirtualService с весами, контроль доли ошибок по Prometheus, промоут или откат.
- rollback.yml: ручной откат deployment backend/frontend в staging или production.
- monitor-drift.yml: Evidently по расписанию, создание issue при обнаружении дрифта.

## Ограничения и мои заметки

- У меня нет облачных учётных данных, поэтому terraform apply и реальный деплой в Yandex Cloud не выполнялись.
- Docker-стек проверен локально в Docker Desktop: образы backend и frontend собраны, контейнеры подняты, API, frontend proxy, Prometheus targets, Grafana dashboards и приём логов в Loki проверены.
- ONNX CUDA provider в локальной установке недоступен, поэтому GPU-замер сделан только для PyTorch CUDA, а рекомендация для GPU-нод дана с оговоркой.
- Airflow DAG проверен синтаксически в тестах и описан для запуска через Docker Compose; логика триггеров и promotion дополнительно покрыта юнит-тестами и локальным dry-run.
- Для архитектуры, развёртывания, безопасности и алертов я подготовил отдельные документы в папке docs.
