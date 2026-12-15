# Архитектура системы

Я спроектировал архитектуру как набор независимо развёртываемых компонентов, чтобы обновление модели, фронтенда и мониторинга происходило без простоя и без потери наблюдаемости.

## Компоненты

| Компонент | Назначение | Где описан |
| :--- | :--- | :--- |
| Обучение MLP | Обучение PyTorch-нейросети на признаках кредитного скоринга | src/credit_scoring/nn/train.py |
| Экспорт и валидация ONNX | Конвертация PyTorch в ONNX, проверка численного совпадения | src/credit_scoring/nn/export_onnx.py, validate_onnx.py |
| Квантизация | Динамическая квантизация INT8 и отчёт качества | src/credit_scoring/nn/quantize.py |
| Бенчмарк | Замеры CPU/GPU, p50/p95/p99, throughput | src/credit_scoring/nn/benchmark.py |
| REST API | Инференс ONNX Runtime, A/B, shadow, Prometheus, JSON-логи | src/credit_scoring/api/main.py |
| Frontend | Форма ввода признаков и вызов /api/predict через nginx proxy | deployment/docker/frontend |
| Инфраструктура | VPC, Kubernetes, Object Storage, Monitoring | infrastructure |
| Контейнеры | Multi-stage backend с DVC-стадией, multi-stage frontend | deployment/docker |
| K8s | RollingUpdate, HPA, ConfigMap/Secret, Service, Ingress, PDB, NetworkPolicy | deployment/k8s |
| CI/CD | Сборка, тесты, security scan, деплой, canary, rollback | .github/workflows |
| Наблюдаемость | Prometheus, Grafana, Loki, Promtail, Alertmanager | deployment/monitoring |
| Дрифт | Evidently и PSI, мониторинг деградации качества | src/credit_scoring/monitoring |
| Переобучение | Триггеры, promotion, Airflow DAG | src/credit_scoring/retraining, airflow |

## Поток запроса

1. Клиент отправляет JSON с 23 исходными признаками в /predict.
2. FastAPI валидирует поля через Pydantic.
3. Выбирается вариант A или B по заголовку X-AB-Variant или по хэшу X-Client-Id.
4. Признаки проходят build_features и сохранённый ColumnTransformer.
5. ONNX Runtime считает вероятность дефолта.
6. Ответ возвращает default_prediction, default_probability, model_version и variant.
7. В фоне при включённой shadow-модели считается альтернативный прогноз и пишется расхождение.
8. Метрики обновляются для Prometheus, событие пишется JSON-строкой в stdout и файл лога.

## Поток переобучения

1. Evidently-скрипт и performance_monitor формируют reports/drift/latest_summary.json.
2. Триггеры проверяют дрифт, PSI, падение ROC-AUC/F1 и объём новых строк.
3. При срабатывании пайплайн обучает кандидата, экспортирует ONNX, валидирует и квантизует его.
4. promotion-правила сравнивают кандидата с чемпионом по ROC-AUC и F1.
5. При успехе артефакты копируются в models/nn и models/onnx, модель регистрируется в MLflow Model Registry, далее CI/CD может обновить образ и выполнить canary.

## Принятые решения

- Я выбрал ONNX Runtime CPU для продакшн-инференса, потому что он показал самую низкую задержку на CPU при малом размере модели.
- Я вынес препроцессор из графа ONNX в joblib, потому что ColumnTransformer с OneHotEncoder проще версионировать рядом с моделью и проверять тестами.
- Я добавил INT8-вариант как компактный артефакт с минимальной потерей качества, но рекомендую выбирать между FP32 и INT8 по результатам реального профиля трафика.
- Я оставил legacy-бэкенд sklearn по env MODEL_BACKEND=sklearn, чтобы старые тесты и модели продолжали работать.
