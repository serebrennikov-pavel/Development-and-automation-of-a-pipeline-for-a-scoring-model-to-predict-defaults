# Airflow: переобучение PD-модели

Я настроил DAG credit_scoring_retrain, который проверяет триггеры дрифта и деградации качества, запускает переобучение с экспортом ONNX и квантизацией, затем проверяет promotion-правила кандидата против чемпиона.

## Запуск через Docker Compose

1. Инициализируйте базу Airflow:

```bash
docker compose -f airflow/docker-compose.yml up airflow-init
```

2. Поднимите веб-интерфейс и планировщик:

```bash
docker compose -f airflow/docker-compose.yml up -d airflow-webserver airflow-scheduler
```

3. Откройте http://localhost:8080 (логин admin, пароль admin) и включите DAG credit_scoring_retrain.

Ручной запуск с принудительным переобучением:

```bash
docker compose -f airflow/docker-compose.yml exec airflow-scheduler airflow dags trigger credit_scoring_retrain -c '{"force": true}'
```

Ручной запуск по объёму новых данных:

```bash
docker compose -f airflow/docker-compose.yml exec airflow-scheduler airflow dags trigger credit_scoring_retrain -c '{"new_rows": 5000}'
```

## Локальный запуск без Airflow

```bash
PYTHONPATH=src python -m credit_scoring.retraining.pipeline --force --epochs 8
```
