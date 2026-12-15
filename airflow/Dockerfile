# Образ Airflow с кодом проекта и зависимостями для переобучения.
FROM apache/airflow:2.10.4

USER root
RUN apt-get update && apt-get install -y --no-install-recommends git && rm -rf /var/lib/apt/lists/*
RUN mkdir -p /opt/airflow/project && chown -R airflow:0 /opt/airflow/project
COPY src /opt/airflow/project/src
COPY pyproject.toml /opt/airflow/project/pyproject.toml
COPY requirements.txt /opt/airflow/project/requirements.txt
COPY requirements-mlops.txt /opt/airflow/project/requirements-mlops.txt
RUN chown -R airflow:0 /opt/airflow/project
USER airflow
RUN pip install --no-cache-dir -r /opt/airflow/project/requirements-mlops.txt &&     pip install --no-cache-dir -e /opt/airflow/project
