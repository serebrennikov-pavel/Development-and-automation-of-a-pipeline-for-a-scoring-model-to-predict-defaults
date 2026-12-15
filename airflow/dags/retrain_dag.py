"""DAG автоматического переобучения PD-модели по данным, дрифту и метрикам."""

import json
from datetime import datetime, timedelta

from airflow import DAG
from airflow.operators.bash import BashOperator
from airflow.operators.empty import EmptyOperator
from airflow.operators.python import BranchPythonOperator, PythonOperator

PROJECT_DIR = "/opt/airflow/project"
DRIFT_REPORT = f"{PROJECT_DIR}/reports/drift/latest_summary.json"
PERFORMANCE_REPORT = f"{PROJECT_DIR}/reports/drift/performance_decay_report.json"
RETRAIN_REPORT = f"{PROJECT_DIR}/reports/retraining/retrain_report.json"


def detect_trigger(**context):
    """Я проверяю триггеры переобучения и возвращаю имя следующей задачи."""
    import os
    import sys

    sys.path.insert(0, f"{PROJECT_DIR}/src")
    from credit_scoring.retraining.triggers import TriggerConfig, should_retrain

    drift_report = None
    performance_report = None
    if os.path.exists(DRIFT_REPORT):
        with open(DRIFT_REPORT, encoding="utf-8") as file:
            drift_report = json.load(file)
    if os.path.exists(PERFORMANCE_REPORT):
        with open(PERFORMANCE_REPORT, encoding="utf-8") as file:
            performance_report = json.load(file)
    new_rows = int(
        context.get("dag_run", None).conf.get("new_rows", 0) if context.get("dag_run") else 0
    )
    force = bool(
        context.get("dag_run", None).conf.get("force", False) if context.get("dag_run") else False
    )
    decision = should_retrain(
        drift_report=drift_report,
        performance_report=performance_report,
        new_rows=new_rows,
        force=force,
        config=TriggerConfig(),
    )
    context["ti"].xcom_push(key="trigger_decision", value=decision)
    return "retrain" if decision["should_retrain"] else "skip_retraining"


def check_result(**context):
    """Я проверяю отчёт переобучения и возвращаю решение для логирования."""
    import os
    import sys

    sys.path.insert(0, f"{PROJECT_DIR}/src")
    if not os.path.exists(RETRAIN_REPORT):
        return "no_report"
    with open(RETRAIN_REPORT, encoding="utf-8") as file:
        report = json.load(file)
    action = report.get("action", "unknown")
    print(f"Решение пайплайна переобучения: {action}")
    return action


def notify(**context):
    """Я печатаю итог переобучения в лог задачи Airflow."""
    trigger_decision = context["ti"].xcom_pull(task_ids="detect_trigger", key="trigger_decision")
    print(f"Триггер переобучения: {json.dumps(trigger_decision, ensure_ascii=False)}")


default_args = {
    "owner": "ml-platform",
    "depends_on_past": False,
    "retries": 2,
    "retry_delay": timedelta(minutes=5),
    "email_on_failure": False,
    "email_on_retry": False,
}

with DAG(
    dag_id="credit_scoring_retrain",
    description="Переобучение PD-модели по дрифту, деградации качества и объёму новых данных",
    default_args=default_args,
    schedule="@daily",
    start_date=datetime(2024, 1, 1),
    catchup=False,
    max_active_runs=1,
    tags=["credit-scoring", "mlops", "retraining"],
) as dag:
    detect_trigger_task = BranchPythonOperator(
        task_id="detect_trigger",
        python_callable=detect_trigger,
        provide_context=True,
    )
    retrain = BashOperator(
        task_id="retrain",
        bash_command=(
            "cd ${PROJECT_DIR} && PYTHONPATH=${PROJECT_DIR}/src "
            "python -m credit_scoring.retraining.pipeline --force --epochs 8 "
            "--drift-report ${DRIFT_REPORT} --performance-report ${PERFORMANCE_REPORT} "
            "--output-dir ${PROJECT_DIR}/reports/retraining"
        ),
        execution_timeout=timedelta(hours=1),
    )
    check = PythonOperator(
        task_id="check_result",
        python_callable=check_result,
        provide_context=True,
    )
    skip_retraining = EmptyOperator(task_id="skip_retraining")
    notify_task = PythonOperator(
        task_id="notify",
        python_callable=notify,
        provide_context=True,
        trigger_rule="all_done",
    )

    detect_trigger_task >> [retrain, skip_retraining]
    retrain >> check >> notify_task
    skip_retraining >> notify_task
