"""Проверки целостности конфигураций инфраструктуры, манифестов и DAG."""

import ast
import json
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_yaml_configs_are_valid():
    paths = [
        "deployment/docker/docker-compose.yml",
        "deployment/monitoring/prometheus.yml",
        "deployment/monitoring/alert.rules.yml",
        "deployment/monitoring/alertmanager.yml",
        "deployment/monitoring/loki-config.yml",
        "deployment/monitoring/promtail-config.yml",
        "deployment/monitoring/promtail-k8s.yml",
        "deployment/k8s/base/kustomization.yaml",
        "deployment/k8s/overlays/staging/kustomization.yaml",
        "deployment/k8s/overlays/production/kustomization.yaml",
        "deployment/k8s/observability/kustomization.yaml",
        "airflow/docker-compose.yml",
    ]
    for relative in paths:
        path = PROJECT_ROOT / relative
        assert path.exists(), relative
        yaml.safe_load(path.read_text(encoding="utf-8"))


def test_workflows_are_valid_yaml():
    workflows = sorted((PROJECT_ROOT / ".github" / "workflows").glob("*.yml"))
    names = {path.name for path in workflows}
    assert {
        "build-and-test.yml",
        "deploy-staging.yml",
        "deploy-production.yml",
        "canary-release.yml",
        "rollback.yml",
    }.issubset(names)
    for path in workflows:
        yaml.safe_load(path.read_text(encoding="utf-8"))


def test_grafana_dashboards_are_valid_json():
    dashboards = sorted(
        (PROJECT_ROOT / "deployment" / "monitoring" / "grafana" / "dashboards").glob("*.json")
    )
    assert len(dashboards) >= 3
    for path in dashboards:
        data = json.loads(path.read_text(encoding="utf-8"))
        assert "panels" in data
        assert data["panels"]


def test_terraform_modules_and_envs_exist():
    for module in ("network", "kubernetes", "storage", "monitoring"):
        assert (PROJECT_ROOT / "infrastructure" / "modules" / module / "main.tf").exists()
    for env in ("staging", "production"):
        main = PROJECT_ROOT / "infrastructure" / "environments" / env / "main.tf"
        assert main.exists()
        text = main.read_text(encoding="utf-8")
        assert 'module "network"' in text
        assert 'module "kubernetes"' in text
        assert 'module "storage"' in text
        assert 'module "monitoring"' in text
        assert 'backend "s3"' in text


def test_airflow_dag_is_valid_python():
    dag_path = PROJECT_ROOT / "airflow" / "dags" / "retrain_dag.py"
    assert dag_path.exists()
    source = dag_path.read_text(encoding="utf-8")
    ast.parse(source)
    assert "credit_scoring_retrain" in source
    assert "detect_trigger" in source
