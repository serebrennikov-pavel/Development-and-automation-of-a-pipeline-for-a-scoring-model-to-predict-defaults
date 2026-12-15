#!/usr/bin/env bash
# Скрипт создаёт бакет для remote state и инициализирует Terraform окружения.
set -euo pipefail

ENV_NAME="${1:-staging}"
STATE_BUCKET="${STATE_BUCKET:-credit-scoring-tfstate-${ENV_NAME}}"

if ! command -v yc >/dev/null 2>&1; then
  echo "Утилита yc не найдена, установите Yandex Cloud CLI" >&2
  exit 1
fi

if ! yc storage bucket get "${STATE_BUCKET}" >/dev/null 2>&1; then
  echo "Создаю бакет для remote state: ${STATE_BUCKET}"
  yc storage bucket create --name "${STATE_BUCKET}" --versioning-enabled
fi

cd "$(dirname "$0")/../environments/${ENV_NAME}"
terraform init
terraform plan
