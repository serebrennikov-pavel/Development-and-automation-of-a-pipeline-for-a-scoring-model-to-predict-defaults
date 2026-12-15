#!/usr/bin/env bash
# Скрипт настраивает DVC remote в Yandex Object Storage из выходов Terraform.
set -euo pipefail

ENV_NAME="${1:-staging}"
cd "$(dirname "$0")/../environments/${ENV_NAME}"

DVC_URL="$(terraform output -raw dvc_remote_url)"
ACCESS_KEY="$(terraform output -raw storage_access_key)"
SECRET_KEY="$(terraform output -raw storage_secret_key)"

cd "$(dirname "$0")/../../.."
dvc remote add -d yandex_storage "${DVC_URL}" --force
dvc remote modify yandex_storage endpointurl "https://storage.yandexcloud.net"
dvc remote modify yandex_storage access_key_id "${ACCESS_KEY}"
dvc remote modify yandex_storage secret_access_key "${SECRET_KEY}"
echo "DVC remote yandex_storage настроен на ${DVC_URL}"
