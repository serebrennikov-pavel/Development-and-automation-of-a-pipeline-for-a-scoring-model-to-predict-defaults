# Развёртывание

## 1. Подготовка окружения

Я проверил сборку локально на Windows с Docker Desktop и Python 3.14. Перед деплоем в облако нужно установить terraform, kubectl и, при необходимости, istioctl.

## 2. Terraform

Порядок:

1. Создать сервисный аккаунт Yandex Cloud с правами на folder, Object Storage и Managed Kubernetes.
2. Задать `YC_TOKEN`, `cloud_id`, `folder_id` и уникальное имя бакета в terraform.tfvars.
3. Создать бакет для remote state скриптом infrastructure/scripts/init_backend.sh.
4. Выполнить terraform init, terraform plan, terraform apply в environment staging, затем production.

В модуле kubernetes я настроил CPU node group с автоскейлингом 2-10 и GPU node group с platform_id gpu-standard-v3. Публичный API кластера управляется переменной public_api. Для безопасности лучше отключить публичный API в production и ходить в кластер через bastion или VPN.

## 3. DVC remote

После создания Object Storage я запускаю infrastructure/scripts/dvc_remote_config.sh staging или production. Скрипт берёт выходы Terraform с ключами доступа и настраивает DVC remote.

Для сборки backend-образа с DVC я передаю:

```bash
docker build -f deployment/docker/backend.Dockerfile \
  --build-arg DVC_PULL=1 \
  --build-arg DVC_REMOTE_URL=s3://bucket/dvc \
  --secret id=dvc_access_key,src=access_key.txt \
  --secret id=dvc_secret_key,src=secret_key.txt \
  -t registry/credit-scoring-backend:tag .
```

Без DVC-remote образ собирается с локальными модельными артефактами, это удобно для локальной проверки.

## 4. Kubernetes

1. Создать namespace и секрет backend-secrets (опционально).
2. Применить base или overlay:
   ```bash
   kubectl apply -k deployment/k8s/overlays/production
   ```
3. Убедиться, что rollout прошёл:
   ```bash
   kubectl rollout status deployment/backend -n credit-scoring --timeout=300s
   kubectl rollout status deployment/frontend -n credit-scoring --timeout=300s
   ```
4. Применить observability-стек:
   ```bash
   kubectl apply -k deployment/k8s/observability
   ```
5. Создать секрет администратора Grafana:
   ```bash
   kubectl create secret generic grafana-admin -n monitoring --from-literal=password=сильный_пароль
   ```

Ingress настроен на nginx-ingress: путь /api идёт на backend:8000 с rewrite-target, путь / идёт на frontend:80. Также нужно установить nginx-ingress controller и cert-manager либо заменить secretName на существующий TLS-секрет.

## 5. Локальный Docker Compose

```bash
docker compose -f deployment/docker/docker-compose.yml up -d --no-build
```

Порты: API 8000, frontend 8081, Prometheus 9090, Grafana 3001, Alertmanager 9093, Loki 3100. В локальном compose пароли Grafana admin/admin нужны только для демонстрации и не должны использоваться в облаке.

## 6. Blue-Green и Canary

Основной RollingUpdate описан в Deployment. Для canary я подготовил deployment/k8s/istio/canary-virtualservice.yaml и workflow canary-release.yml. Workflow создаёт отдельный Deployment backend-canary с меткой version=v2, применяет VirtualService с весами, проверяет долю 5xx по Prometheus и либо промоутит образ, либо удаляет canary и возвращает прежний backend. Для Blue-Green я рекомендую переключать вес VirtualService на 100% после прогрева v2 и хранить предыдущий deployment до подтверждения стабильности.

## 7. Откат

Ручной откат выполняю workflow rollback.yml или команда:

```bash
kubectl rollout undo deployment/backend -n credit-scoring
```

Автоматический откат встроен в deploy-staging.yml и deploy-production.yml: при падении smoke-теста выполняется kubectl rollout undo.

## 8. GitHub Actions: секреты и kubeconfig

Для реального деплоя я добавляю секреты в Settings -> Environments -> staging (и отдельно production):

- `KUBE_CONFIG_STAGING`: kubeconfig кластера staging, закодированный в base64;
- `STAGING_URL`: публичный URL ingress staging для smoke-теста (например https://staging.example.com);
- `KUBE_CONFIG_PRODUCTION` и `PRODUCTION_URL`: аналогично для production.

Команды кодирования kubeconfig:

```powershell
$b64 = [Convert]::ToBase64String([IO.File]::ReadAllBytes("$env:USERPROFILE\.kube\config"))
$b64 | Set-Clipboard
```

```bash
base64 -w0 ~/.kube/config
```

Проверить kubeconfig локально:

```bash
base64 -d kubeconfig.b64 > ~/.kube/config
chmod 600 ~/.kube/config
kubectl config current-context
kubectl get nodes
```

Если `KUBE_CONFIG_STAGING` не задан, workflow deploy-staging завершается успешно, пишет предупреждение и пропускает шаги apply, rollout и smoke. Если секрет задан, но содержит некорректный base64 или невалидный kubeconfig, шаг Configure kubeconfig падает с понятной ошибкой до вызова kubectl apply. Для реального деплоя нужен работающий кластер Kubernetes и сетевой доступ к его API endpoint из GitHub Actions.

