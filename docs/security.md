# Безопасность конфигурации

Я придерживаюсь следующих правил:

- В репозитории нет токенов облака, паролей Grafana, ключей DVC и kubeconfig. Вместо них используются переменные окружения, GitHub Environments и Kubernetes Secrets.
- backend-secrets в base-манифестах только пример. Реальный секрет я создаю командой kubectl create secret.
- В Terraform передаю токен через переменную окружения YC_TOKEN или переменную sensitive, не коммичу terraform.tfvars.
- Сервисные аккаунты получают только необходимые роли: storage.editor для DVC, editor и k8s.clusters.agent для кластера, container-registry.images.puller для нод.
- В Kubernetes под backend работает под non-root uid 10001, с allowPrivilegeEscalation false, readOnlyRootFilesystem true и capabilities drop ALL. NetworkPolicy ограничивает входящий трафик только frontend, ingress-nginx и monitoring.
- В Docker-образе backend нет компиляторов и torch, установлены только зависимости инференса из колёс, собранных в builder-стадии.
- В CI включены bandit для статического анализа Python, pip-audit для уязвимостей зависимостей, gitleaks для поиска секретов и Trivy для сканирования образов.
- В Grafana локальный пароль admin/admin предназначен только для демонстрации; в production пароль передаётся через секрет.
