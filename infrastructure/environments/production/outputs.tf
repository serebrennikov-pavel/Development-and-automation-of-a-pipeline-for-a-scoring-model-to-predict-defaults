# Выходные значения окружения production.

output "network_id" {
  value       = module.network.network_id
  description = "Сеть VPC"
}

output "cluster_id" {
  value       = module.kubernetes.cluster_id
  description = "Кластер Kubernetes"
}

output "cluster_endpoint" {
  value       = module.kubernetes.cluster_endpoint
  description = "Endpoint кластера"
}

output "bucket_name" {
  value       = module.storage.bucket_name
  description = "Бакет DVC и артефактов"
}

output "dvc_remote_url" {
  value       = module.storage.dvc_remote_url
  description = "URL DVC remote"
}

output "logs_group_id" {
  value       = module.monitoring.logs_group_id
  description = "Лог-группа Yandex Logging"
}
