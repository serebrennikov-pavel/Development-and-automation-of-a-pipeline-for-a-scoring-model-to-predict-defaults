# Входные переменные окружения production.

variable "cloud_id" {
  type        = string
  description = "Идентификатор облака Yandex Cloud"
}

variable "folder_id" {
  type        = string
  description = "Идентификатор каталога Yandex Cloud"
}

variable "yc_token" {
  type        = string
  sensitive   = true
  default     = null
  description = "IAM-токен или OAuth-токен (лучше передавать через переменную окружения YC_TOKEN)"
}

variable "zone" {
  type        = string
  default     = "ru-central1-a"
  description = "Основная зона доступности"
}

variable "zones" {
  type        = list(string)
  default     = ["ru-central1-a", "ru-central1-b"]
  description = "Зоны для подсетей"
}

variable "subnet_cidrs" {
  type        = list(string)
  default     = ["10.20.0.0/24", "10.20.1.0/24"]
  description = "CIDR-диапазоны подсетей"
}

variable "kubernetes_version" {
  type        = string
  default     = "1.30"
  description = "Версия Kubernetes"
}

variable "public_api" {
  type        = bool
  default     = true
  description = "Публичный доступ к API кластера"
}

variable "bucket_name" {
  type        = string
  description = "Уникальное имя бакета Object Storage"
}

variable "bucket_max_size" {
  type        = number
  default     = 10737418240
  description = "Лимит размера бакета в байтах"
}

variable "log_retention_period" {
  type        = string
  default     = "30d"
  description = "Срок хранения логов"
}
