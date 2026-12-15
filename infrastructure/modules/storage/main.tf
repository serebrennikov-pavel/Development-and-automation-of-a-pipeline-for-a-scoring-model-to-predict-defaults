terraform {
  required_providers {
    yandex = {
      source  = "yandex-cloud/yandex"
      version = "~> 0.130"
    }
  }
}

# Модуль Object Storage: бакет для DVC и артефактов, версионирование и шифрование KMS.

variable "name" {
  type        = string
  description = "Префикс имени ресурсов хранилища"
}

variable "folder_id" {
  type        = string
  description = "Идентификатор каталога Yandex Cloud"
}

variable "bucket_name" {
  type        = string
  description = "Глобально уникальное имя бакета"
}

variable "max_size" {
  type        = number
  default     = 10737418240
  description = "Максимальный объём бакета в байтах"
}

resource "yandex_iam_service_account" "storage" {
  name      = "${var.name}-storage-sa"
  folder_id = var.folder_id
}

resource "yandex_resourcemanager_folder_iam_member" "storage_admin" {
  folder_id = var.folder_id
  role      = "storage.editor"
  member    = "serviceAccount:${yandex_iam_service_account.storage.id}"
}

resource "yandex_kms_symmetric_key" "bucket" {
  name              = "${var.name}-bucket-key"
  folder_id         = var.folder_id
  default_algorithm = "AES_128"
}

resource "yandex_iam_service_account_static_access_key" "storage" {
  service_account_id = yandex_iam_service_account.storage.id
  description        = "Ключ доступа для DVC remote"
}

resource "yandex_storage_bucket" "artifacts" {
  bucket                = var.bucket_name
  folder_id             = var.folder_id
  default_storage_class = "STANDARD"
  max_size              = var.max_size

  versioning {
    enabled = true
  }

  server_side_encryption_configuration {
    rule {
      apply_server_side_encryption_by_default {
        kms_master_key_id = yandex_kms_symmetric_key.bucket.id
        sse_algorithm     = "aws:kms"
      }
    }
  }

  depends_on = [
    yandex_resourcemanager_folder_iam_member.storage_admin,
  ]
}

output "bucket_name" {
  value       = yandex_storage_bucket.artifacts.bucket
  description = "Имя созданного бакета"
}

output "dvc_remote_url" {
  value       = "s3://${yandex_storage_bucket.artifacts.bucket}/dvc"
  description = "URL DVC remote в Object Storage"
}

output "storage_access_key" {
  value       = yandex_iam_service_account_static_access_key.storage.access_key
  sensitive   = true
  description = "Access key для DVC remote"
}

output "storage_secret_key" {
  value       = yandex_iam_service_account_static_access_key.storage.secret_key
  sensitive   = true
  description = "Secret key для DVC remote"
}

output "storage_service_account_id" {
  value       = yandex_iam_service_account.storage.id
  description = "ID сервисного аккаунта хранилища"
}
