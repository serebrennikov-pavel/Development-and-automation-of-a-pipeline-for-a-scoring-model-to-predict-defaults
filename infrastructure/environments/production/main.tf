# Окружение production: провайдер Yandex Cloud и вызовы модулей инфраструктуры.

terraform {
  required_version = ">= 1.10.0"
  required_providers {
    yandex = {
      source  = "yandex-cloud/yandex"
      version = "~> 0.130"
    }
  }

  backend "s3" {
    endpoint                    = "https://storage.yandexcloud.net"
    bucket                      = "credit-scoring-tfstate-production"
    key                         = "production/terraform.tfstate"
    region                      = "ru-central1"
    skip_credentials_validation = true
    skip_region_validation      = true
    skip_requesting_account_id  = true
    skip_s3_checksum            = true
    use_lockfile                = true
  }
}

provider "yandex" {
  cloud_id  = var.cloud_id
  folder_id = var.folder_id
  zone      = var.zone
  token     = var.yc_token
}

locals {
  prefix = "credit-scoring-production"
}

module "network" {
  source       = "../../modules/network"
  name         = local.prefix
  folder_id    = var.folder_id
  zones        = var.zones
  subnet_cidrs = var.subnet_cidrs
}

module "kubernetes" {
  source             = "../../modules/kubernetes"
  name               = local.prefix
  folder_id          = var.folder_id
  network_id         = module.network.network_id
  subnet_ids         = module.network.subnet_ids
  security_group_id  = module.network.k8s_security_group_id
  zone               = var.zone
  kubernetes_version = var.kubernetes_version
  public_api         = var.public_api
  cpu_min_nodes      = 2
  cpu_max_nodes      = 10
  cpu_initial_nodes  = 2
  cpu_cores          = 4
  cpu_memory         = 8
  cpu_disk_size      = 64
  gpu_min_nodes      = 1
  gpu_max_nodes      = 2
  gpu_initial_nodes  = 1
  preemptible        = false
}

module "storage" {
  source      = "../../modules/storage"
  name        = local.prefix
  folder_id   = var.folder_id
  bucket_name = var.bucket_name
  max_size    = var.bucket_max_size
}

module "monitoring" {
  source           = "../../modules/monitoring"
  name             = local.prefix
  folder_id        = var.folder_id
  retention_period = var.log_retention_period
}
