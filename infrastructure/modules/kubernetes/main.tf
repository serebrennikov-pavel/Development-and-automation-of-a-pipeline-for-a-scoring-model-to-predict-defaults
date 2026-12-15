terraform {
  required_providers {
    yandex = {
      source  = "yandex-cloud/yandex"
      version = "~> 0.130"
    }
  }
}

# Модуль управляемого Kubernetes: кластер, CPU и GPU группы нод, IAM и KMS.

variable "name" {
  type        = string
  description = "Префикс имени кластера и групп нод"
}

variable "folder_id" {
  type        = string
  description = "Идентификатор каталога Yandex Cloud"
}

variable "network_id" {
  type        = string
  description = "Идентификатор сети VPC"
}

variable "subnet_ids" {
  type        = list(string)
  description = "Идентификаторы подсетей кластера"
}

variable "security_group_id" {
  type        = string
  description = "Security group для нод кластера"
}

variable "zone" {
  type        = string
  default     = "ru-central1-a"
  description = "Зона размещения мастер-узла и нод"
}

variable "kubernetes_version" {
  type        = string
  default     = "1.30"
  description = "Версия Kubernetes"
}

variable "public_api" {
  type        = bool
  default     = true
  description = "Публиковать API кластера в интернет"
}

variable "cpu_min_nodes" {
  type        = number
  default     = 2
  description = "Минимальное число CPU-нод"
}

variable "cpu_max_nodes" {
  type        = number
  default     = 10
  description = "Максимальное число CPU-нод"
}

variable "cpu_initial_nodes" {
  type        = number
  default     = 2
  description = "Начальное число CPU-нод"
}

variable "cpu_cores" {
  type        = number
  default     = 4
  description = "Число CPU-ядер на ноду"
}

variable "cpu_memory" {
  type        = number
  default     = 8
  description = "Память одной CPU-ноды в ГБ"
}

variable "cpu_disk_size" {
  type        = number
  default     = 64
  description = "Размер диска CPU-ноды в ГБ"
}

variable "gpu_min_nodes" {
  type        = number
  default     = 0
  description = "Минимальное число GPU-нод"
}

variable "gpu_max_nodes" {
  type        = number
  default     = 2
  description = "Максимальное число GPU-нод"
}

variable "gpu_initial_nodes" {
  type        = number
  default     = 0
  description = "Начальное число GPU-нод"
}

variable "preemptible" {
  type        = bool
  default     = false
  description = "Использовать прерываемые ноды"
}

resource "yandex_iam_service_account" "cluster" {
  name      = "${var.name}-cluster-sa"
  folder_id = var.folder_id
}

resource "yandex_iam_service_account" "nodes" {
  name      = "${var.name}-nodes-sa"
  folder_id = var.folder_id
}

resource "yandex_resourcemanager_folder_iam_member" "cluster_editor" {
  folder_id = var.folder_id
  role      = "editor"
  member    = "serviceAccount:${yandex_iam_service_account.cluster.id}"
}

resource "yandex_resourcemanager_folder_iam_member" "cluster_agent" {
  folder_id = var.folder_id
  role      = "k8s.clusters.agent"
  member    = "serviceAccount:${yandex_iam_service_account.cluster.id}"
}

resource "yandex_resourcemanager_folder_iam_member" "nodes_editor" {
  folder_id = var.folder_id
  role      = "editor"
  member    = "serviceAccount:${yandex_iam_service_account.nodes.id}"
}

resource "yandex_resourcemanager_folder_iam_member" "nodes_puller" {
  folder_id = var.folder_id
  role      = "container-registry.images.puller"
  member    = "serviceAccount:${yandex_iam_service_account.nodes.id}"
}

resource "yandex_resourcemanager_folder_iam_member" "cluster_network" {
  folder_id = var.folder_id
  role      = "vpc.publicAdmin"
  member    = "serviceAccount:${yandex_iam_service_account.cluster.id}"
}

resource "yandex_kms_symmetric_key" "k8s" {
  name              = "${var.name}-k8s-key"
  folder_id         = var.folder_id
  default_algorithm = "AES_128"
}

resource "yandex_kubernetes_cluster" "main" {
  name       = "${var.name}-cluster"
  folder_id  = var.folder_id
  network_id = var.network_id

  master {
    version   = var.kubernetes_version
    public_ip = var.public_api

    zonal {
      zone      = var.zone
      subnet_id = var.subnet_ids[0]
    }

    security_group_ids = [var.security_group_id]
  }

  service_account_id      = yandex_iam_service_account.cluster.id
  node_service_account_id = yandex_iam_service_account.nodes.id

  kms_provider {
    key_id = yandex_kms_symmetric_key.k8s.id
  }

  network_policy_provider = "CALICO"

  depends_on = [
    yandex_resourcemanager_folder_iam_member.cluster_editor,
    yandex_resourcemanager_folder_iam_member.cluster_agent,
    yandex_resourcemanager_folder_iam_member.cluster_network,
  ]
}

resource "yandex_kubernetes_node_group" "cpu" {
  cluster_id = yandex_kubernetes_cluster.main.id
  name       = "${var.name}-cpu-nodes"
  version    = var.kubernetes_version

  instance_template {
    platform_id = "standard-v2"

    network_interface {
      nat                = true
      subnet_ids         = var.subnet_ids
      security_group_ids = [var.security_group_id]
    }

    resources {
      memory        = var.cpu_memory
      cores         = var.cpu_cores
      core_fraction = 50
    }

    boot_disk {
      type = "network-ssd"
      size = var.cpu_disk_size
    }

    scheduling_policy {
      preemptible = var.preemptible
    }
  }

  scale_policy {
    auto_scale {
      min     = var.cpu_min_nodes
      max     = var.cpu_max_nodes
      initial = var.cpu_initial_nodes
    }
  }

  allocation_policy {
    location {
      zone = var.zone
    }
  }

  depends_on = [
    yandex_resourcemanager_folder_iam_member.nodes_editor,
    yandex_resourcemanager_folder_iam_member.nodes_puller,
  ]
}

resource "yandex_kubernetes_node_group" "gpu" {
  cluster_id = yandex_kubernetes_cluster.main.id
  name       = "${var.name}-gpu-nodes"
  version    = var.kubernetes_version

  instance_template {
    platform_id = "gpu-standard-v3"

    network_interface {
      nat                = false
      subnet_ids         = var.subnet_ids
      security_group_ids = [var.security_group_id]
    }

    resources {
      memory        = 32
      cores         = 8
      gpus          = 1
      core_fraction = 100
    }

    boot_disk {
      type = "network-ssd"
      size = 100
    }

    scheduling_policy {
      preemptible = var.preemptible
    }
  }

  scale_policy {
    auto_scale {
      min     = var.gpu_min_nodes
      max     = var.gpu_max_nodes
      initial = var.gpu_initial_nodes
    }
  }

  allocation_policy {
    location {
      zone = var.zone
    }
  }
}

output "cluster_id" {
  value       = yandex_kubernetes_cluster.main.id
  description = "Идентификатор кластера Kubernetes"
}

output "cluster_endpoint" {
  value       = yandex_kubernetes_cluster.main.master[0].external_v4_endpoint
  description = "Публичный endpoint мастер-узла"
}

output "cluster_sa_id" {
  value       = yandex_iam_service_account.cluster.id
  description = "Сервисный аккаунт кластера"
}
