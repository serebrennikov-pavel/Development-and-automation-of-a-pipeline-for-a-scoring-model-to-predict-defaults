terraform {
  required_providers {
    yandex = {
      source  = "yandex-cloud/yandex"
      version = "~> 0.130"
    }
  }
}

# Сетевой модуль: VPC, подсети в двух зонах и security groups.

variable "name" {
  type        = string
  description = "Префикс имени сетевых ресурсов"
}

variable "folder_id" {
  type        = string
  description = "Идентификатор каталога Yandex Cloud"
}

variable "zones" {
  type        = list(string)
  default     = ["ru-central1-a", "ru-central1-b"]
  description = "Зоны доступности для подсетей"
}

variable "subnet_cidrs" {
  type        = list(string)
  default     = ["10.10.0.0/24", "10.10.1.0/24"]
  description = "CIDR-диапазоны подсетей"
}

resource "yandex_vpc_network" "main" {
  name      = "${var.name}-vpc"
  folder_id = var.folder_id
  labels = {
    project     = "credit-scoring"
    environment = var.name
  }
}

resource "yandex_vpc_subnet" "subnets" {
  count          = length(var.zones)
  name           = "${var.name}-subnet-${var.zones[count.index]}"
  folder_id      = var.folder_id
  zone           = var.zones[count.index]
  network_id     = yandex_vpc_network.main.id
  v4_cidr_blocks = [var.subnet_cidrs[count.index]]
}

resource "yandex_vpc_security_group" "k8s_nodes" {
  name       = "${var.name}-k8s-nodes-sg"
  folder_id  = var.folder_id
  network_id = yandex_vpc_network.main.id

  egress {
    protocol       = "ANY"
    description    = "Разрешаю исходящий трафик нодам кластера"
    v4_cidr_blocks = ["0.0.0.0/0"]
  }

  ingress {
    protocol       = "TCP"
    description    = "Внутренний трафик кластера"
    v4_cidr_blocks = ["10.10.0.0/16"]
    from_port      = 0
    to_port        = 65535
  }

  ingress {
    protocol       = "TCP"
    description    = "HTTP и HTTPS для ingress-контроллера"
    v4_cidr_blocks = ["0.0.0.0/0"]
    from_port      = 80
    to_port        = 443
  }
}

resource "yandex_vpc_security_group" "api" {
  name       = "${var.name}-api-sg"
  folder_id  = var.folder_id
  network_id = yandex_vpc_network.main.id

  ingress {
    protocol       = "TCP"
    description    = "HTTPS для API"
    v4_cidr_blocks = ["0.0.0.0/0"]
    port           = 443
  }

  ingress {
    protocol       = "TCP"
    description    = "HTTP для редиректа на HTTPS"
    v4_cidr_blocks = ["0.0.0.0/0"]
    port           = 80
  }

  egress {
    protocol       = "ANY"
    v4_cidr_blocks = ["0.0.0.0/0"]
  }
}

output "network_id" {
  value       = yandex_vpc_network.main.id
  description = "Идентификатор созданной сети VPC"
}

output "subnet_ids" {
  value       = yandex_vpc_subnet.subnets[*].id
  description = "Список идентификаторов подсетей"
}

output "k8s_security_group_id" {
  value       = yandex_vpc_security_group.k8s_nodes.id
  description = "Security group для нод Kubernetes"
}

output "api_security_group_id" {
  value       = yandex_vpc_security_group.api.id
  description = "Security group для публичного API"
}
