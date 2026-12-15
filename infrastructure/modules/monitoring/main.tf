terraform {
  required_providers {
    yandex = {
      source  = "yandex-cloud/yandex"
      version = "~> 0.130"
    }
  }
}

# Модуль мониторинга Yandex Cloud: лог-группа и дашборд с ключевыми метриками.

variable "name" {
  type        = string
  description = "Префикс имени ресурсов мониторинга"
}

variable "folder_id" {
  type        = string
  description = "Идентификатор каталога Yandex Cloud"
}

variable "retention_period" {
  type        = string
  default     = "30d"
  description = "Срок хранения логов"
}

resource "yandex_logging_group" "main" {
  name             = "${var.name}-logs"
  folder_id        = var.folder_id
  retention_period = var.retention_period
  description      = "Централизованные логи кредитного скоринга"
}

resource "yandex_monitoring_dashboard" "main" {
  name        = "${var.name}-dashboard"
  folder_id   = var.folder_id
  description = "Дашборд метрик API, нод и дрифта"
  title       = "Credit Scoring ${var.name}"

  widgets {
    position {
      x = 0
      y = 0
      w = 12
      h = 6
    }
    title {
      text = "Частота HTTP-запросов"
      size = "TITLE_SIZE_S"
    }
    chart {
      chart_id    = "api-request-rate"
      title       = "Частота HTTP-запросов"
      description = "RPS API кредитного скоринга"
      queries {
        target {
          query = "credit_scoring_http_requests_total"
        }
      }
      visualization_settings {
        type = "line"
      }
    }
  }

  widgets {
    position {
      x = 12
      y = 0
      w = 12
      h = 6
    }
    title {
      text = "Задержка инференса"
      size = "TITLE_SIZE_S"
    }
    chart {
      chart_id    = "inference-latency"
      title       = "Задержка инференса"
      description = "Гистограмма длительности инференса модели"
      queries {
        target {
          query = "credit_scoring_inference_duration_seconds"
        }
      }
      visualization_settings {
        type = "line"
      }
    }
  }
}

output "logs_group_id" {
  value       = yandex_logging_group.main.id
  description = "ID лог-группы Yandex Logging"
}

output "dashboard_id" {
  value       = yandex_monitoring_dashboard.main.id
  description = "ID дашборда Yandex Monitoring"
}
