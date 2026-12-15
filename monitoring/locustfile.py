"""Нагрузочный тест REST API кредитного скоринга через Locust."""

from locust import HttpUser, between, task

PAYLOAD = {
    "LIMIT_BAL": 200000,
    "SEX": 2,
    "EDUCATION": 2,
    "MARRIAGE": 1,
    "AGE": 34,
    "PAY_0": 0,
    "PAY_2": 0,
    "PAY_3": 0,
    "PAY_4": 0,
    "PAY_5": 0,
    "PAY_6": 0,
    "BILL_AMT1": 50000,
    "BILL_AMT2": 48000,
    "BILL_AMT3": 47000,
    "BILL_AMT4": 46000,
    "BILL_AMT5": 45000,
    "BILL_AMT6": 44000,
    "PAY_AMT1": 5000,
    "PAY_AMT2": 5000,
    "PAY_AMT3": 4000,
    "PAY_AMT4": 4000,
    "PAY_AMT5": 4500,
    "PAY_AMT6": 4500,
}


class ScoringUser(HttpUser):
    """Я имитирую клиента, который вызывает скоринг и служебные эндпоинты."""

    wait_time = between(0.05, 0.2)

    @task(8)
    def predict(self):
        """Я отправляю запрос на скоринг одного клиента."""
        self.client.post("/predict", json=PAYLOAD, name="/predict")

    @task(1)
    def health(self):
        """Я проверяю готовность сервиса."""
        self.client.get("/health", name="/health")

    @task(1)
    def model_info(self):
        """Я запрашиваю сведения о версии загруженной модели."""
        self.client.get("/model-info", name="/model-info")
