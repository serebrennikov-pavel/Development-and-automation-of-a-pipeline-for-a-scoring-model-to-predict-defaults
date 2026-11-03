FROM python:3.14-slim

WORKDIR /app

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PYTHONPATH=/app/src \
    MODEL_PATH=/app/models/model.joblib

COPY requirements-api.txt .
RUN pip install --upgrade pip && pip install -r requirements-api.txt

COPY src/ ./src/
COPY models/model.joblib ./models/model.joblib

EXPOSE 8000

CMD ["uvicorn", "credit_scoring.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
