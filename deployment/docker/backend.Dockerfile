# syntax=docker/dockerfile:1.7
# Многостадийная сборка backend: builder, DVC-стадия и минимальный runtime.

FROM python:3.14-slim AS builder
WORKDIR /build
COPY requirements-api.txt ./
RUN pip wheel --no-cache-dir --wheel-dir /wheels -r requirements-api.txt

FROM python:3.14-slim AS dvc
WORKDIR /app
RUN pip install --no-cache-dir "dvc[s3]"
COPY .dvc ./.dvc
COPY dvc.yaml dvc.lock params.yaml .dvcignore ./
COPY data/raw/default_of_credit_card_clients.xls.dvc ./data/raw/
COPY models/onnx/nn_model_int8.onnx ./local_artifacts/onnx/nn_model_int8.onnx
COPY models/nn/preprocessor.joblib ./local_artifacts/nn/preprocessor.joblib
COPY models/nn/metadata.json ./local_artifacts/nn/metadata.json
ARG DVC_PULL=0
ARG DVC_REMOTE_URL=""
RUN --mount=type=secret,id=dvc_access_key,required=false \
    --mount=type=secret,id=dvc_secret_key,required=false \
    mkdir -p /artifacts/onnx /artifacts/nn /dvc_meta && \
    cp dvc.yaml dvc.lock params.yaml /dvc_meta/ && \
    if [ "$DVC_PULL" = "1" ] && [ -n "$DVC_REMOTE_URL" ]; then \
      dvc remote add -d storage "$DVC_REMOTE_URL"; \
      dvc remote modify storage endpointurl https://storage.yandexcloud.net; \
      if [ -f /run/secrets/dvc_access_key ]; then \
        dvc remote modify storage access_key_id "$$(cat /run/secrets/dvc_access_key)"; \
        dvc remote modify storage secret_access_key "$$(cat /run/secrets/dvc_secret_key)"; \
      fi; \
      dvc pull models/onnx/nn_model_int8.onnx.dvc models/nn/preprocessor.joblib.dvc models/nn/metadata.json.dvc || true; \
      if [ -f models/onnx/nn_model_int8.onnx ]; then cp models/onnx/nn_model_int8.onnx /artifacts/onnx/nn_model_int8.onnx; fi; \
      if [ -f models/nn/preprocessor.joblib ]; then cp models/nn/preprocessor.joblib /artifacts/nn/preprocessor.joblib; fi; \
      if [ -f models/nn/metadata.json ]; then cp models/nn/metadata.json /artifacts/nn/metadata.json; fi; \
    fi; \
    if [ ! -f /artifacts/onnx/nn_model_int8.onnx ]; then \
      cp ./local_artifacts/onnx/nn_model_int8.onnx /artifacts/onnx/nn_model_int8.onnx; \
    fi; \
    cp ./local_artifacts/nn/preprocessor.joblib /artifacts/nn/preprocessor.joblib; \
    cp ./local_artifacts/nn/metadata.json /artifacts/nn/metadata.json

FROM python:3.14-slim AS runtime
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONPATH=/app/src \
    MODEL_BACKEND=onnx \
    MODEL_PATH=/app/models/onnx/nn_model_int8.onnx \
    PREPROCESSOR_PATH=/app/models/nn/preprocessor.joblib \
    MODEL_METADATA_PATH=/app/models/nn/metadata.json \
    LOG_FILE=/app/logs/api.log
WORKDIR /app
RUN groupadd --gid 10001 appuser && \
    useradd --uid 10001 --gid 10001 --create-home appuser && \
    mkdir -p /app/models /app/logs && \
    chown -R appuser:appuser /app
COPY --from=builder /wheels /wheels
COPY requirements-api.txt /tmp/requirements-api.txt
RUN pip install --no-cache-dir --no-index --find-links=/wheels -r /tmp/requirements-api.txt && \
    pip install --no-cache-dir --upgrade "setuptools>=78.1.1" && \
    find /usr/local/lib/python3.14/site-packages -type d -name sboms -prune -exec rm -rf {} + && \
    rm -f /usr/local/lib/python3.14/site-packages/pip/_vendor/vendor.txt /usr/local/lib/python3.14/site-packages/pip/_vendor/bom.cdx.json && \
    rm -rf /wheels /tmp/requirements-api.txt
COPY --chown=appuser:appuser src/ /app/src/
COPY --from=dvc --chown=appuser:appuser /artifacts/ /app/models/
COPY --from=dvc --chown=appuser:appuser /dvc_meta/ /app/dvc_metadata/
USER appuser
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=3)"
CMD ["uvicorn", "credit_scoring.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
