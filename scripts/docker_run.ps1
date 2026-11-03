$ErrorActionPreference = "Stop"
docker run --rm -p 8000:8000 --name credit-scoring-api credit-scoring-pd:latest
