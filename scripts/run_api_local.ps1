$ErrorActionPreference = "Stop"
& ".\.venv\Scripts\python.exe" -m uvicorn credit_scoring.api.main:app --host 0.0.0.0 --port 8000
