"""Скачивание датасета 'Default of Credit Card Clients' из репозитория UCI ML.

Зеркала на Kaggle требуют авторизации, поэтому скрипт использует публичные ссылки UCI.
Основной URL отдаёт оригинальный файл .xls; архив .zip сохранён как резервный вариант.

Использование:
    python -m credit_scoring.data.download [--output PATH] [--url URL]
"""

import argparse
import sys
import zipfile
from pathlib import Path

import requests

from credit_scoring.config import DATA_RAW_DIR, RAW_DATA_FILE

UCI_XLS_URL = (
    "https://archive.ics.uci.edu/ml/machine-learning-databases/00350/"
    "default%20of%20credit%20card%20clients.xls"
)
UCI_ZIP_URL = "https://archive.ics.uci.edu/static/public/350/default+of+credit+card+clients.zip"

CHUNK_SIZE = 1 << 16  # 64 КиБ
TIMEOUT_SECONDS = 300


def download_file(url: str, dest: Path, timeout: int = TIMEOUT_SECONDS) -> Path:
    """Потоково скачивает файл по *url* в *dest*, создавая родительские директории."""
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with requests.get(url, stream=True, timeout=timeout) as response:
        response.raise_for_status()
        with open(dest, "wb") as file:
            for chunk in response.iter_content(chunk_size=CHUNK_SIZE):
                file.write(chunk)
    return dest


def download_dataset(output: Path = RAW_DATA_FILE, url: str = UCI_XLS_URL) -> Path:
    """Скачивает сырой датасет в *output* (по умолчанию: data/raw/...).

    При недоступности основного URL переключается на резервное ZIP-зеркало UCI.
    """
    output = Path(output)
    try:
        path = download_file(url, output)
    except requests.RequestException as exc:
        print(f"Primary URL failed ({exc}); trying the zipped UCI mirror...")
        zip_path = DATA_RAW_DIR / "dataset.zip"
        download_file(UCI_ZIP_URL, zip_path)
        with zipfile.ZipFile(zip_path) as archive:
            xls_members = [n for n in archive.namelist() if n.lower().endswith(".xls")]
            if not xls_members:
                raise RuntimeError("No .xls file inside the UCI zip archive") from exc
            with archive.open(xls_members[0]) as source, open(output, "wb") as target:
                target.write(source.read())
        zip_path.unlink()
        path = output
    size_mb = path.stat().st_size / (1024 * 1024)
    print(f"Dataset saved to {path} ({size_mb:.1f} MB)")
    return path


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=RAW_DATA_FILE, help="Путь сохранения .xls")
    parser.add_argument("--url", default=UCI_XLS_URL, help="Переопределить URL загрузки")
    args = parser.parse_args(argv)
    download_dataset(output=args.output, url=args.url)


if __name__ == "__main__":
    sys.exit(main())
