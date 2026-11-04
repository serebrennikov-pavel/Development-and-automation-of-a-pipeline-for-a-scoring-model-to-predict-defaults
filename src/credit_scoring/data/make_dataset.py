"""Загрузка сырого файла UCI .xls и формирование очищенного датасета.

Этапы очистки:
  * пропуск первой строки Excel, содержащей групповые заголовки (header=1);
  * нормализация имён столбцов ('default payment next month' -> 'default');
  * удаление полных дубликатов строк (без учёта идентификатора клиента ID);
  * приведение числовых столбцов к корректным типам;
  * объединение редких/недокументированных кодов категорий:
    EDUCATION {0, 5, 6} -> 4 ('прочее'), MARRIAGE 0 -> 3 ('прочее').

Использование:
    python -m credit_scoring.data.make_dataset [RAW_PATH] [OUTPUT_PATH]
"""

import argparse
import sys
from pathlib import Path

import pandas as pd

from credit_scoring.config import (
    PROCESSED_DATA_FILE,
    RAW_DATA_FILE,
    TARGET_COLUMN,
)

RENAME_MAP = {"default payment next month": TARGET_COLUMN}

# Недокументированные и редкие коды категорий объединяются в категорию «прочее».
EDUCATION_OTHER = {0, 5, 6}
MARRIAGE_OTHER = {0}


def load_raw_data(raw_path: Path | str = RAW_DATA_FILE) -> pd.DataFrame:
    """Читает исходный файл Excel (настоящая шапка таблицы находится во второй строке)."""
    return pd.read_excel(raw_path, header=1, engine="calamine")


def clean_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """Возвращает очищенную копию исходного датафрейма."""
    df = df.rename(columns=RENAME_MAP).copy()
    df = df.drop_duplicates(subset=[c for c in df.columns if c != "ID"]).reset_index(drop=True)

    numeric_columns = [c for c in df.columns if c != "ID"]
    df[numeric_columns] = df[numeric_columns].apply(pd.to_numeric, errors="raise")

    df["EDUCATION"] = df["EDUCATION"].replace({code: 4 for code in EDUCATION_OTHER})
    df["MARRIAGE"] = df["MARRIAGE"].replace({code: 3 for code in MARRIAGE_OTHER})
    return df


def make_dataset(
    raw_path: Path | str = RAW_DATA_FILE, output_path: Path | str = PROCESSED_DATA_FILE
) -> Path:
    """Выполняет полное преобразование raw -> processed и сохраняет результат в CSV."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df = clean_dataset(load_raw_data(raw_path))
    df.to_csv(output_path, index=False)
    print(f"Processed dataset saved to {output_path} ({df.shape[0]} rows, {df.shape[1]} columns)")
    return output_path


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw_path", nargs="?", default=str(RAW_DATA_FILE))
    parser.add_argument("output_path", nargs="?", default=str(PROCESSED_DATA_FILE))
    args = parser.parse_args(argv)
    make_dataset(args.raw_path, args.output_path)


if __name__ == "__main__":
    sys.exit(main())
