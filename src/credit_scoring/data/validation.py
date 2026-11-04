"""Набор правил (suite) Pandera для валидации датасета клиентов кредитных карт.

Набор правил фиксирует контракт для входящих данных: типы столбцов, обязательные
поля, отсутствие пропусков (null) в ключевых признаках и допустимые диапазоны значений.
Функция 'validate_dataset' выбрасывает 'pandera.errors.SchemaErrors' при нарушении
контракта, что используется в автотестах для проверки отсева аномальных данных.

Использование:
    python -m credit_scoring.data.validation [CSV_PATH]
"""

import argparse
import sys
from pathlib import Path

import pandas as pd
from pandera.pandas import Check, Column, DataFrameSchema

from credit_scoring.config import (
    BILL_AMOUNT_COLUMNS,
    PAY_AMOUNT_COLUMNS,
    PAY_STATUS_COLUMNS,
    PROCESSED_DATA_FILE,
    TARGET_COLUMN,
)

PAY_STATUS_MIN, PAY_STATUS_MAX = -2, 9


def build_schema() -> DataFrameSchema:
    """Формирует схему Pandera (набор правил валидации) для очищенного датасета."""
    columns: dict[str, Column] = {
        "ID": Column(int, nullable=False),
        "LIMIT_BAL": Column(
            int,
            Check.in_range(0, 1_000_000),
            nullable=False,
            description="Кредитный лимит, NT$",
        ),
        "SEX": Column(int, Check.isin([1, 2]), nullable=False),
        "EDUCATION": Column(
            int,
            Check.isin([1, 2, 3, 4]),
            nullable=False,
            description="Коды 1..4 после очистки",
        ),
        "MARRIAGE": Column(int, Check.isin([1, 2, 3]), nullable=False),
        "AGE": Column(int, Check.in_range(18, 100), nullable=False),
        TARGET_COLUMN: Column(int, Check.isin([0, 1]), nullable=False),
    }
    for name in PAY_STATUS_COLUMNS:
        columns[name] = Column(int, Check.in_range(PAY_STATUS_MIN, PAY_STATUS_MAX), nullable=False)
    for name in BILL_AMOUNT_COLUMNS:
        columns[name] = Column(int, nullable=False)  # отрицательный баланс допустим (переплата)
    for name in PAY_AMOUNT_COLUMNS:
        columns[name] = Column(int, Check.greater_than_or_equal_to(0), nullable=False)
    return DataFrameSchema(columns=columns, strict=True, coerce=False)


def validate_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """Проверяет *df* по схеме Pandera; выбрасывает SchemaErrors при нарушениях."""
    return build_schema().validate(df, lazy=True)


def validate_file(csv_path: Path | str = PROCESSED_DATA_FILE) -> bool:
    """Загружает CSV-файл и валидирует его. Возвращает True при успешной проверке."""
    df = pd.read_csv(csv_path)
    validate_dataset(df)
    print(f"Validation PASSED for {csv_path} ({df.shape[0]} rows, {df.shape[1]} columns)")
    return True


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv_path", nargs="?", default=str(PROCESSED_DATA_FILE))
    args = parser.parse_args(argv)
    validate_file(args.csv_path)


if __name__ == "__main__":
    sys.exit(main())
