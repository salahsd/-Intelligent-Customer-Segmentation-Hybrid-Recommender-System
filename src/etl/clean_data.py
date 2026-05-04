"""
Data cleaning module.

Handles BOM characters, null values, date parsing, column
standardization, and deduplication before database loading.
"""

import pandas as pd

from src.config import DATE_COLUMNS
from src.utils.logger import get_logger

logger = get_logger(__name__)


def clean_column_names(dataframe: pd.DataFrame) -> pd.DataFrame:
    """Strip whitespace and BOM characters from column names."""
    dataframe.columns = [
        col.strip().replace("\ufeff", "") for col in dataframe.columns
    ]
    return dataframe


def parse_dates(dataframe: pd.DataFrame, table_name: str) -> pd.DataFrame:
    """
    Convert date string columns to proper datetime format.

    Uses ISO 8601 format: ``YYYY-MM-DD HH:MM:SS``.
    Invalid dates are coerced to NaT (Not a Time).
    """
    date_cols = DATE_COLUMNS.get(table_name, [])

    for col in date_cols:
        if col in dataframe.columns:
            dataframe[col] = pd.to_datetime(
                dataframe[col], errors="coerce"
            )
            null_count = dataframe[col].isna().sum()
            if null_count > 0:
                logger.info(
                    "  %s: %d null dates after parsing",
                    col,
                    null_count,
                )

    return dataframe


def handle_nulls(dataframe: pd.DataFrame, table_name: str) -> pd.DataFrame:
    """
    Handle null values according to column type.

    - Text columns: replace NaN with None (PostgreSQL NULL).
    - Numeric columns: keep NaN (will become NULL in PostgreSQL).
    """
    text_columns = dataframe.select_dtypes(include=["object"]).columns

    for col in text_columns:
        null_count = dataframe[col].isna().sum()
        if null_count > 0:
            dataframe[col] = dataframe[col].where(dataframe[col].notna(), None)

    total_nulls = dataframe.isna().sum().sum()
    if total_nulls > 0:
        logger.info("  Total null cells in '%s': %d", table_name, total_nulls)

    return dataframe


def deduplicate(
    dataframe: pd.DataFrame,
    table_name: str,
    pk_columns: list,
) -> pd.DataFrame:
    """
    Remove duplicate rows based on primary key columns.

    Keeps the first occurrence.
    """
    before = len(dataframe)
    dataframe = dataframe.drop_duplicates(subset=pk_columns, keep="first")
    after = len(dataframe)

    removed = before - after
    if removed > 0:
        logger.warning(
            "  Removed %d duplicate rows from '%s' on %s",
            removed,
            table_name,
            pk_columns,
        )

    return dataframe


def clean_table(dataframe: pd.DataFrame, table_name: str) -> pd.DataFrame:
    """
    Apply all cleaning steps to a single table.

    Steps:
        1. Clean column names (BOM, whitespace).
        2. Parse date columns.
        3. Handle null values.
        4. Deduplicate on primary keys (where applicable).
    """
    logger.info("Cleaning table: %s (%d rows)", table_name, len(dataframe))

    dataframe = clean_column_names(dataframe)
    dataframe = parse_dates(dataframe, table_name)
    dataframe = handle_nulls(dataframe, table_name)

    # Primary key deduplication
    pk_map = {
        "customers": ["customer_id"],
        "orders": ["order_id"],
        "order_items": ["order_id", "order_item_id"],
        "order_payments": ["order_id", "payment_sequential"],
        "order_reviews": ["review_id"],
        "products": ["product_id"],
        "sellers": ["seller_id"],
        "category_translation": ["product_category_name"],
    }

    if table_name in pk_map:
        dataframe = deduplicate(dataframe, table_name, pk_map[table_name])

    logger.info("Cleaning complete: %s → %d rows", table_name, len(dataframe))

    return dataframe
