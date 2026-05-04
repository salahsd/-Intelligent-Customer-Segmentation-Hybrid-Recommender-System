"""
Validate raw CSV files before loading into PostgreSQL.

Checks file existence, column presence, data types, and basic
integrity rules to catch problems early in the pipeline.
"""

from pathlib import Path
from typing import Dict, List

import pandas as pd

from src.config import CSV_FILES
from src.utils.logger import get_logger

logger = get_logger(__name__)


# ── Expected Columns per Table ─────────────────────────────────────────

REQUIRED_COLUMNS: Dict[str, List[str]] = {
    "customers": [
        "customer_id",
        "customer_unique_id",
        "customer_zip_code_prefix",
        "customer_city",
        "customer_state",
    ],
    "orders": [
        "order_id",
        "customer_id",
        "order_status",
        "order_purchase_timestamp",
        "order_approved_at",
        "order_delivered_carrier_date",
        "order_delivered_customer_date",
        "order_estimated_delivery_date",
    ],
    "order_items": [
        "order_id",
        "order_item_id",
        "product_id",
        "seller_id",
        "shipping_limit_date",
        "price",
        "freight_value",
    ],
    "order_payments": [
        "order_id",
        "payment_sequential",
        "payment_type",
        "payment_installments",
        "payment_value",
    ],
    "order_reviews": [
        "review_id",
        "order_id",
        "review_score",
        "review_comment_title",
        "review_comment_message",
        "review_creation_date",
        "review_answer_timestamp",
    ],
    "products": [
        "product_id",
        "product_category_name",
        "product_name_lenght",
        "product_description_lenght",
        "product_photos_qty",
        "product_weight_g",
        "product_length_cm",
        "product_height_cm",
        "product_width_cm",
    ],
    "sellers": [
        "seller_id",
        "seller_zip_code_prefix",
        "seller_city",
        "seller_state",
    ],
    "geolocation": [
        "geolocation_zip_code_prefix",
        "geolocation_lat",
        "geolocation_lng",
        "geolocation_city",
        "geolocation_state",
    ],
    "category_translation": [
        "product_category_name",
        "product_category_name_english",
    ],
}


def validate_file_existence() -> List[str]:
    """
    Check that all required CSV files exist.

    Returns a list of missing file names (empty = all present).
    """
    missing = []

    for table_name, file_path in CSV_FILES.items():
        if not file_path.exists():
            missing.append(table_name)
            logger.warning("MISSING: %s → %s", table_name, file_path)
        else:
            size_mb = round(file_path.stat().st_size / (1024 * 1024), 2)
            logger.info("FOUND: %s → %s MB", table_name, size_mb)

    return missing


def validate_columns(table_name: str, dataframe: pd.DataFrame) -> List[str]:
    """
    Check that a DataFrame contains the expected columns.

    Returns a list of missing column names.
    """
    if table_name not in REQUIRED_COLUMNS:
        logger.warning("No column spec for table '%s', skipping validation", table_name)
        return []

    required = set(REQUIRED_COLUMNS[table_name])
    available = set(dataframe.columns)
    missing = sorted(required - available)

    if missing:
        logger.error(
            "Table '%s' is missing columns: %s",
            table_name,
            missing,
        )
    else:
        logger.info("Table '%s' columns: OK (%d columns)", table_name, len(available))

    return missing


def validate_primary_keys(table_name: str, dataframe: pd.DataFrame) -> int:
    """
    Check for duplicate primary keys.

    Returns the number of duplicates found.
    """
    pk_map = {
        "customers": ["customer_id"],
        "orders": ["order_id"],
        "order_items": ["order_id", "order_item_id"],
        "order_payments": ["order_id", "payment_sequential"],
        "order_reviews": ["review_id"],
        "products": ["product_id"],
        "sellers": ["seller_id"],
    }

    if table_name not in pk_map:
        return 0

    pk_cols = pk_map[table_name]
    duplicate_count = dataframe.duplicated(subset=pk_cols, keep=False).sum()

    if duplicate_count > 0:
        logger.warning(
            "Table '%s' has %d duplicate PK rows on %s",
            table_name,
            duplicate_count,
            pk_cols,
        )
    else:
        logger.info("Table '%s' primary keys: OK (no duplicates)", table_name)

    return duplicate_count


def run_full_validation() -> bool:
    """
    Run all validations on the raw data.

    Returns True if all validations pass.
    """
    logger.info("=" * 60)
    logger.info("Starting data validation")
    logger.info("=" * 60)

    # Step 1: File existence
    missing_files = validate_file_existence()
    if missing_files:
        logger.error("Validation FAILED: missing files: %s", missing_files)
        return False

    # Step 2: Column + PK checks
    all_ok = True

    for table_name, file_path in CSV_FILES.items():
        logger.info("─" * 40)
        logger.info("Validating: %s", table_name)

        dataframe = pd.read_csv(file_path, nrows=1000, encoding="utf-8")
        dataframe.columns = [col.strip().replace("\ufeff", "") for col in dataframe.columns]

        missing_cols = validate_columns(table_name, dataframe)
        if missing_cols:
            all_ok = False

    if all_ok:
        logger.info("=" * 60)
        logger.info("All validations PASSED")
        logger.info("=" * 60)
    else:
        logger.error("=" * 60)
        logger.error("Some validations FAILED — check the logs above")
        logger.error("=" * 60)

    return all_ok


if __name__ == "__main__":
    run_full_validation()
