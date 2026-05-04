"""
ETL pipeline: Load cleaned CSV data into PostgreSQL.

This module reads raw CSV files, cleans them, and inserts them
into PostgreSQL tables in the correct dependency order.
"""

import pandas as pd
from sqlalchemy import text

from src.config import CSV_FILES, get_settings
from src.utils.db_connection import get_engine
from src.utils.logger import get_logger
from src.etl.validate_data import run_full_validation
from src.etl.clean_data import clean_table

logger = get_logger(__name__)

# Tables must be loaded in this order to satisfy foreign key constraints.
LOAD_ORDER = [
    "customers",
    "sellers",
    "products",
    "category_translation",
    "orders",
    "order_items",
    "order_payments",
    "order_reviews",
    "geolocation",
]


def create_schema(engine) -> None:
    """
    Execute the SQL schema file to create all tables.

    This drops and recreates all tables — use with care.
    """
    from src.config import PROJECT_ROOT

    schema_path = PROJECT_ROOT / "docker" / "init.sql"

    if not schema_path.exists():
        raise FileNotFoundError(f"Schema file not found: {schema_path}")

    schema_sql = schema_path.read_text(encoding="utf-8")

    with engine.begin() as conn:
        conn.execute(text(schema_sql))

    logger.info("Database schema created successfully")


def load_table(engine, table_name: str) -> int:
    """
    Read, clean, and load a single CSV file into PostgreSQL.

    Returns the number of rows loaded.
    """
    csv_path = CSV_FILES[table_name]
    logger.info("Loading: %s ← %s", table_name, csv_path.name)

    # Read CSV
    dataframe = pd.read_csv(csv_path, encoding="utf-8")

    # Clean
    dataframe = clean_table(dataframe, table_name)

    # Load into PostgreSQL
    dataframe.to_sql(
        table_name,
        engine,
        if_exists="append",
        index=False,
        method="multi",
        chunksize=5000,
    )

    row_count = len(dataframe)
    logger.info("Loaded %s rows into '%s'", f"{row_count:,}", table_name)

    return row_count


def run_etl_pipeline() -> dict:
    """
    Execute the full ETL pipeline.

    Steps:
        1. Validate raw CSV files.
        2. Create PostgreSQL schema.
        3. Load tables in dependency order.

    Returns a dict mapping table names to row counts.
    """
    logger.info("=" * 60)
    logger.info("Starting ETL Pipeline")
    logger.info("=" * 60)

    # Step 1: Validate
    if not run_full_validation():
        raise ValueError("Data validation failed — aborting ETL pipeline")

    # Step 2: Create schema
    engine = get_engine()
    create_schema(engine)

    # Step 3: Load tables
    results = {}

    for table_name in LOAD_ORDER:
        try:
            row_count = load_table(engine, table_name)
            results[table_name] = row_count
        except Exception as error:
            logger.error("FAILED to load '%s': %s", table_name, error)
            raise

    # Summary
    total_rows = sum(results.values())
    logger.info("=" * 60)
    logger.info("ETL Pipeline Complete")
    logger.info("Total tables: %d", len(results))
    logger.info("Total rows: %s", f"{total_rows:,}")
    logger.info("=" * 60)

    return results


if __name__ == "__main__":
    run_etl_pipeline()
