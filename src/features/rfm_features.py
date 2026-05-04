"""
RFM Feature Engineering.

Calculates Recency, Frequency, and Monetary values for each unique
customer, then assigns RFM scores (1-5) using quantile binning.

These features form the foundation for K-Means customer segmentation.
"""

import pandas as pd
import numpy as np
from sqlalchemy import text

from src.utils.db_connection import get_engine
from src.utils.export_results import export_dataframe
from src.utils.logger import get_logger

logger = get_logger(__name__)


def extract_rfm_data(engine) -> pd.DataFrame:
    """
    Extract raw RFM data from PostgreSQL.

    Joins orders, order_items, and customers to compute per-customer
    metrics. Only delivered orders are included.
    """
    query = text("""
        WITH customer_orders AS (
            SELECT
                c.customer_unique_id,
                o.order_id,
                o.order_purchase_timestamp,
                SUM(oi.price + oi.freight_value) AS order_total

            FROM orders AS o
            INNER JOIN customers AS c
                ON o.customer_id = c.customer_id
            INNER JOIN order_items AS oi
                ON o.order_id = oi.order_id

            WHERE o.order_status = 'delivered'
              AND o.order_purchase_timestamp IS NOT NULL

            GROUP BY c.customer_unique_id, o.order_id, o.order_purchase_timestamp
        )

        SELECT
            customer_unique_id,
            MAX(order_purchase_timestamp) AS last_purchase_date,
            COUNT(DISTINCT order_id)      AS frequency,
            SUM(order_total)              AS monetary

        FROM customer_orders
        GROUP BY customer_unique_id;
    """)

    with engine.connect() as conn:
        dataframe = pd.read_sql(query, conn)

    logger.info("Extracted RFM data for %s customers", f"{len(dataframe):,}")
    return dataframe


def compute_rfm_scores(dataframe: pd.DataFrame) -> pd.DataFrame:
    """
    Compute RFM values and assign quantile-based scores (1-5).

    Recency: days since last purchase (lower = better → higher score).
    Frequency: number of orders (higher = better → higher score).
    Monetary: total spend (higher = better → higher score).
    """
    # Calculate recency in days
    reference_date = dataframe["last_purchase_date"].max() + pd.Timedelta(days=1)

    dataframe["recency"] = (
        reference_date - pd.to_datetime(dataframe["last_purchase_date"])
    ).dt.days

    dataframe["monetary"] = dataframe["monetary"].round(2)

    # Average Order Value
    dataframe["avg_order_value"] = (
        dataframe["monetary"] / dataframe["frequency"]
    ).round(2)

    # Assign RFM scores using quantile binning (1-5)
    # Recency: lower is better, so labels are reversed
    dataframe["rfm_r_score"] = pd.qcut(
        dataframe["recency"],
        q=5,
        labels=[5, 4, 3, 2, 1],
        duplicates="drop",
    ).astype(int)

    dataframe["rfm_f_score"] = pd.qcut(
        dataframe["frequency"].rank(method="first"),
        q=5,
        labels=[1, 2, 3, 4, 5],
        duplicates="drop",
    ).astype(int)

    dataframe["rfm_m_score"] = pd.qcut(
        dataframe["monetary"],
        q=5,
        labels=[1, 2, 3, 4, 5],
        duplicates="drop",
    ).astype(int)

    # Drop helper columns
    dataframe = dataframe.drop(columns=["last_purchase_date"])

    logger.info("RFM scores computed successfully")
    logger.info("  Recency  range: %d - %d days", dataframe["recency"].min(), dataframe["recency"].max())
    logger.info("  Frequency range: %d - %d", dataframe["frequency"].min(), dataframe["frequency"].max())
    logger.info("  Monetary range: %.2f - %.2f", dataframe["monetary"].min(), dataframe["monetary"].max())

    return dataframe


def enrich_with_reviews(engine, rfm_df: pd.DataFrame) -> pd.DataFrame:
    """
    Add average review score per customer.
    """
    query = text("""
        SELECT
            c.customer_unique_id,
            ROUND(AVG(r.review_score)::numeric, 2) AS avg_review_score
        FROM order_reviews AS r
        INNER JOIN orders AS o ON r.order_id = o.order_id
        INNER JOIN customers AS c ON o.customer_id = c.customer_id
        WHERE o.order_status = 'delivered'
        GROUP BY c.customer_unique_id;
    """)

    with engine.connect() as conn:
        reviews = pd.read_sql(query, conn)

    rfm_df = rfm_df.merge(reviews, on="customer_unique_id", how="left")
    rfm_df["avg_review_score"] = rfm_df["avg_review_score"].fillna(0)

    logger.info("Enriched with review scores: %d customers have reviews",
                (rfm_df["avg_review_score"] > 0).sum())

    return rfm_df


def enrich_with_payments(engine, rfm_df: pd.DataFrame) -> pd.DataFrame:
    """
    Add preferred payment method per customer.
    """
    query = text("""
        SELECT
            c.customer_unique_id,
            p.payment_type,
            COUNT(*) AS usage_count
        FROM order_payments AS p
        INNER JOIN orders AS o ON p.order_id = o.order_id
        INNER JOIN customers AS c ON o.customer_id = c.customer_id
        WHERE o.order_status = 'delivered'
        GROUP BY c.customer_unique_id, p.payment_type;
    """)

    with engine.connect() as conn:
        payments = pd.read_sql(query, conn)

    # Keep the most-used payment type per customer
    preferred = (
        payments
        .sort_values("usage_count", ascending=False)
        .drop_duplicates(subset=["customer_unique_id"], keep="first")
        [["customer_unique_id", "payment_type"]]
        .rename(columns={"payment_type": "preferred_payment"})
    )

    rfm_df = rfm_df.merge(preferred, on="customer_unique_id", how="left")
    rfm_df["preferred_payment"] = rfm_df["preferred_payment"].fillna("unknown")

    return rfm_df


def enrich_with_category_diversity(engine, rfm_df: pd.DataFrame) -> pd.DataFrame:
    """
    Add category diversity: number of unique product categories purchased.
    """
    query = text("""
        SELECT
            c.customer_unique_id,
            COUNT(DISTINCT p.product_category_name) AS category_diversity
        FROM order_items AS oi
        INNER JOIN orders AS o ON oi.order_id = o.order_id
        INNER JOIN customers AS c ON o.customer_id = c.customer_id
        INNER JOIN products AS p ON oi.product_id = p.product_id
        WHERE o.order_status = 'delivered'
          AND p.product_category_name IS NOT NULL
        GROUP BY c.customer_unique_id;
    """)

    with engine.connect() as conn:
        diversity = pd.read_sql(query, conn)

    rfm_df = rfm_df.merge(diversity, on="customer_unique_id", how="left")
    rfm_df["category_diversity"] = rfm_df["category_diversity"].fillna(0).astype(int)

    return rfm_df


def build_rfm_features() -> pd.DataFrame:
    """
    Full RFM feature engineering pipeline.

    Steps:
        1. Extract base RFM from PostgreSQL.
        2. Compute RFM scores.
        3. Enrich with review scores.
        4. Enrich with preferred payment.
        5. Enrich with category diversity.
        6. Export to CSV.
    """
    logger.info("=" * 60)
    logger.info("Building RFM Features")
    logger.info("=" * 60)

    engine = get_engine()

    # Step 1-2: Extract and score
    rfm_df = extract_rfm_data(engine)
    rfm_df = compute_rfm_scores(rfm_df)

    # Step 3-5: Enrich
    rfm_df = enrich_with_reviews(engine, rfm_df)
    rfm_df = enrich_with_payments(engine, rfm_df)
    rfm_df = enrich_with_category_diversity(engine, rfm_df)

    # Step 6: Export
    export_dataframe(rfm_df, "customer_rfm_features.csv")

    logger.info("RFM features complete: %s customers, %d features",
                f"{len(rfm_df):,}", len(rfm_df.columns))

    return rfm_df


if __name__ == "__main__":
    build_rfm_features()
