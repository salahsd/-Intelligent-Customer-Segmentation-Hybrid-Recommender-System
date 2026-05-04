"""
Product feature engineering.

Builds product feature vectors used by the content-based
recommender. Includes category encoding, price normalization,
and physical attribute processing.
"""

import pandas as pd
import numpy as np
from sqlalchemy import text

from src.utils.db_connection import get_engine
from src.utils.export_results import export_dataframe
from src.utils.logger import get_logger

logger = get_logger(__name__)


def extract_product_data(engine) -> pd.DataFrame:
    """
    Extract product details with English category names and sales stats.
    """
    query = text("""
        SELECT
            p.product_id,
            COALESCE(ct.product_category_name_english, p.product_category_name, 'unknown')
                AS category,
            p.product_weight_g,
            p.product_length_cm,
            p.product_height_cm,
            p.product_width_cm,
            p.product_photos_qty,

            -- Sales statistics
            COUNT(DISTINCT oi.order_id) AS times_ordered,
            ROUND(AVG(oi.price)::numeric, 2) AS avg_price,
            ROUND(AVG(oi.freight_value)::numeric, 2) AS avg_freight,

            -- Review statistics
            ROUND(AVG(r.review_score)::numeric, 2) AS avg_review_score,
            COUNT(r.review_id) AS review_count

        FROM products AS p
        LEFT JOIN category_translation AS ct
            ON p.product_category_name = ct.product_category_name
        LEFT JOIN order_items AS oi
            ON p.product_id = oi.product_id
        LEFT JOIN orders AS o
            ON oi.order_id = o.order_id AND o.order_status = 'delivered'
        LEFT JOIN order_reviews AS r
            ON o.order_id = r.order_id

        GROUP BY
            p.product_id,
            ct.product_category_name_english,
            p.product_category_name,
            p.product_weight_g,
            p.product_length_cm,
            p.product_height_cm,
            p.product_width_cm,
            p.product_photos_qty;
    """)

    with engine.connect() as conn:
        dataframe = pd.read_sql(query, conn)

    logger.info("Extracted %s products", f"{len(dataframe):,}")
    return dataframe


def compute_product_features(dataframe: pd.DataFrame) -> pd.DataFrame:
    """
    Engineer additional product features.

    - Volume estimate from dimensions.
    - Price tier categorization.
    - Popularity score.
    """
    # Volume (cm³)
    dataframe["volume_cm3"] = (
        dataframe["product_length_cm"].fillna(0)
        * dataframe["product_height_cm"].fillna(0)
        * dataframe["product_width_cm"].fillna(0)
    ).astype(int)

    # Price tier
    dataframe["price_tier"] = pd.cut(
        dataframe["avg_price"].fillna(0),
        bins=[0, 50, 150, 500, float("inf")],
        labels=["budget", "mid_range", "premium", "luxury"],
        include_lowest=True,
    ).astype(str)

    # Popularity score (normalized orders × review score)
    max_orders = dataframe["times_ordered"].max()
    if max_orders > 0:
        dataframe["popularity_score"] = (
            (dataframe["times_ordered"] / max_orders)
            * dataframe["avg_review_score"].fillna(3)
        ).round(4)
    else:
        dataframe["popularity_score"] = 0.0

    # Fill remaining nulls
    numeric_cols = dataframe.select_dtypes(include=[np.number]).columns
    dataframe[numeric_cols] = dataframe[numeric_cols].fillna(0)

    logger.info("Product features computed: %d features", len(dataframe.columns))
    return dataframe


def build_product_features() -> pd.DataFrame:
    """
    Full product feature engineering pipeline.
    """
    logger.info("=" * 60)
    logger.info("Building Product Features")
    logger.info("=" * 60)

    engine = get_engine()

    dataframe = extract_product_data(engine)
    dataframe = compute_product_features(dataframe)

    export_dataframe(dataframe, "product_features.csv")

    logger.info("Product features complete: %s products", f"{len(dataframe):,}")
    return dataframe


if __name__ == "__main__":
    build_product_features()
