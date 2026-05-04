"""
Content-Based Filtering Recommender.

Recommends products similar to what a customer has already purchased,
based on product features: category, price tier, weight, volume, etc.

"Products similar to what you've bought..."
"""

import pandas as pd
import numpy as np
import joblib
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics.pairwise import cosine_similarity
from sqlalchemy import text

from src.config import MODEL_ARTIFACTS_DIR, PROCESSED_DATA_DIR
from src.utils.db_connection import get_engine
from src.utils.logger import get_logger

logger = get_logger(__name__)

# Features used for content similarity
CONTENT_FEATURES = [
    "avg_price",
    "avg_freight",
    "product_weight_g",
    "volume_cm3",
    "product_photos_qty",
    "avg_review_score",
    "times_ordered",
    "category_encoded",
]


def load_product_features() -> pd.DataFrame:
    """Load product features from the processed CSV."""
    path = PROCESSED_DATA_DIR / "product_features.csv"
    if not path.exists():
        raise FileNotFoundError(
            f"Product features not found: {path}\n"
            "Run: python -m src.features.product_features"
        )
    return pd.read_csv(path)


def build_content_similarity_matrix(product_df: pd.DataFrame) -> tuple:
    """
    Build a product similarity matrix from content features.

    Returns:
        - similarity_matrix: dense matrix (products × products)
        - product_index: mapping product_id → row index
    """
    # Encode category
    le = LabelEncoder()
    product_df["category_encoded"] = le.fit_transform(
        product_df["category"].fillna("unknown")
    )

    # Select and fill features
    features = product_df[CONTENT_FEATURES].fillna(0).values

    # Scale
    scaler = StandardScaler()
    scaled_features = scaler.fit_transform(features)

    # Compute pairwise cosine similarity
    similarity_matrix = cosine_similarity(scaled_features)

    # Product index
    product_index = {
        pid: idx for idx, pid in enumerate(product_df["product_id"].values)
    }

    logger.info("Content similarity matrix: %d × %d products",
                similarity_matrix.shape[0], similarity_matrix.shape[1])

    return similarity_matrix, product_index, le, scaler


def get_customer_products(engine, customer_unique_id: str) -> list:
    """Get all product_ids a customer has purchased."""
    query = text("""
        SELECT DISTINCT oi.product_id
        FROM order_items AS oi
        INNER JOIN orders AS o ON oi.order_id = o.order_id
        INNER JOIN customers AS c ON o.customer_id = c.customer_id
        WHERE c.customer_unique_id = :cid
          AND o.order_status = 'delivered';
    """)

    with engine.connect() as conn:
        result = conn.execute(query, {"cid": customer_unique_id})
        return [row[0] for row in result]


def recommend_content_based(
    customer_unique_id: str,
    similarity_matrix: np.ndarray,
    product_index: dict,
    engine=None,
    purchased_products: list = None,
    top_n: int = 10,
) -> list:
    """
    Generate content-based recommendations for a customer.

    For each product the customer purchased, find similar products
    and aggregate similarity scores.
    """
    if purchased_products is None:
        if engine is None:
            engine = get_engine()
        purchased_products = get_customer_products(engine, customer_unique_id)

    if not purchased_products:
        logger.warning("Customer '%s' has no purchase history", customer_unique_id)
        return []

    reverse_index = {v: k for k, v in product_index.items()}
    purchased_set = set(purchased_products)

    # Aggregate scores from all purchased products
    product_scores = {}

    for pid in purchased_products:
        if pid not in product_index:
            continue

        idx = product_index[pid]
        similarities = similarity_matrix[idx]

        for other_idx, score in enumerate(similarities):
            other_pid = reverse_index.get(other_idx)
            if other_pid and other_pid not in purchased_set and score > 0.1:
                product_scores[other_pid] = max(
                    product_scores.get(other_pid, 0), float(score)
                )

    # Rank by score
    ranked = sorted(product_scores.items(), key=lambda x: -x[1])[:top_n]

    recommendations = []
    for rank, (pid, score) in enumerate(ranked, start=1):
        recommendations.append({
            "product_id": pid,
            "score": round(score, 4),
            "strategy": "content_based",
            "rank": rank,
        })

    return recommendations


def build_content_model() -> dict:
    """
    Build and save the content-based filtering model.
    """
    logger.info("=" * 60)
    logger.info("Building Content-Based Filtering Model")
    logger.info("=" * 60)

    product_df = load_product_features()
    similarity_matrix, product_index, le, scaler = build_content_similarity_matrix(product_df)

    artifacts = {
        "similarity_matrix": similarity_matrix,
        "product_index": product_index,
        "label_encoder": le,
        "scaler": scaler,
    }

    MODEL_ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifacts, MODEL_ARTIFACTS_DIR / "content_model.joblib")

    logger.info("Content model saved")
    return artifacts


if __name__ == "__main__":
    build_content_model()
