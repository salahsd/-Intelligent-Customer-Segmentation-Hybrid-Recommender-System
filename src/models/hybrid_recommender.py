"""
Hybrid Recommender Engine.

Combines collaborative filtering, content-based filtering,
and segment-aware weighting to produce final ranked recommendations.

Strategy weights vary by customer segment:
    - Champions → more cross-category discovery (collaborative)
    - At Risk → safe bets, popular items (content-based + popularity)
    - New / Cold Start → popularity-based fallback
"""

import pandas as pd
import numpy as np
import joblib
from sqlalchemy import text

from src.config import MODEL_ARTIFACTS_DIR, PROCESSED_DATA_DIR, get_settings
from src.utils.db_connection import get_engine
from src.utils.logger import get_logger
from src.models.collaborative_filter import recommend_collaborative
from src.models.content_filter import recommend_content_based

logger = get_logger(__name__)

# Segment-specific strategy weights: (collaborative, content_based, popularity)
SEGMENT_WEIGHTS = {
    "Champions":           (0.5, 0.3, 0.2),
    "Loyal Customers":     (0.4, 0.4, 0.2),
    "Potential Loyalists": (0.3, 0.4, 0.3),
    "At Risk":             (0.2, 0.3, 0.5),
    "Lost / Hibernating":  (0.1, 0.2, 0.7),
}

DEFAULT_WEIGHTS = (0.3, 0.3, 0.4)


def get_popular_products(engine, top_n: int = 20) -> list:
    """
    Get the most popular products as a fallback for cold-start users.
    """
    query = text("""
        SELECT
            oi.product_id,
            COUNT(DISTINCT oi.order_id) AS order_count,
            ROUND(AVG(r.review_score)::numeric, 2) AS avg_score
        FROM order_items AS oi
        INNER JOIN orders AS o ON oi.order_id = o.order_id
        LEFT JOIN order_reviews AS r ON o.order_id = r.order_id
        WHERE o.order_status = 'delivered'
        GROUP BY oi.product_id
        HAVING COUNT(DISTINCT oi.order_id) >= 5
        ORDER BY avg_score DESC NULLS LAST, order_count DESC
        LIMIT :limit;
    """)

    with engine.connect() as conn:
        result = conn.execute(query, {"limit": top_n})
        products = [
            {
                "product_id": row[0],
                "score": round(float(row[2] or 3.0) / 5.0, 4),
                "strategy": "popularity",
                "rank": idx + 1,
            }
            for idx, row in enumerate(result)
        ]

    return products


def get_customer_segment(customer_unique_id: str) -> str:
    """
    Look up a customer's segment from the processed RFM file.
    """
    path = PROCESSED_DATA_DIR / "customer_rfm_features.csv"
    if not path.exists():
        return "unknown"

    rfm_df = pd.read_csv(path)

    match = rfm_df[rfm_df["customer_unique_id"] == customer_unique_id]
    if match.empty or "segment_label" not in match.columns:
        return "unknown"

    return match.iloc[0]["segment_label"]


def merge_recommendations(
    collaborative_recs: list,
    content_recs: list,
    popularity_recs: list,
    weights: tuple,
    top_n: int = 10,
) -> list:
    """
    Merge recommendations from all strategies with weighted scoring.

    Each product's final score = weighted sum of its strategy scores.
    """
    w_collab, w_content, w_popular = weights

    # Collect all product scores
    product_scores = {}

    for rec in collaborative_recs:
        pid = rec["product_id"]
        product_scores.setdefault(pid, {"collab": 0, "content": 0, "popular": 0, "strategies": set()})
        product_scores[pid]["collab"] = max(product_scores[pid]["collab"], rec["score"])
        product_scores[pid]["strategies"].add("collaborative")

    for rec in content_recs:
        pid = rec["product_id"]
        product_scores.setdefault(pid, {"collab": 0, "content": 0, "popular": 0, "strategies": set()})
        product_scores[pid]["content"] = max(product_scores[pid]["content"], rec["score"])
        product_scores[pid]["strategies"].add("content_based")

    for rec in popularity_recs:
        pid = rec["product_id"]
        product_scores.setdefault(pid, {"collab": 0, "content": 0, "popular": 0, "strategies": set()})
        product_scores[pid]["popular"] = max(product_scores[pid]["popular"], rec["score"])
        product_scores[pid]["strategies"].add("popularity")

    # Compute final weighted scores
    final_scores = []
    for pid, scores in product_scores.items():
        final = (
            scores["collab"] * w_collab
            + scores["content"] * w_content
            + scores["popular"] * w_popular
        )
        strategies = "+".join(sorted(scores["strategies"]))
        final_scores.append((pid, round(final, 4), strategies))

    # Sort and rank
    final_scores.sort(key=lambda x: -x[1])

    recommendations = []
    for rank, (pid, score, strategy) in enumerate(final_scores[:top_n], start=1):
        recommendations.append({
            "product_id": pid,
            "score": score,
            "strategy": strategy,
            "rank": rank,
        })

    return recommendations


def recommend(customer_unique_id: str, top_n: int = None) -> dict:
    """
    Generate hybrid recommendations for a customer.

    Returns a dict with:
        - customer_id
        - segment
        - recommendations (list of product dicts)
    """
    settings = get_settings()
    if top_n is None:
        top_n = settings.recommender_top_n

    engine = get_engine()

    # Load models
    collab_path = MODEL_ARTIFACTS_DIR / "collaborative_model.joblib"
    content_path = MODEL_ARTIFACTS_DIR / "content_model.joblib"

    # Get customer segment for weight adjustment
    segment = get_customer_segment(customer_unique_id)
    weights = SEGMENT_WEIGHTS.get(segment, DEFAULT_WEIGHTS)

    logger.info("Customer: %s | Segment: %s | Weights: %s",
                customer_unique_id, segment, weights)

    # Strategy 1: Collaborative
    collaborative_recs = []
    if collab_path.exists():
        collab_artifacts = joblib.load(collab_path)
        collaborative_recs = recommend_collaborative(
            customer_unique_id,
            collab_artifacts["matrix"],
            collab_artifacts["customer_index"],
            collab_artifacts["product_index"],
            top_n=top_n * 2,
        )

    # Strategy 2: Content-based
    content_recs = []
    if content_path.exists():
        content_artifacts = joblib.load(content_path)
        content_recs = recommend_content_based(
            customer_unique_id,
            content_artifacts["similarity_matrix"],
            content_artifacts["product_index"],
            engine=engine,
            top_n=top_n * 2,
        )

    # Strategy 3: Popularity fallback
    popularity_recs = get_popular_products(engine, top_n=top_n)

    # Merge with segment-aware weights
    final_recs = merge_recommendations(
        collaborative_recs,
        content_recs,
        popularity_recs,
        weights,
        top_n=top_n,
    )

    return {
        "customer_id": customer_unique_id,
        "segment": segment,
        "recommendations": final_recs,
    }


if __name__ == "__main__":
    # Quick test with a sample customer
    engine = get_engine()
    query = text("""
        SELECT customer_unique_id FROM customers LIMIT 1;
    """)
    with engine.connect() as conn:
        sample = conn.execute(query).fetchone()

    if sample:
        result = recommend(sample[0])
        logger.info("Sample recommendations: %s", result)
