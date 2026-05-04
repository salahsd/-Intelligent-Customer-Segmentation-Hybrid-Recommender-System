"""
Collaborative Filtering Recommender.

User-based collaborative filtering using cosine similarity on
the customer-product interaction matrix.

"Customers who bought similar products to you also bought..."
"""

import pandas as pd
import numpy as np
import joblib
from scipy.sparse import csr_matrix
from sklearn.metrics.pairwise import cosine_similarity
from sqlalchemy import text

from src.config import MODEL_ARTIFACTS_DIR, get_settings
from src.utils.db_connection import get_engine
from src.utils.logger import get_logger

logger = get_logger(__name__)


def build_interaction_matrix(engine) -> tuple:
    """
    Build a customer-product interaction matrix from order data.

    Returns:
        - interaction_matrix: sparse matrix (customers × products)
        - customer_index: mapping customer_unique_id → row index
        - product_index: mapping product_id → column index
    """
    query = text("""
        SELECT
            c.customer_unique_id,
            oi.product_id,
            COUNT(*) AS purchase_count
        FROM order_items AS oi
        INNER JOIN orders AS o ON oi.order_id = o.order_id
        INNER JOIN customers AS c ON o.customer_id = c.customer_id
        WHERE o.order_status = 'delivered'
        GROUP BY c.customer_unique_id, oi.product_id;
    """)

    with engine.connect() as conn:
        interactions = pd.read_sql(query, conn)

    logger.info("Interactions: %s rows", f"{len(interactions):,}")

    # Create index mappings
    customers = interactions["customer_unique_id"].unique()
    products = interactions["product_id"].unique()

    customer_index = {cid: idx for idx, cid in enumerate(customers)}
    product_index = {pid: idx for idx, pid in enumerate(products)}

    # Build sparse matrix
    row_indices = interactions["customer_unique_id"].map(customer_index).values
    col_indices = interactions["product_id"].map(product_index).values
    values = interactions["purchase_count"].values

    matrix = csr_matrix(
        (values, (row_indices, col_indices)),
        shape=(len(customers), len(products)),
    )

    logger.info("Matrix shape: %s × %s", f"{matrix.shape[0]:,}", f"{matrix.shape[1]:,}")
    logger.info("Sparsity: %.4f%%", (1 - matrix.nnz / (matrix.shape[0] * matrix.shape[1])) * 100)

    return matrix, customer_index, product_index


def find_similar_customers(
    matrix: csr_matrix,
    customer_idx: int,
    top_n: int = 20,
) -> list:
    """
    Find the most similar customers using cosine similarity.

    Returns a list of (customer_index, similarity_score) tuples.
    """
    customer_vector = matrix[customer_idx]
    similarities = cosine_similarity(customer_vector, matrix).flatten()

    # Exclude self
    similarities[customer_idx] = 0

    # Top N similar customers
    top_indices = np.argsort(similarities)[::-1][:top_n]
    results = [(idx, similarities[idx]) for idx in top_indices if similarities[idx] > 0]

    return results


def recommend_collaborative(
    customer_unique_id: str,
    matrix: csr_matrix,
    customer_index: dict,
    product_index: dict,
    top_n: int = 10,
) -> list:
    """
    Generate collaborative filtering recommendations for a customer.

    Returns a list of dicts: [{product_id, score, rank}, ...]
    """
    if customer_unique_id not in customer_index:
        logger.warning("Customer '%s' not in interaction matrix (cold start)", customer_unique_id)
        return []

    customer_idx = customer_index[customer_unique_id]
    reverse_product_index = {v: k for k, v in product_index.items()}

    # Already purchased products (to exclude from recommendations)
    purchased = set(matrix[customer_idx].nonzero()[1])

    # Find similar customers
    similar_customers = find_similar_customers(matrix, customer_idx, top_n=30)

    if not similar_customers:
        return []

    # Aggregate product scores from similar customers
    product_scores = {}
    for sim_idx, sim_score in similar_customers:
        sim_products = matrix[sim_idx].nonzero()[1]
        for prod_idx in sim_products:
            if prod_idx not in purchased:
                score = sim_score * matrix[sim_idx, prod_idx]
                product_scores[prod_idx] = product_scores.get(prod_idx, 0) + score

    # Rank by score
    ranked = sorted(product_scores.items(), key=lambda x: -x[1])[:top_n]

    recommendations = []
    for rank, (prod_idx, score) in enumerate(ranked, start=1):
        recommendations.append({
            "product_id": reverse_product_index[prod_idx],
            "score": round(float(score), 4),
            "strategy": "collaborative",
            "rank": rank,
        })

    return recommendations


def build_collaborative_model() -> dict:
    """
    Build and save the collaborative filtering model.

    Returns the model artifacts as a dict.
    """
    logger.info("=" * 60)
    logger.info("Building Collaborative Filtering Model")
    logger.info("=" * 60)

    engine = get_engine()
    matrix, customer_index, product_index = build_interaction_matrix(engine)

    artifacts = {
        "matrix": matrix,
        "customer_index": customer_index,
        "product_index": product_index,
    }

    MODEL_ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifacts, MODEL_ARTIFACTS_DIR / "collaborative_model.joblib")

    logger.info("Collaborative model saved")
    return artifacts


if __name__ == "__main__":
    build_collaborative_model()
