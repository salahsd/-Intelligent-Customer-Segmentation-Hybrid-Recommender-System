"""
K-Means Customer Segmentation.

Uses RFM features to cluster customers into distinct behavioral
segments. Includes Elbow Method and Silhouette Score for optimal K,
plus automatic segment labeling.
"""

import pandas as pd
import numpy as np
import joblib
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score

from src.config import MODEL_ARTIFACTS_DIR, PROCESSED_DATA_DIR, get_settings
from src.utils.logger import get_logger

logger = get_logger(__name__)

# Features used for clustering
CLUSTERING_FEATURES = [
    "recency",
    "frequency",
    "monetary",
    "avg_order_value",
    "avg_review_score",
    "category_diversity",
]

# Segment labels based on centroid characteristics
SEGMENT_LABELS = {
    "high_rfm": "Champions",
    "high_f_med_m": "Loyal Customers",
    "med_rfm": "Potential Loyalists",
    "low_r_med_f": "At Risk",
    "low_rfm": "Lost / Hibernating",
}


def find_optimal_k(
    scaled_data: np.ndarray,
    k_range: range = range(2, 11),
) -> dict:
    """
    Evaluate K-Means for multiple K values using inertia and silhouette.

    Returns a dict with:
        - 'k_values': list of K values tested
        - 'inertias': inertia for each K
        - 'silhouette_scores': silhouette score for each K
        - 'best_k': K with the highest silhouette score
    """
    results = {"k_values": [], "inertias": [], "silhouette_scores": []}

    for k in k_range:
        kmeans = KMeans(n_clusters=k, random_state=42, n_init=10, max_iter=300)
        labels = kmeans.fit_predict(scaled_data)

        inertia = kmeans.inertia_
        sil_score = silhouette_score(scaled_data, labels)

        results["k_values"].append(k)
        results["inertias"].append(round(inertia, 2))
        results["silhouette_scores"].append(round(sil_score, 4))

        logger.info("  K=%d → Inertia=%.2f, Silhouette=%.4f", k, inertia, sil_score)

    best_idx = np.argmax(results["silhouette_scores"])
    results["best_k"] = results["k_values"][best_idx]

    logger.info("Optimal K = %d (Silhouette = %.4f)",
                results["best_k"],
                results["silhouette_scores"][best_idx])

    return results


def assign_segment_labels(
    rfm_df: pd.DataFrame,
    centroids: np.ndarray,
    feature_names: list,
) -> dict:
    """
    Assign human-readable labels to clusters based on centroid values.

    Sorts centroids by monetary value and assigns labels from
    highest to lowest value segments.
    """
    centroid_df = pd.DataFrame(centroids, columns=feature_names)

    # Rank clusters by a composite score: high monetary + high frequency + low recency
    centroid_df["composite"] = (
        centroid_df["monetary"] * 0.4
        + centroid_df["frequency"] * 0.4
        - centroid_df["recency"] * 0.2
    )

    ranked = centroid_df["composite"].sort_values(ascending=False).index.tolist()

    label_names = [
        "Champions",
        "Loyal Customers",
        "Potential Loyalists",
        "At Risk",
        "Lost / Hibernating",
    ]

    # If fewer clusters than labels, truncate
    label_map = {}
    for i, cluster_idx in enumerate(ranked):
        if i < len(label_names):
            label_map[cluster_idx] = label_names[i]
        else:
            label_map[cluster_idx] = f"Segment {cluster_idx}"

    logger.info("Segment labels assigned:")
    for cluster_id, label in sorted(label_map.items()):
        count = (rfm_df["cluster"] == cluster_id).sum()
        logger.info("  Cluster %d → %s (%s customers)", cluster_id, label, f"{count:,}")

    return label_map


def run_segmentation(rfm_df: pd.DataFrame = None) -> pd.DataFrame:
    """
    Full segmentation pipeline.

    Steps:
        1. Load RFM features (if not provided).
        2. Scale features.
        3. Find optimal K (or use configured value).
        4. Fit K-Means.
        5. Assign segment labels.
        6. Save model artifacts.
        7. Return enriched DataFrame.
    """
    logger.info("=" * 60)
    logger.info("Running Customer Segmentation")
    logger.info("=" * 60)

    settings = get_settings()

    # Step 1: Load features
    if rfm_df is None:
        rfm_path = PROCESSED_DATA_DIR / "customer_rfm_features.csv"
        if not rfm_path.exists():
            raise FileNotFoundError(
                f"RFM features not found: {rfm_path}\n"
                "Run: python -m src.features.rfm_features"
            )
        rfm_df = pd.read_csv(rfm_path)

    logger.info("Input: %s customers, %d features",
                f"{len(rfm_df):,}", len(CLUSTERING_FEATURES))

    # Step 2: Scale
    feature_data = rfm_df[CLUSTERING_FEATURES].fillna(0)

    scaler = StandardScaler()
    scaled_data = scaler.fit_transform(feature_data)

    # Step 3: Find optimal K
    logger.info("Evaluating K range [2, 10]...")
    eval_results = find_optimal_k(scaled_data, k_range=range(2, 11))

    n_clusters = settings.kmeans_n_clusters
    logger.info("Using K = %d (configured value)", n_clusters)

    # Step 4: Fit final model
    kmeans = KMeans(
        n_clusters=n_clusters,
        random_state=42,
        n_init=10,
        max_iter=300,
    )
    rfm_df["cluster"] = kmeans.fit_predict(scaled_data)

    final_silhouette = silhouette_score(scaled_data, rfm_df["cluster"])
    logger.info("Final Silhouette Score: %.4f", final_silhouette)

    # Step 5: Assign labels
    label_map = assign_segment_labels(
        rfm_df, kmeans.cluster_centers_, CLUSTERING_FEATURES
    )
    rfm_df["segment_label"] = rfm_df["cluster"].map(label_map)
    rfm_df["segment_id"] = rfm_df["cluster"]

    # Step 6: Save artifacts
    MODEL_ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    joblib.dump(kmeans, MODEL_ARTIFACTS_DIR / "kmeans_segmentation.joblib")
    joblib.dump(scaler, MODEL_ARTIFACTS_DIR / "scaler.joblib")

    logger.info("Models saved to %s", MODEL_ARTIFACTS_DIR)

    # Save evaluation results
    eval_df = pd.DataFrame(eval_results)
    eval_df.to_csv(PROCESSED_DATA_DIR / "segmentation_evaluation.csv", index=False)

    # Step 7: Summary
    segment_summary = (
        rfm_df.groupby("segment_label")
        .agg(
            customers=("customer_unique_id", "count"),
            avg_recency=("recency", "mean"),
            avg_frequency=("frequency", "mean"),
            avg_monetary=("monetary", "mean"),
            avg_review=("avg_review_score", "mean"),
        )
        .round(2)
        .sort_values("avg_monetary", ascending=False)
    )

    logger.info("\nSegment Summary:\n%s", segment_summary.to_string())

    return rfm_df


if __name__ == "__main__":
    run_segmentation()
