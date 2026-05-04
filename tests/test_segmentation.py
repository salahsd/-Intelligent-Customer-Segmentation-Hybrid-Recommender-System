"""
Tests for the segmentation model.
"""

import pandas as pd
import numpy as np
import pytest
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans

from src.models.segmentation import (
    find_optimal_k,
    assign_segment_labels,
    CLUSTERING_FEATURES,
)


@pytest.fixture
def sample_rfm_data():
    """Create sample RFM data for testing."""
    np.random.seed(42)
    n = 200

    return pd.DataFrame({
        "customer_unique_id": [f"cust_{i}" for i in range(n)],
        "recency": np.random.randint(1, 365, n),
        "frequency": np.random.randint(1, 20, n),
        "monetary": np.random.uniform(50, 5000, n).round(2),
        "avg_order_value": np.random.uniform(30, 500, n).round(2),
        "avg_review_score": np.random.uniform(1, 5, n).round(2),
        "category_diversity": np.random.randint(1, 15, n),
    })


class TestFindOptimalK:
    """Tests for optimal K selection."""

    def test_returns_valid_results(self, sample_rfm_data):
        scaler = StandardScaler()
        scaled = scaler.fit_transform(sample_rfm_data[CLUSTERING_FEATURES])

        results = find_optimal_k(scaled, k_range=range(2, 6))

        assert "best_k" in results
        assert results["best_k"] >= 2
        assert len(results["k_values"]) == 4

    def test_silhouette_scores_valid(self, sample_rfm_data):
        scaler = StandardScaler()
        scaled = scaler.fit_transform(sample_rfm_data[CLUSTERING_FEATURES])

        results = find_optimal_k(scaled, k_range=range(2, 5))

        for score in results["silhouette_scores"]:
            assert -1 <= score <= 1


class TestAssignSegmentLabels:
    """Tests for segment labeling."""

    def test_all_clusters_labeled(self, sample_rfm_data):
        scaler = StandardScaler()
        scaled = scaler.fit_transform(sample_rfm_data[CLUSTERING_FEATURES])

        kmeans = KMeans(n_clusters=4, random_state=42, n_init=10)
        sample_rfm_data["cluster"] = kmeans.fit_predict(scaled)

        labels = assign_segment_labels(
            sample_rfm_data, kmeans.cluster_centers_, CLUSTERING_FEATURES
        )

        assert len(labels) == 4
        for cluster_id in range(4):
            assert cluster_id in labels
