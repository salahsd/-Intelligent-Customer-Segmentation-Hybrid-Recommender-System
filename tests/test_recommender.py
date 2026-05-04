"""
Tests for the hybrid recommender engine.
"""

import pytest

from src.models.hybrid_recommender import merge_recommendations, SEGMENT_WEIGHTS


class TestMergeRecommendations:
    """Tests for recommendation merging logic."""

    def test_basic_merge(self):
        collab = [{"product_id": "A", "score": 0.9, "strategy": "collaborative", "rank": 1}]
        content = [{"product_id": "B", "score": 0.8, "strategy": "content_based", "rank": 1}]
        popular = [{"product_id": "C", "score": 0.7, "strategy": "popularity", "rank": 1}]

        result = merge_recommendations(collab, content, popular, (0.4, 0.3, 0.3), top_n=5)

        assert len(result) == 3
        assert result[0]["rank"] == 1

    def test_duplicate_products_merged(self):
        """Products appearing in multiple strategies should be merged."""
        collab = [{"product_id": "A", "score": 0.8, "strategy": "collaborative", "rank": 1}]
        content = [{"product_id": "A", "score": 0.6, "strategy": "content_based", "rank": 1}]
        popular = []

        result = merge_recommendations(collab, content, popular, (0.5, 0.5, 0.0), top_n=5)

        assert len(result) == 1
        assert result[0]["product_id"] == "A"
        # Score should combine both strategies
        assert result[0]["score"] > 0

    def test_top_n_limit(self):
        collab = [
            {"product_id": f"P{i}", "score": 0.5, "strategy": "collaborative", "rank": i}
            for i in range(20)
        ]
        result = merge_recommendations(collab, [], [], (1.0, 0, 0), top_n=5)
        assert len(result) == 5

    def test_empty_strategies(self):
        result = merge_recommendations([], [], [], (0.4, 0.3, 0.3), top_n=5)
        assert result == []


class TestSegmentWeights:
    """Tests for segment weight configuration."""

    def test_all_weights_sum_to_one(self):
        for segment, weights in SEGMENT_WEIGHTS.items():
            total = sum(weights)
            assert abs(total - 1.0) < 0.01, f"{segment} weights sum to {total}"

    def test_champions_favor_collaborative(self):
        w = SEGMENT_WEIGHTS["Champions"]
        assert w[0] > w[1]  # collaborative > content
        assert w[0] > w[2]  # collaborative > popularity

    def test_at_risk_favor_popularity(self):
        w = SEGMENT_WEIGHTS["At Risk"]
        assert w[2] > w[0]  # popularity > collaborative
