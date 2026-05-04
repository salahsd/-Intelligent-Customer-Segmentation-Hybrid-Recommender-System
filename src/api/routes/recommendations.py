"""Recommendation API endpoints."""

from fastapi import APIRouter, HTTPException

from src.api.schemas import RecommendationResponse, RecommendationItem
from src.models.hybrid_recommender import recommend
from src.utils.redis_client import cache_get, cache_set
from src.utils.logger import get_logger

logger = get_logger(__name__)

router = APIRouter()


@router.get(
    "/customers/{customer_id}/recommendations",
    response_model=RecommendationResponse,
)
async def get_recommendations(customer_id: str, top_n: int = 10):
    """
    Get top-N product recommendations for a customer.

    Uses Redis cache when available. Falls back to real-time
    inference if cache is empty.
    """
    cache_key = f"recs:{customer_id}:{top_n}"

    # Try cache first
    try:
        cached = cache_get(cache_key)
        if cached:
            logger.info("Cache HIT for %s", customer_id)
            cached["cached"] = True
            return RecommendationResponse(**cached)
    except Exception:
        pass  # Redis down — continue without cache

    # Generate recommendations
    try:
        result = recommend(customer_id, top_n=top_n)
    except FileNotFoundError as error:
        raise HTTPException(status_code=503, detail=str(error))
    except Exception as error:
        logger.error("Recommendation failed for %s: %s", customer_id, error)
        raise HTTPException(status_code=500, detail="Recommendation engine error")

    if not result["recommendations"]:
        raise HTTPException(
            status_code=404,
            detail=f"No recommendations available for customer '{customer_id}'",
        )

    response_data = {
        "customer_id": result["customer_id"],
        "segment": result["segment"],
        "recommendations": result["recommendations"],
        "cached": False,
    }

    # Cache the result
    try:
        cache_set(cache_key, response_data, ttl=3600)
    except Exception:
        pass  # Redis down — continue without caching

    return RecommendationResponse(**response_data)
