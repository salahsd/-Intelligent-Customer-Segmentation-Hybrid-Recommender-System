"""Health check endpoint."""

from fastapi import APIRouter

from src.api.schemas import HealthResponse
from src.config import MODEL_ARTIFACTS_DIR

router = APIRouter()


@router.get("/health", response_model=HealthResponse)
async def health_check():
    """Check the health of all services."""
    from src.utils.db_connection import test_connection as test_pg
    from src.utils.redis_client import test_connection as test_redis

    pg_ok = test_pg()
    redis_ok = test_redis()

    models_ok = (
        (MODEL_ARTIFACTS_DIR / "kmeans_segmentation.joblib").exists()
        and (MODEL_ARTIFACTS_DIR / "collaborative_model.joblib").exists()
    )

    all_ok = pg_ok and redis_ok and models_ok

    return HealthResponse(
        status="healthy" if all_ok else "degraded",
        postgres=pg_ok,
        redis=redis_ok,
        models_loaded=models_ok,
    )
