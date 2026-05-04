"""
Central configuration for the entire project.

All paths, database settings, Redis settings, and ML hyper-parameters
are defined here so every module imports from a single source of truth.
"""

from pathlib import Path
from functools import lru_cache

from pydantic_settings import BaseSettings


# ── Project Paths ──────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"

MODEL_ARTIFACTS_DIR = PROJECT_ROOT / "models"

LOGS_DIR = PROJECT_ROOT / "logs"

# ── CSV File Mapping ───────────────────────────────────────────────────
CSV_FILES = {
    "customers": RAW_DATA_DIR / "olist_customers_dataset.csv",
    "orders": RAW_DATA_DIR / "olist_orders_dataset.csv",
    "order_items": RAW_DATA_DIR / "olist_order_items_dataset.csv",
    "order_payments": RAW_DATA_DIR / "olist_order_payments_dataset.csv",
    "order_reviews": RAW_DATA_DIR / "olist_order_reviews_dataset.csv",
    "products": RAW_DATA_DIR / "olist_products_dataset.csv",
    "sellers": RAW_DATA_DIR / "olist_sellers_dataset.csv",
    "geolocation": RAW_DATA_DIR / "olist_geolocation_dataset.csv",
    "category_translation": RAW_DATA_DIR / "product_category_name_translation.csv",
}

# ── Table Definitions ──────────────────────────────────────────────────
TABLES = list(CSV_FILES.keys())

DATE_COLUMNS = {
    "orders": [
        "order_purchase_timestamp",
        "order_approved_at",
        "order_delivered_carrier_date",
        "order_delivered_customer_date",
        "order_estimated_delivery_date",
    ],
    "order_items": ["shipping_limit_date"],
    "order_reviews": ["review_creation_date", "review_answer_timestamp"],
}


class Settings(BaseSettings):
    """
    Application settings loaded from environment variables or .env file.

    Pydantic-settings automatically reads from .env if it exists.
    """

    # PostgreSQL
    postgres_host: str = "localhost"
    postgres_port: int = 5432
    postgres_db: str = "ecommerce"
    postgres_user: str = "ecommerce_user"
    postgres_password: str = "change_me_in_production"

    # Redis
    redis_host: str = "localhost"
    redis_port: int = 6379
    redis_db: int = 0

    # FastAPI
    api_host: str = "0.0.0.0"
    api_port: int = 8000
    api_reload: bool = True

    # Streamlit
    streamlit_port: int = 8501

    # ML Pipeline
    kmeans_n_clusters: int = 5
    recommender_top_n: int = 10

    @property
    def postgres_url(self) -> str:
        """Build the PostgreSQL connection URL."""
        return (
            f"postgresql://{self.postgres_user}:{self.postgres_password}"
            f"@{self.postgres_host}:{self.postgres_port}/{self.postgres_db}"
        )

    @property
    def redis_url(self) -> str:
        """Build the Redis connection URL."""
        return f"redis://{self.redis_host}:{self.redis_port}/{self.redis_db}"

    model_config = {"env_file": str(PROJECT_ROOT / ".env"), "extra": "ignore"}


@lru_cache()
def get_settings() -> Settings:
    """Return a cached Settings instance (loaded once)."""
    return Settings()


def ensure_dirs() -> None:
    """Create required project directories if they do not exist."""
    for path in [RAW_DATA_DIR, PROCESSED_DATA_DIR, MODEL_ARTIFACTS_DIR, LOGS_DIR]:
        path.mkdir(parents=True, exist_ok=True)
