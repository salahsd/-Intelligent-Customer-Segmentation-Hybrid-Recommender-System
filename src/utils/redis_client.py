"""
Redis client for caching recommendations and session data.

Recommendations are cached as JSON strings with a configurable TTL,
enabling sub-millisecond serving from the API layer.
"""

import json
from typing import Any, Optional

import redis

from src.config import get_settings
from src.utils.logger import get_logger

logger = get_logger(__name__)

_client = None

DEFAULT_TTL_SECONDS = 3600  # 1 hour


def get_redis_client() -> redis.Redis:
    """
    Return a Redis client (created once, reused on every call).
    """
    global _client

    if _client is None:
        settings = get_settings()
        _client = redis.Redis(
            host=settings.redis_host,
            port=settings.redis_port,
            db=settings.redis_db,
            decode_responses=True,
            socket_connect_timeout=5,
        )
        logger.info("Redis client created: %s:%s", settings.redis_host, settings.redis_port)

    return _client


def cache_set(key: str, value: Any, ttl: int = DEFAULT_TTL_SECONDS) -> None:
    """
    Store a value in Redis with a TTL.

    Parameters
    ----------
    key : str
        Cache key.
    value : Any
        Value to store (will be JSON-serialized).
    ttl : int
        Time-to-live in seconds.
    """
    client = get_redis_client()
    client.setex(key, ttl, json.dumps(value))


def cache_get(key: str) -> Optional[Any]:
    """
    Retrieve a value from Redis.

    Returns None if the key does not exist or has expired.
    """
    client = get_redis_client()
    raw = client.get(key)

    if raw is None:
        return None

    return json.loads(raw)


def cache_delete(key: str) -> None:
    """Delete a key from Redis."""
    client = get_redis_client()
    client.delete(key)


def test_connection() -> bool:
    """Test the Redis connection."""
    try:
        client = get_redis_client()
        client.ping()
        logger.info("Redis connection test: OK")
        return True
    except Exception as error:
        logger.error("Redis connection test FAILED: %s", error)
        return False
