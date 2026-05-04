"""
PostgreSQL connection management using SQLAlchemy.

Provides a connection pool and session factory for all database
operations throughout the project.
"""

from sqlalchemy import create_engine, text
from sqlalchemy.orm import sessionmaker, Session

from src.config import get_settings
from src.utils.logger import get_logger

logger = get_logger(__name__)

_engine = None
_SessionFactory = None


def get_engine():
    """
    Return a SQLAlchemy engine (created once, reused on every call).

    The engine manages a connection pool automatically.
    """
    global _engine

    if _engine is None:
        settings = get_settings()
        _engine = create_engine(
            settings.postgres_url,
            pool_size=5,
            max_overflow=10,
            pool_pre_ping=True,
            echo=False,
        )
        logger.info("PostgreSQL engine created: %s", settings.postgres_host)

    return _engine


def get_session_factory():
    """Return a SQLAlchemy session factory."""
    global _SessionFactory

    if _SessionFactory is None:
        _SessionFactory = sessionmaker(bind=get_engine())

    return _SessionFactory


def get_session() -> Session:
    """Create and return a new database session."""
    factory = get_session_factory()
    return factory()


def test_connection() -> bool:
    """
    Test the database connection.

    Returns True if the connection is successful, False otherwise.
    """
    try:
        engine = get_engine()
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
        logger.info("PostgreSQL connection test: OK")
        return True
    except Exception as error:
        logger.error("PostgreSQL connection test FAILED: %s", error)
        return False
