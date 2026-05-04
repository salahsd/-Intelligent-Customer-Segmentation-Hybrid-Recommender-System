"""
FastAPI application entry point.

Mounts all route handlers and configures CORS, docs, and lifespan.
"""

from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from src.api.routes import health, recommendations, segments
from src.utils.logger import get_logger

logger = get_logger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application startup and shutdown logic."""
    logger.info("Starting API server...")
    yield
    logger.info("Shutting down API server...")


app = FastAPI(
    title="Intelligent Customer Segmentation & Recommender API",
    description=(
        "REST API for customer segmentation and hybrid product "
        "recommendations built on Olist e-commerce data."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Routes
app.include_router(health.router, tags=["Health"])
app.include_router(recommendations.router, prefix="/api/v1", tags=["Recommendations"])
app.include_router(segments.router, prefix="/api/v1", tags=["Segments"])
