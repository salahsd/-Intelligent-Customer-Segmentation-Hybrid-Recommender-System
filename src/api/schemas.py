"""
Pydantic schemas for API request/response validation.
"""

from datetime import datetime
from typing import List, Optional

from pydantic import BaseModel, Field


# ── Recommendation Schemas ─────────────────────────────────────────────

class RecommendationItem(BaseModel):
    """A single product recommendation."""
    product_id: str
    score: float = Field(ge=0, le=1)
    strategy: str
    rank: int = Field(ge=1)


class RecommendationResponse(BaseModel):
    """Full recommendation response for a customer."""
    customer_id: str
    segment: str
    recommendations: List[RecommendationItem]
    generated_at: datetime = Field(default_factory=datetime.utcnow)
    cached: bool = False


# ── Segment Schemas ────────────────────────────────────────────────────

class SegmentInfo(BaseModel):
    """Customer segment details."""
    segment_id: int
    segment_label: str
    customer_count: int
    avg_recency: float
    avg_frequency: float
    avg_monetary: float


class CustomerSegmentResponse(BaseModel):
    """Segment info for a specific customer."""
    customer_id: str
    segment_label: str
    recency: float
    frequency: int
    monetary: float
    avg_order_value: float
    rfm_r_score: int
    rfm_f_score: int
    rfm_m_score: int


class SegmentListResponse(BaseModel):
    """List of all segments with statistics."""
    segments: List[SegmentInfo]
    total_customers: int


# ── Health Check ───────────────────────────────────────────────────────

class HealthResponse(BaseModel):
    """API health check response."""
    status: str
    postgres: bool
    redis: bool
    models_loaded: bool
    timestamp: datetime = Field(default_factory=datetime.utcnow)
