"""Customer segment API endpoints."""

import pandas as pd
from fastapi import APIRouter, HTTPException

from src.api.schemas import (
    CustomerSegmentResponse,
    SegmentInfo,
    SegmentListResponse,
)
from src.config import PROCESSED_DATA_DIR
from src.utils.logger import get_logger

logger = get_logger(__name__)

router = APIRouter()


def _load_rfm() -> pd.DataFrame:
    """Load RFM data with error handling."""
    path = PROCESSED_DATA_DIR / "customer_rfm_features.csv"
    if not path.exists():
        raise HTTPException(
            status_code=503,
            detail="RFM data not available. Run the ML pipeline first.",
        )
    return pd.read_csv(path)


@router.get("/customers/{customer_id}/segment", response_model=CustomerSegmentResponse)
async def get_customer_segment(customer_id: str):
    """Get segment information for a specific customer."""
    rfm_df = _load_rfm()

    match = rfm_df[rfm_df["customer_unique_id"] == customer_id]
    if match.empty:
        raise HTTPException(
            status_code=404,
            detail=f"Customer '{customer_id}' not found",
        )

    row = match.iloc[0]

    return CustomerSegmentResponse(
        customer_id=customer_id,
        segment_label=row.get("segment_label", "Unknown"),
        recency=row["recency"],
        frequency=int(row["frequency"]),
        monetary=row["monetary"],
        avg_order_value=row["avg_order_value"],
        rfm_r_score=int(row["rfm_r_score"]),
        rfm_f_score=int(row["rfm_f_score"]),
        rfm_m_score=int(row["rfm_m_score"]),
    )


@router.get("/segments", response_model=SegmentListResponse)
async def get_all_segments():
    """Get all customer segments with summary statistics."""
    rfm_df = _load_rfm()

    if "segment_label" not in rfm_df.columns:
        raise HTTPException(
            status_code=503,
            detail="Segmentation has not been run yet.",
        )

    summary = (
        rfm_df.groupby("segment_id")
        .agg(
            segment_label=("segment_label", "first"),
            customer_count=("customer_unique_id", "count"),
            avg_recency=("recency", "mean"),
            avg_frequency=("frequency", "mean"),
            avg_monetary=("monetary", "mean"),
        )
        .round(2)
        .reset_index()
    )

    segments = [
        SegmentInfo(**row.to_dict())
        for _, row in summary.iterrows()
    ]

    return SegmentListResponse(
        segments=segments,
        total_customers=int(rfm_df["customer_unique_id"].nunique()),
    )
