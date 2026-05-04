"""
Run the full ML pipeline end-to-end.

Steps:
    1. Validate raw data
    2. Load data into PostgreSQL (ETL)
    3. Build RFM features
    4. Build product features
    5. Run K-Means segmentation
    6. Build collaborative filtering model
    7. Build content-based model
    8. Export final results

Usage:
    python -m scripts.run_full_pipeline
"""

import time
import sys
from pathlib import Path

# Ensure project root is on the path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.utils.logger import get_logger

logger = get_logger("pipeline")


def main():
    """Execute the complete pipeline."""
    logger.info("=" * 70)
    logger.info("  INTELLIGENT CUSTOMER SEGMENTATION & RECOMMENDER PIPELINE")
    logger.info("=" * 70)

    total_start = time.time()
    steps = []

    # ── Step 1: ETL ────────────────────────────────────────────────────
    try:
        logger.info("\n[1/6] ETL: Loading data into PostgreSQL...")
        step_start = time.time()

        from src.etl.load_to_postgres import run_etl_pipeline
        etl_results = run_etl_pipeline()

        steps.append(("ETL Pipeline", time.time() - step_start, "OK"))
    except Exception as error:
        logger.error("ETL FAILED: %s", error)
        steps.append(("ETL Pipeline", 0, f"FAILED: {error}"))
        raise

    # ── Step 2: RFM Features ──────────────────────────────────────────
    try:
        logger.info("\n[2/6] Building RFM features...")
        step_start = time.time()

        from src.features.rfm_features import build_rfm_features
        rfm_df = build_rfm_features()

        steps.append(("RFM Features", time.time() - step_start, "OK"))
    except Exception as error:
        logger.error("RFM Features FAILED: %s", error)
        steps.append(("RFM Features", 0, f"FAILED: {error}"))
        raise

    # ── Step 3: Product Features ──────────────────────────────────────
    try:
        logger.info("\n[3/6] Building product features...")
        step_start = time.time()

        from src.features.product_features import build_product_features
        product_df = build_product_features()

        steps.append(("Product Features", time.time() - step_start, "OK"))
    except Exception as error:
        logger.error("Product Features FAILED: %s", error)
        steps.append(("Product Features", 0, f"FAILED: {error}"))
        raise

    # ── Step 4: Segmentation ──────────────────────────────────────────
    try:
        logger.info("\n[4/6] Running customer segmentation...")
        step_start = time.time()

        from src.models.segmentation import run_segmentation
        segmented_df = run_segmentation(rfm_df)

        # Save segmented data
        from src.utils.export_results import export_dataframe
        export_dataframe(segmented_df, "customer_rfm_features.csv")

        steps.append(("Segmentation", time.time() - step_start, "OK"))
    except Exception as error:
        logger.error("Segmentation FAILED: %s", error)
        steps.append(("Segmentation", 0, f"FAILED: {error}"))
        raise

    # ── Step 5: Collaborative Model ───────────────────────────────────
    try:
        logger.info("\n[5/6] Building collaborative filtering model...")
        step_start = time.time()

        from src.models.collaborative_filter import build_collaborative_model
        build_collaborative_model()

        steps.append(("Collaborative Model", time.time() - step_start, "OK"))
    except Exception as error:
        logger.error("Collaborative Model FAILED: %s", error)
        steps.append(("Collaborative Model", 0, f"FAILED: {error}"))
        raise

    # ── Step 6: Content Model ─────────────────────────────────────────
    try:
        logger.info("\n[6/6] Building content-based model...")
        step_start = time.time()

        from src.models.content_filter import build_content_model
        build_content_model()

        steps.append(("Content Model", time.time() - step_start, "OK"))
    except Exception as error:
        logger.error("Content Model FAILED: %s", error)
        steps.append(("Content Model", 0, f"FAILED: {error}"))
        raise

    # ── Summary ───────────────────────────────────────────────────────
    total_time = round(time.time() - total_start, 2)

    logger.info("\n" + "=" * 70)
    logger.info("  PIPELINE SUMMARY")
    logger.info("=" * 70)

    for step_name, duration, status in steps:
        logger.info("  %-25s %8.2fs  %s", step_name, duration, status)

    logger.info("-" * 70)
    logger.info("  %-25s %8.2fs", "TOTAL", total_time)
    logger.info("=" * 70)
    logger.info("Pipeline completed successfully!")


if __name__ == "__main__":
    main()
