"""
Export utilities for saving analysis results and data artifacts.
"""

from pathlib import Path

import pandas as pd

from src.config import PROCESSED_DATA_DIR, ensure_dirs
from src.utils.logger import get_logger

logger = get_logger(__name__)


def export_dataframe(
    dataframe: pd.DataFrame,
    filename: str,
    output_dir: Path = PROCESSED_DATA_DIR,
) -> Path:
    """
    Export a DataFrame to CSV in the specified directory.

    Parameters
    ----------
    dataframe : pd.DataFrame
        The data to export.
    filename : str
        Output file name (e.g. ``"customer_rfm_features.csv"``).
    output_dir : Path
        Target directory (defaults to ``data/processed/``).

    Returns
    -------
    Path
        Full path of the exported file.
    """
    ensure_dirs()

    output_path = output_dir / filename

    dataframe.to_csv(output_path, index=False, encoding="utf-8-sig")

    logger.info("Exported %s rows → %s", f"{len(dataframe):,}", output_path.name)

    return output_path
