"""
Tests for ETL validation and data cleaning modules.
"""

import pandas as pd
import pytest

from src.etl.clean_data import (
    clean_column_names,
    deduplicate,
    handle_nulls,
)
from src.etl.validate_data import validate_columns


class TestCleanColumnNames:
    """Tests for column name cleaning."""

    def test_removes_bom(self):
        df = pd.DataFrame({"\ufeffname": [1], "value": [2]})
        cleaned = clean_column_names(df)
        assert "name" in cleaned.columns

    def test_strips_whitespace(self):
        df = pd.DataFrame({"  name  ": [1], "value ": [2]})
        cleaned = clean_column_names(df)
        assert "name" in cleaned.columns
        assert "value" in cleaned.columns


class TestDeduplicate:
    """Tests for deduplication."""

    def test_removes_duplicates(self):
        df = pd.DataFrame({"id": [1, 1, 2, 3], "val": ["a", "b", "c", "d"]})
        result = deduplicate(df, "test", ["id"])
        assert len(result) == 3

    def test_no_duplicates_unchanged(self):
        df = pd.DataFrame({"id": [1, 2, 3], "val": ["a", "b", "c"]})
        result = deduplicate(df, "test", ["id"])
        assert len(result) == 3


class TestValidateColumns:
    """Tests for column validation."""

    def test_all_columns_present(self):
        df = pd.DataFrame({
            "customer_id": [1],
            "customer_unique_id": ["x"],
            "customer_zip_code_prefix": [123],
            "customer_city": ["city"],
            "customer_state": ["SP"],
        })
        missing = validate_columns("customers", df)
        assert missing == []

    def test_missing_columns_detected(self):
        df = pd.DataFrame({"customer_id": [1], "customer_city": ["city"]})
        missing = validate_columns("customers", df)
        assert len(missing) > 0
        assert "customer_unique_id" in missing


class TestHandleNulls:
    """Tests for null handling."""

    def test_text_nulls_become_none(self):
        df = pd.DataFrame({"name": ["Alice", None, "Bob"], "age": [25, 30, None]})
        result = handle_nulls(df, "test")
        assert result["name"].iloc[1] is None
