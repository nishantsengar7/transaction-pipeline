"""
tests/test_cleaner.py
---------------------
Unit tests for app.utils.cleaner.clean_dataframe().

These tests exercise the pure cleaning function in complete isolation —
no database, no Celery, no network.

Run from the project root:
    pytest tests/test_cleaner.py -v
"""

import math
from datetime import date

import pandas as pd
import pytest

from app.utils.cleaner import clean_dataframe


# ── Helpers ───────────────────────────────────────────────────────────────────

def _base_row(**overrides) -> dict:
    """
    Return a dict representing a minimal valid transaction row.
    Override individual fields via keyword arguments.
    """
    row = {
        "txn_id":     "TXN-BASE",
        "date":       "2024-01-15",
        "merchant":   "Amazon",
        "amount":     "100.00",
        "currency":   "INR",
        "status":     "SUCCESS",
        "category":   "Shopping",
        "account_id": "ACC001",
    }
    row.update(overrides)
    return row


# ── Test 1: date normalisation ────────────────────────────────────────────────

class TestDateNormalisation:
    """Both DD-MM-YYYY and YYYY/MM/DD must parse to the same date object."""

    def test_dd_mm_yyyy(self):
        df = pd.DataFrame([_base_row(txn_id="T1", date="15-06-2024")])
        result = clean_dataframe(df)
        assert result.loc[0, "date"] == date(2024, 6, 15), (
            "DD-MM-YYYY format should parse to date(2024, 6, 15)"
        )

    def test_yyyy_slash_mm_slash_dd(self):
        df = pd.DataFrame([_base_row(txn_id="T2", date="2024/06/15")])
        result = clean_dataframe(df)
        assert result.loc[0, "date"] == date(2024, 6, 15), (
            "YYYY/MM/DD format should parse to date(2024, 6, 15)"
        )

    def test_both_formats_equal(self):
        """The two formats in the same DataFrame produce the same date value."""
        df = pd.DataFrame([
            _base_row(txn_id="T1", date="15-06-2024"),
            _base_row(txn_id="T2", date="2024/06/15"),
        ])
        result = clean_dataframe(df)
        assert result.loc[0, "date"] == result.loc[1, "date"]

    def test_unparseable_date_becomes_none(self):
        df = pd.DataFrame([_base_row(txn_id="T3", date="not-a-date")])
        result = clean_dataframe(df)
        assert result.loc[0, "date"] is None, (
            "An unparseable date string should become None"
        )


# ── Test 2: amount cleaning ───────────────────────────────────────────────────

class TestAmountCleaning:
    """Dollar sign prefix and plain float string must both coerce correctly."""

    def test_dollar_prefix_stripped(self):
        df = pd.DataFrame([_base_row(txn_id="T1", amount="$1500.00")])
        result = clean_dataframe(df)
        assert result.loc[0, "amount"] == 1500.0, (
            "'$1500.00' should become float 1500.0"
        )

    def test_plain_float_string(self):
        df = pd.DataFrame([_base_row(txn_id="T2", amount="750.50")])
        result = clean_dataframe(df)
        assert result.loc[0, "amount"] == 750.5, (
            "'750.50' should become float 750.5"
        )

    def test_invalid_amount_becomes_none(self):
        df = pd.DataFrame([_base_row(txn_id="T3", amount="N/A")])
        result = clean_dataframe(df)
        assert result.loc[0, "amount"] is None, (
            "An unparseable amount should become None"
        )

    def test_integer_string_amount(self):
        df = pd.DataFrame([_base_row(txn_id="T4", amount="500")])
        result = clean_dataframe(df)
        assert result.loc[0, "amount"] == 500.0


# ── Test 3: duplicate removal ─────────────────────────────────────────────────

class TestDuplicateRemoval:
    """
    Exact duplicates (on merchant, amount, currency, date, account_id) are
    collapsed to one row; distinct rows are preserved.
    """

    def test_duplicate_pair_reduced_to_one(self):
        duplicate = _base_row(
            txn_id="TXN001", merchant="Swiggy", amount="1500.00",
            currency="INR",  date="15-06-2024", account_id="ACC001",
        )
        unique = _base_row(
            txn_id="TXN002", merchant="Amazon", amount="250.00",
            currency="INR",  date="2024-07-01", account_id="ACC002",
        )
        df = pd.DataFrame([duplicate, unique, dict(duplicate)])  # 3 rows, 2 distinct
        result = clean_dataframe(df)
        assert len(result) == 2, (
            "Two rows with identical dedup-key fields should collapse to one"
        )

    def test_distinct_rows_all_kept(self):
        df = pd.DataFrame([
            _base_row(txn_id="T1", merchant="Swiggy",  amount="100"),
            _base_row(txn_id="T2", merchant="Amazon",  amount="200"),
            _base_row(txn_id="T3", merchant="Flipkart", amount="300"),
        ])
        result = clean_dataframe(df)
        assert len(result) == 3

    def test_first_occurrence_is_kept(self):
        """The *first* occurrence of a duplicate is preserved (not the second)."""
        row1 = _base_row(txn_id="FIRST",  merchant="Ola", amount="99")
        row2 = _base_row(txn_id="SECOND", merchant="Ola", amount="99")  # same dedup key
        df = pd.DataFrame([row1, row2])
        result = clean_dataframe(df)
        assert len(result) == 1
        assert result.loc[0, "txn_id"] == "FIRST"


# ── Test 4: category fill ─────────────────────────────────────────────────────

class TestCategoryFill:
    """Blank or NaN category becomes 'Uncategorised'."""

    def test_blank_category_filled(self):
        df = pd.DataFrame([_base_row(txn_id="T1", category="")])
        result = clean_dataframe(df)
        assert result.loc[0, "category"] == "Uncategorised"

    def test_nan_category_filled(self):
        df = pd.DataFrame([_base_row(txn_id="T2", category=float("nan"))])
        result = clean_dataframe(df)
        assert result.loc[0, "category"] == "Uncategorised"

    def test_valid_category_preserved(self):
        df = pd.DataFrame([_base_row(txn_id="T3", category="  Food  ")])
        result = clean_dataframe(df)
        assert result.loc[0, "category"] == "Food"


# ── Test 5: currency uppercase ────────────────────────────────────────────────

class TestCurrencyUppercase:
    """Currency is uppercased; unsupported codes are set to None."""

    def test_lowercase_inr(self):
        df = pd.DataFrame([_base_row(txn_id="T1", currency="inr")])
        result = clean_dataframe(df)
        assert result.loc[0, "currency"] == "INR"

    def test_lowercase_usd(self):
        df = pd.DataFrame([_base_row(txn_id="T2", currency="usd")])
        result = clean_dataframe(df)
        assert result.loc[0, "currency"] == "USD"

    def test_invalid_currency_becomes_none(self):
        df = pd.DataFrame([_base_row(txn_id="T3", currency="EUR")])
        result = clean_dataframe(df)
        assert result.loc[0, "currency"] is None, (
            "EUR is not in the allowed set {INR, USD} and should become None"
        )

    def test_mixed_case_currency(self):
        df = pd.DataFrame([_base_row(txn_id="T4", currency="Inr")])
        result = clean_dataframe(df)
        assert result.loc[0, "currency"] == "INR"
