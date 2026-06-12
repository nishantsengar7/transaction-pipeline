"""
tests/test_anomaly.py
---------------------
Unit tests for app.utils.anomaly.detect_anomalies().

These tests exercise the pure detection function in complete isolation —
no database, no Celery, no network.

Run from the project root:
    pytest tests/test_anomaly.py -v
"""

import pandas as pd
import pytest

from app.utils.anomaly import detect_anomalies


# ── Helpers ───────────────────────────────────────────────────────────────────

def _make_df(rows: list[dict]) -> pd.DataFrame:
    """Construct a DataFrame from a list of row dicts."""
    return pd.DataFrame(rows)


def _row(
    account_id: str = "ACC1",
    amount: float = 100.0,
    currency: str = "INR",
    merchant: str = "Amazon",
) -> dict:
    """Return a minimal transaction row dict."""
    return {
        "account_id": account_id,
        "amount":     amount,
        "currency":   currency,
        "merchant":   merchant,
    }


# ── Test 1: Statistical outlier ───────────────────────────────────────────────

class TestStatisticalOutlier:
    """
    Rule 1: amount > 3 × account_median is flagged.

    Account ACC1 amounts: [100, 100, 100, 900]
    Median = (100 + 100) / 2 = 100  (average of 2nd and 3rd sorted values)
    Threshold = 3 × 100 = 300
    Only the 900-row exceeds the threshold.
    """

    def _build_df(self) -> pd.DataFrame:
        return _make_df([
            _row(amount=100.0, merchant="Flipkart"),
            _row(amount=100.0, merchant="Myntra"),
            _row(amount=100.0, merchant="Netflix"),
            _row(amount=900.0, merchant="Unknown"),
        ])

    def test_outlier_row_is_flagged(self):
        result = detect_anomalies(self._build_df())
        assert result.loc[3, "is_anomaly"] is True or result.loc[3, "is_anomaly"] == True

    def test_normal_rows_are_not_flagged(self):
        result = detect_anomalies(self._build_df())
        for idx in [0, 1, 2]:
            assert not result.loc[idx, "is_anomaly"], (
                f"Row {idx} with amount=100 should not be flagged "
                f"(threshold is 300)"
            )

    def test_outlier_reason_contains_median_and_amount(self):
        result = detect_anomalies(self._build_df())
        reason: str = result.loc[3, "anomaly_reason"]
        assert "median" in reason.lower()
        assert "100.00" in reason  # median value
        assert "900.00" in reason  # transaction amount

    def test_single_account_row_not_flagged(self):
        """A single-row account can never exceed 3 × its own median."""
        df = _make_df([_row(amount=9999.0)])
        result = detect_anomalies(df)
        # median([9999]) = 9999; 9999 > 3*9999 = 29997 → False
        assert not result.loc[0, "is_anomaly"]


# ── Test 2: Domestic merchant with USD ────────────────────────────────────────

class TestDomesticMerchantUSD:
    """Rule 2: currency == USD and merchant is domestic-only → flagged."""

    def test_swiggy_usd_flagged(self):
        df = _make_df([_row(currency="USD", merchant="Swiggy")])
        result = detect_anomalies(df)
        assert result.loc[0, "is_anomaly"] is True or result.loc[0, "is_anomaly"] == True

    def test_reason_mentions_domestic_merchant(self):
        df = _make_df([_row(currency="USD", merchant="Zomato")])
        result = detect_anomalies(df)
        assert "domestic-only merchant" in result.loc[0, "anomaly_reason"]
        assert "Zomato" in result.loc[0, "anomaly_reason"]

    def test_all_domestic_merchants_flagged(self):
        """Every merchant in DOMESTIC_MERCHANTS should trigger the rule."""
        domestic = ["swiggy", "ola", "irctc", "zomato", "bigbasket",
                    "flipkart", "myntra", "paytm", "phonepe"]
        for merchant in domestic:
            df = _make_df([_row(currency="USD", merchant=merchant.capitalize())])
            result = detect_anomalies(df)
            assert result.loc[0, "is_anomaly"], (
                f"'{merchant}' with USD should be flagged"
            )

    def test_domestic_inr_not_flagged_by_rule2(self):
        """Rule 2 only applies to USD; INR + domestic merchant is fine."""
        df = _make_df([_row(currency="INR", merchant="Swiggy")])
        result = detect_anomalies(df)
        # Rule 1 won't fire (single row); Rule 2 won't fire (INR not USD)
        assert not result.loc[0, "is_anomaly"]


# ── Test 3: Normal transaction not flagged ────────────────────────────────────

class TestNormalTransaction:
    """Ordinary transactions must not produce false positives."""

    def test_inr_non_domestic_not_flagged(self):
        """INR + non-domestic merchant + within-range amount → clean."""
        df = _make_df([
            _row(amount=150.0, currency="INR", merchant="Amazon"),
            _row(amount=120.0, currency="INR", merchant="Netflix"),
            _row(amount=130.0, currency="INR", merchant="Spotify"),
        ])
        result = detect_anomalies(df)
        # Median = 130; 150 > 390? No → all clean
        assert not result["is_anomaly"].any(), (
            "All amounts are within 3× median; no anomalies should be reported"
        )

    def test_usd_international_not_flagged(self):
        """USD + non-domestic merchant is perfectly legitimate."""
        df = _make_df([_row(currency="USD", merchant="Netflix")])
        result = detect_anomalies(df)
        assert not result.loc[0, "is_anomaly"]

    def test_anomaly_reason_is_none_for_clean_rows(self):
        df = _make_df([_row(amount=100.0, currency="INR", merchant="Amazon")])
        result = detect_anomalies(df)
        assert result.loc[0, "anomaly_reason"] is None


# ── Test 4: Combined anomaly reason ───────────────────────────────────────────

class TestCombinedAnomalyReason:
    """
    A row that triggers both Rule 1 and Rule 2 must have both reasons
    joined with " | ".

    Setup:
        Account ACC1 amounts [100, 100, 100, 900] → median = 100, threshold = 300
        Last row has amount=900 (> 300) AND currency=USD with Swiggy → both rules fire.
    """

    def _build_df(self) -> pd.DataFrame:
        return _make_df([
            _row(amount=100.0, currency="INR", merchant="Amazon"),
            _row(amount=100.0, currency="INR", merchant="Flipkart"),
            _row(amount=100.0, currency="INR", merchant="IRCTC"),
            _row(amount=900.0, currency="USD", merchant="Swiggy"),  # triggers both
        ])

    def test_both_rules_fire(self):
        result = detect_anomalies(self._build_df())
        assert result.loc[3, "is_anomaly"] is True or result.loc[3, "is_anomaly"] == True

    def test_reason_contains_separator(self):
        result = detect_anomalies(self._build_df())
        reason: str = result.loc[3, "anomaly_reason"]
        assert " | " in reason, (
            f"Combined reason should contain ' | ' but was: {reason!r}"
        )

    def test_reason_contains_both_rule_descriptions(self):
        result = detect_anomalies(self._build_df())
        reason: str = result.loc[3, "anomaly_reason"]
        assert "median" in reason.lower(), "Rule 1 description should mention 'median'"
        assert "domestic-only merchant" in reason, "Rule 2 description should mention 'domestic-only merchant'"
