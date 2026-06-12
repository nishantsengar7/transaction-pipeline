"""
app/utils/anomaly.py
--------------------
Rule-based anomaly detection.

Pure function — takes a DataFrame, returns it with two new columns added:
  • is_anomaly    (bool)
  • anomaly_reason (str | None)

No database access, no side effects.
"""

import logging
from typing import Optional

import pandas as pd

logger = logging.getLogger(__name__)

# Merchants that should never appear in USD transactions
DOMESTIC_MERCHANTS: frozenset = frozenset({
    "swiggy", "ola", "irctc", "zomato", "bigbasket",
    "flipkart", "myntra", "paytm", "phonepe",
})


def _is_domestic(merchant: str) -> bool:
    """Return True if the merchant name contains any domestic-only keyword."""
    merchant_lower = merchant.lower()
    return any(dm in merchant_lower for dm in DOMESTIC_MERCHANTS)


def detect_anomalies(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add ``is_anomaly`` and ``anomaly_reason`` columns to a cleaned DataFrame.

    Rule 1 — Statistical outlier (per account)
    -------------------------------------------
    For each ``account_id``, compute the median of all non-null ``amount``
    values.  Any row where ``amount > 3 × account_median`` is flagged.

    Reason format:
        "Amount exceeds 3x account median (median: {m:.2f}, amount: {a:.2f})"

    Rule 2 — Currency mismatch
    ---------------------------
    If ``currency == 'USD'`` and ``merchant`` contains a domestic-only name,
    the transaction is flagged.

    Reason format:
        "USD transaction with domestic-only merchant: {merchant}"

    Combined anomalies
    ------------------
    When both rules fire on the same row, the two reason strings are joined
    with ``" | "``.

    Parameters
    ----------
    df : pd.DataFrame
        Cleaned DataFrame (output of ``clean_dataframe``).

    Returns
    -------
    pd.DataFrame
        New DataFrame with ``is_anomaly`` and ``anomaly_reason`` appended.
        The input is *not* mutated.
    """
    df = df.copy()
    df["is_anomaly"] = False
    df["anomaly_reason"] = ""  # accumulate reasons as strings, set None at end

    # ── Rule 1: statistical outlier per account_id ────────────────────────────
    if "amount" in df.columns and "account_id" in df.columns:
        # Compute per-account median from non-null amounts only
        account_medians: pd.Series = (
            df[df["amount"].notna()]
            .groupby("account_id")["amount"]
            .median()
        )

        # Map median value back to every row (NaN for accounts with no amounts)
        df["_median"] = df["account_id"].map(account_medians)

        # Apply outlier rule: amount > 3 × median  (skip if median is 0 to
        # avoid false positives when all amounts for an account are 0)
        rule1_mask: pd.Series = (
            df["amount"].notna()
            & df["_median"].notna()
            & (df["_median"] > 0)
            & (df["amount"] > 3 * df["_median"])
        )

        if rule1_mask.any():
            df.loc[rule1_mask, "is_anomaly"] = True
            df.loc[rule1_mask, "anomaly_reason"] = df.loc[rule1_mask].apply(
                lambda row: (
                    f"Amount exceeds 3x account median "
                    f"(median: {row['_median']:.2f}, amount: {row['amount']:.2f})"
                ),
                axis=1,
            )
            logger.debug("Rule 1 flagged %d row(s).", rule1_mask.sum())

        df.drop(columns=["_median"], inplace=True)

    # ── Rule 2: currency mismatch ─────────────────────────────────────────────
    if "currency" in df.columns and "merchant" in df.columns:
        rule2_mask: pd.Series = (
            (df["currency"] == "USD")
            & df["merchant"].apply(lambda m: _is_domestic(str(m)))
        )

        if rule2_mask.any():
            for idx in df.loc[rule2_mask].index:
                merchant = df.at[idx, "merchant"]
                new_reason = f"USD transaction with domestic-only merchant: {merchant}"
                existing = df.at[idx, "anomaly_reason"]
                df.at[idx, "anomaly_reason"] = (
                    f"{existing} | {new_reason}" if existing else new_reason
                )

            df.loc[rule2_mask, "is_anomaly"] = True
            logger.debug("Rule 2 flagged %d row(s).", rule2_mask.sum())

    # Replace empty reason strings with None for clean rows
    df.loc[df["anomaly_reason"] == "", "anomaly_reason"] = None

    return df
