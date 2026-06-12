"""
app/utils/cleaner.py
--------------------
Pure CSV cleaning function.

No database access, no side effects.  Takes a raw DataFrame, returns a
cleaned one.  Designed to be unit-tested independently of the rest of the
application.
"""

import logging
from datetime import date
from typing import Optional

import pandas as pd
from dateutil import parser as dateutil_parser

logger = logging.getLogger(__name__)

# Allowed domain values
VALID_CURRENCIES: frozenset = frozenset({"INR", "USD"})
VALID_STATUSES: frozenset = frozenset({"SUCCESS", "FAILED", "PENDING"})


# ── Private helpers ───────────────────────────────────────────────────────────

def _parse_date(val) -> Optional[date]:
    """
    Parse a date string using dateutil, which handles both DD-MM-YYYY and
    YYYY/MM/DD (and many other formats).

    ``dayfirst=True`` ensures "15-06-2024" is read as 15th June, not 6th of
    the 15th month (which would raise an error, but passing dayfirst avoids
    ambiguity with "01-02-2024" style inputs).

    Returns None if parsing fails.
    """
    try:
        if pd.isna(val):
            return None
    except (TypeError, ValueError):
        pass  # val is not a scalar NaN-like (e.g. it's a list)
    try:
        return dateutil_parser.parse(str(val).strip(), dayfirst=True).date()
    except Exception:
        logger.debug("Could not parse date value: %r", val)
        return None


def _clean_amount(val) -> Optional[float]:
    """
    Strip leading '$' and surrounding whitespace, then coerce to float.
    Returns None on conversion failure.
    """
    try:
        if pd.isna(val):
            return None
    except (TypeError, ValueError):
        pass
    cleaned = str(val).replace("$", "").strip()
    try:
        return float(cleaned)
    except (ValueError, TypeError):
        logger.debug("Could not parse amount value: %r", val)
        return None


def _str_or_blank(val) -> str:
    """
    Safely coerce *val* to a stripped string.
    Returns '' for any NaN / NaT / None value.
    """
    try:
        if pd.isna(val):
            return ""
    except (TypeError, ValueError):
        pass
    return str(val).strip()


# ── Public API ────────────────────────────────────────────────────────────────

def clean_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """
    Clean and normalise a raw transactions DataFrame.

    Cleaning steps (applied in order)
    -----------------------------------
    a) txn_id   – fill blank / NaN with ``"TXN-{row_index}"``
    b) date     – parse with dateutil (handles DD-MM-YYYY, YYYY/MM/DD, …)
    c) amount   – strip ``$`` / whitespace, coerce to float; None on failure
    d) currency – strip + uppercase; set None if not in {INR, USD}
    e) status   – strip + uppercase; set None if not in {SUCCESS, FAILED, PENDING}
    f) category – strip; fill blank / NaN with ``"Uncategorised"``
    g) merchant – strip; fill blank / NaN with ``"Unknown"``
    h) account_id – fill blank / NaN with ``"UNKNOWN"``
    i) deduplicate exact rows on (merchant, amount, currency, date, account_id),
       keeping the first occurrence

    Parameters
    ----------
    df : pd.DataFrame
        Raw DataFrame produced by ``pd.read_csv``.

    Returns
    -------
    pd.DataFrame
        New cleaned DataFrame.  The input is *not* mutated.
    """
    df = df.copy()

    # Guarantee that all expected columns exist (add as None if absent in CSV)
    for col in ("txn_id", "date", "amount", "currency", "status",
                "category", "merchant", "account_id"):
        if col not in df.columns:
            df[col] = None

    # ── a) txn_id ─────────────────────────────────────────────────────────────
    df["txn_id"] = df.apply(
        lambda row: (
            f"TXN-{row.name}"         # row.name == index label
            if _str_or_blank(row["txn_id"]) == ""
            else _str_or_blank(row["txn_id"])
        ),
        axis=1,
    )

    # ── b) date ───────────────────────────────────────────────────────────────
    df["date"] = df["date"].apply(_parse_date)

    # ── c) amount ─────────────────────────────────────────────────────────────
    df["amount"] = df["amount"].apply(_clean_amount)

    # ── d) currency ───────────────────────────────────────────────────────────
    def _clean_currency(val) -> Optional[str]:
        s = _str_or_blank(val).upper()
        return s if s in VALID_CURRENCIES else None

    df["currency"] = df["currency"].apply(_clean_currency)

    # ── e) status ─────────────────────────────────────────────────────────────
    def _clean_status(val) -> Optional[str]:
        s = _str_or_blank(val).upper()
        return s if s in VALID_STATUSES else None

    df["status"] = df["status"].apply(_clean_status)

    # ── f) category ───────────────────────────────────────────────────────────
    df["category"] = df["category"].apply(
        lambda v: _str_or_blank(v) or "Uncategorised"
    )

    # ── g) merchant ───────────────────────────────────────────────────────────
    df["merchant"] = df["merchant"].apply(
        lambda v: _str_or_blank(v) or "Unknown"
    )

    # ── h) account_id ─────────────────────────────────────────────────────────
    df["account_id"] = df["account_id"].apply(
        lambda v: _str_or_blank(v) or "UNKNOWN"
    )

    # ── i) Remove exact duplicate rows ────────────────────────────────────────
    dedup_cols = [c for c in ("merchant", "amount", "currency", "date", "account_id")
                  if c in df.columns]
    before = len(df)
    df = df.drop_duplicates(subset=dedup_cols, keep="first").reset_index(drop=True)
    removed = before - len(df)
    if removed:
        logger.info("Removed %d duplicate row(s) during cleaning.", removed)

    return df
