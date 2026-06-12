"""
schemas.py
----------
Pydantic v2 request / response schemas.

Each schema maps closely to a SQLAlchemy model but is intentionally
kept separate to decouple the API surface from the DB layer.
"""

from datetime import datetime
import datetime as dt
from typing import Any, Optional
from uuid import UUID

from pydantic import BaseModel, ConfigDict, field_serializer


# ─────────────────────────────────────────────────────────────────────────────
# Job schemas
# ─────────────────────────────────────────────────────────────────────────────

class JobCreate(BaseModel):
    """Payload accepted when creating a job programmatically (not via upload)."""
    filename: str


class JobResponse(BaseModel):
    """
    Full representation of a Job row, returned by list / detail endpoints.

    `model_config = ConfigDict(from_attributes=True)` is the Pydantic v2
    equivalent of the old `orm_mode = True`; it enables constructing this
    schema from a SQLAlchemy ORM object via `.model_validate(orm_obj)`.
    """

    model_config = ConfigDict(from_attributes=True)

    id: UUID
    filename: str
    status: str
    row_count_raw: Optional[int] = None
    row_count_clean: Optional[int] = None
    created_at: datetime
    completed_at: Optional[datetime] = None
    error_message: Optional[str] = None


class JobStatusResponse(BaseModel):
    """Lightweight status check – returned by GET /jobs/{job_id}/status."""

    model_config = ConfigDict(from_attributes=True)

    job_id: UUID
    status: str
    # summary is populated once the job completes
    summary: Optional[dict[str, Any]] = None


# ─────────────────────────────────────────────────────────────────────────────
# Upload response
# ─────────────────────────────────────────────────────────────────────────────

class UploadResponse(BaseModel):
    """Returned immediately after a successful CSV upload."""
    job_id: UUID
    message: str


# ─────────────────────────────────────────────────────────────────────────────
# Phase 3 – results endpoint schemas
# ─────────────────────────────────────────────────────────────────────────────

class TransactionOut(BaseModel):
    """
    Full transaction row as returned by GET /jobs/{job_id}/results.

    ``date`` is serialised as an ISO-format string so the JSON payload
    always contains a plain string, not a nested object.
    """

    model_config = ConfigDict(from_attributes=True)

    id: UUID
    job_id: UUID
    txn_id: Optional[str] = None
    date: Optional[dt.date] = None
    merchant: Optional[str] = None
    amount: Optional[float] = None
    currency: Optional[str] = None
    status: Optional[str] = None
    category: Optional[str] = None
    account_id: Optional[str] = None
    is_anomaly: bool = False
    anomaly_reason: Optional[str] = None
    llm_category: Optional[str] = None
    llm_failed: bool = False




class JobSummaryOut(BaseModel):
    """
    Aggregated financial summary returned inside the results response.
    """

    model_config = ConfigDict(from_attributes=True)

    id: UUID
    job_id: UUID
    total_spend_inr: Optional[float] = None
    total_spend_usd: Optional[float] = None
    top_merchants: Optional[list] = None
    anomaly_count: Optional[int] = None
    narrative: Optional[str] = None
    risk_level: Optional[str] = None


class JobResultsResponse(BaseModel):
    """
    Full results payload for GET /jobs/{job_id}/results.

    Contains the job summary, all transactions, the anomalous subset,
    and a per-category breakdown derived from the transaction list.
    """

    model_config = ConfigDict(from_attributes=True)

    job_id: UUID
    status: str
    summary: Optional[JobSummaryOut] = None
    transactions: list[TransactionOut]
    anomalies: list[TransactionOut]
    category_breakdown: dict[str, int]
