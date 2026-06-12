"""
models.py
---------
SQLAlchemy ORM models for the transaction processing pipeline.

Three tables:
  • jobs          – one row per uploaded CSV file / processing job
  • transactions  – one row per CSV row (after parsing)
  • job_summaries – one aggregated summary per job (written in Phase 2)
"""

import uuid
from datetime import datetime

from sqlalchemy import (
    Boolean,
    Column,
    Date,
    DateTime,
    ForeignKey,
    Integer,
    JSON,
    Numeric,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.dialects.postgresql import UUID

from app.database import Base


# ─────────────────────────────────────────────────────────────────────────────
# Job
# ─────────────────────────────────────────────────────────────────────────────
class Job(Base):
    """
    Represents a single CSV upload + processing lifecycle.

    status transitions:
        pending → processing → completed
                             → failed
    """

    __tablename__ = "jobs"

    id = Column(
        UUID(as_uuid=True),
        primary_key=True,
        default=uuid.uuid4,
        index=True,
    )
    filename = Column(String, nullable=False)
    # Valid statuses: pending | processing | completed | failed
    status = Column(String, nullable=False, default="pending")
    row_count_raw = Column(Integer, nullable=True)   # rows before cleaning
    row_count_clean = Column(Integer, nullable=True) # rows after cleaning (Phase 2)
    created_at = Column(DateTime, nullable=False, default=datetime.utcnow)
    completed_at = Column(DateTime, nullable=True)
    error_message = Column(Text, nullable=True)


# ─────────────────────────────────────────────────────────────────────────────
# Transaction
# ─────────────────────────────────────────────────────────────────────────────
class Transaction(Base):
    """
    One row per parsed transaction from the uploaded CSV.

    LLM-enriched fields (llm_category, llm_failed) are populated in Phase 2
    by the Gemini categorisation step.
    """

    __tablename__ = "transactions"

    id = Column(
        UUID(as_uuid=True),
        primary_key=True,
        default=uuid.uuid4,
    )
    job_id = Column(
        UUID(as_uuid=True),
        ForeignKey("jobs.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )

    # ── Raw CSV fields ────────────────────────────────────────────────────────
    txn_id = Column(String, nullable=True)
    date = Column(Date, nullable=True)
    merchant = Column(String, nullable=True)
    amount = Column(Numeric(12, 2), nullable=True)
    currency = Column(String(10), nullable=True)
    status = Column(String(20), nullable=True)
    category = Column(String(50), nullable=True)
    account_id = Column(String, nullable=True)

    # ── Anomaly detection fields (Phase 2) ────────────────────────────────────
    is_anomaly = Column(Boolean, nullable=False, default=False)
    anomaly_reason = Column(Text, nullable=True)

    # ── LLM enrichment fields (Phase 2) ──────────────────────────────────────
    llm_category = Column(String(50), nullable=True)
    llm_failed = Column(Boolean, nullable=False, default=False)


# ─────────────────────────────────────────────────────────────────────────────
# JobSummary
# ─────────────────────────────────────────────────────────────────────────────
class JobSummary(Base):
    """
    Aggregated financial summary for a completed job.
    Written by the Celery worker in Phase 2 after all transactions are processed.

    The unique constraint on job_id enforces a 1-to-1 relationship with Job.
    """

    __tablename__ = "job_summaries"

    __table_args__ = (
        UniqueConstraint("job_id", name="uq_job_summaries_job_id"),
    )

    id = Column(
        UUID(as_uuid=True),
        primary_key=True,
        default=uuid.uuid4,
    )
    job_id = Column(
        UUID(as_uuid=True),
        ForeignKey("jobs.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )

    total_transactions = Column(Integer, nullable=True)
    total_spend_inr = Column(Numeric(14, 2), nullable=True)
    total_spend_usd = Column(Numeric(14, 2), nullable=True)
    # top_merchants: list of {merchant: str, total: float} dicts
    top_merchants = Column(JSON, nullable=True)
    # status_breakdown: {"SUCCESS": 60, "FAILED": 15, "PENDING": 12}
    status_breakdown = Column(JSON, nullable=True)
    anomaly_count = Column(Integer, nullable=True)
    # narrative: LLM-generated plain-English summary of the job
    narrative = Column(Text, nullable=True)
    # risk_level: low | medium | high
    risk_level = Column(String(10), nullable=True)
