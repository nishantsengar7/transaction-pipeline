"""
main.py
-------
FastAPI application entrypoint.

Endpoints
---------
POST /jobs/upload           – upload a CSV, create a Job, enqueue processing
GET  /jobs/{job_id}/status  – poll the status of a specific job
GET  /jobs/{job_id}/results – full results: summary + transactions (Phase 3)
GET  /jobs                  – list all jobs (with optional ?status= filter)
"""

import io
import os
from typing import List, Optional
from uuid import UUID

import pandas as pd
from fastapi import Depends, FastAPI, File, HTTPException, Query, UploadFile, status
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.database import Base, engine, get_db
from app.models import Job, JobSummary, Transaction
from app.schemas import (
    JobResponse,
    JobResultsResponse,
    JobStatusResponse,
    JobSummaryOut,
    TransactionOut,
    UploadResponse,
)
from app.tasks import process_csv_job

# ── App instance ──────────────────────────────────────────────────────────────
app = FastAPI(
    title="Transaction Processor",
    description="AI-powered CSV transaction processing pipeline",
    version="3.0.0",
)

# ── CORS middleware ───────────────────────────────────────────────────────────
# Allow all origins during development.  Restrict `allow_origins` to your
# real frontend domain(s) in production.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Startup event ─────────────────────────────────────────────────────────────
@app.on_event("startup")
async def on_startup() -> None:
    """
    Create all database tables on application start.

    We use SQLAlchemy's `create_all` instead of Alembic migrations so the
    system boots with a single `docker compose up --build` – no manual
    migration step required.  Switch to Alembic for production schema management.
    """
    async with engine.begin() as conn:
        # `checkfirst=True` is the default, so existing tables are not dropped
        await conn.run_sync(Base.metadata.create_all)


# ── Helpers ───────────────────────────────────────────────────────────────────

def _validate_csv_extension(filename: str) -> None:
    """Raise 400 if the uploaded file does not have a .csv extension."""
    if not filename.lower().endswith(".csv"):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Only CSV files are accepted (.csv extension required).",
        )


# ── Routes ────────────────────────────────────────────────────────────────────

@app.post(
    "/jobs/upload",
    response_model=UploadResponse,
    status_code=status.HTTP_202_ACCEPTED,
    summary="Upload a CSV file and start processing",
)
async def upload_csv(
    file: UploadFile = File(..., description="CSV file containing transactions"),
    db: AsyncSession = Depends(get_db),
) -> UploadResponse:
    """
    Accepts a CSV upload, persists a Job record, saves the file to /tmp,
    and enqueues a Celery task for async processing.

    Returns 202 Accepted immediately so the client is not blocked while
    the (potentially long-running) pipeline executes.
    """
    # 1. Validate file type
    _validate_csv_extension(file.filename or "")

    # 2. Read raw bytes
    raw_bytes: bytes = await file.read()

    # 3. Count rows using pandas (header row excluded automatically)
    try:
        df = pd.read_csv(io.BytesIO(raw_bytes))
        row_count = len(df)
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=f"Could not parse CSV: {exc}",
        )

    # 4. Create Job record in DB
    job = Job(
        filename=file.filename,
        status="pending",
        row_count_raw=row_count,
    )
    db.add(job)
    await db.commit()
    await db.refresh(job)

    # 5. Persist CSV to /tmp so the Celery worker can read it
    tmp_path = f"/tmp/{job.id}.csv"
    with open(tmp_path, "wb") as f:
        f.write(raw_bytes)

    # 6. Enqueue the background task
    # str(job.id) converts the UUID to a plain string for JSON serialisation
    process_csv_job.delay(str(job.id))

    return UploadResponse(
        job_id=job.id,
        message=f"Job accepted. {row_count} rows enqueued for processing.",
    )


@app.get(
    "/jobs/{job_id}/status",
    response_model=JobStatusResponse,
    summary="Get the status of a specific job",
)
async def get_job_status(
    job_id: UUID,
    db: AsyncSession = Depends(get_db),
) -> JobStatusResponse:
    """
    Poll this endpoint to track a job's progress.

    Once status == ``"completed"``, the ``summary`` field is populated with:
      - total_transactions : total cleaned row count
      - anomaly_count      : number of flagged transactions
      - status_breakdown   : {"SUCCESS": N, "FAILED": N, "PENDING": N}

    Summary is computed on-the-fly from the ``transactions`` table so it
    always reflects the true persisted state.
    """
    # Fetch the job record
    result = await db.execute(select(Job).where(Job.id == job_id))
    job: Optional[Job] = result.scalar_one_or_none()

    if job is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Job {job_id} not found.",
        )

    summary_dict: Optional[dict] = None

    if job.status == "completed":
        # ── total_transactions ────────────────────────────────────────────────
        total_result = await db.execute(
            select(func.count())
            .select_from(Transaction)
            .where(Transaction.job_id == job_id)
        )
        total_transactions: int = total_result.scalar() or 0

        # ── anomaly_count ─────────────────────────────────────────────────────
        anomaly_result = await db.execute(
            select(func.count())
            .select_from(Transaction)
            .where(
                Transaction.job_id == job_id,
                Transaction.is_anomaly == True,  # noqa: E712 (SQLAlchemy requires ==)
            )
        )
        anomaly_count: int = anomaly_result.scalar() or 0

        # ── status_breakdown ──────────────────────────────────────────────────
        # Returns one row per distinct status value with its row count.
        status_rows = await db.execute(
            select(Transaction.status, func.count().label("cnt"))
            .where(Transaction.job_id == job_id)
            .group_by(Transaction.status)
        )
        status_breakdown: dict = {
            row.status: row.cnt
            for row in status_rows.all()
            if row.status is not None   # exclude rows where status cleaned to None
        }

        summary_dict = {
            "total_transactions": total_transactions,
            "anomaly_count": anomaly_count,
            "status_breakdown": status_breakdown,
        }

    return JobStatusResponse(
        job_id=job.id,
        status=job.status,
        summary=summary_dict,
    )


@app.get(
    "/jobs/{job_id}/results",
    response_model=JobResultsResponse,
    summary="Get full results for a completed job",
)
async def get_job_results(
    job_id: UUID,
    db: AsyncSession = Depends(get_db),
) -> JobResultsResponse:
    """
    Returns the complete results for a finished job, including:

    - **summary**: LLM-generated narrative, risk level, and spend totals
    - **transactions**: all cleaned & enriched rows
    - **anomalies**: subset of transactions where ``is_anomaly=True``
    - **category_breakdown**: per-category transaction counts

    Returns 404 if the job does not exist.
    Returns 400 if the job has not completed yet.
    """
    # ── Fetch job ─────────────────────────────────────────────────────────────
    job_result = await db.execute(select(Job).where(Job.id == job_id))
    job: Optional[Job] = job_result.scalar_one_or_none()

    if job is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Job {job_id} not found.",
        )

    if job.status != "completed":
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Job not completed yet",
        )

    # ── Fetch JobSummary (may be None if narrative step failed) ───────────────
    summary_result = await db.execute(
        select(JobSummary).where(JobSummary.job_id == job_id)
    )
    job_summary: Optional[JobSummary] = summary_result.scalar_one_or_none()

    summary_out: Optional[JobSummaryOut] = (
        JobSummaryOut.model_validate(job_summary) if job_summary else None
    )

    # ── Fetch all transactions for this job ───────────────────────────────────
    txn_result = await db.execute(
        select(Transaction)
        .where(Transaction.job_id == job_id)
        .order_by(Transaction.date.asc().nullslast())
    )
    txn_orm_list = txn_result.scalars().all()

    # Serialise to Pydantic models
    transactions: list[TransactionOut] = [
        TransactionOut.model_validate(t) for t in txn_orm_list
    ]

    # ── Derive anomalies and category_breakdown from the in-memory list ───────
    # No extra DB query needed — we already have all rows.
    anomalies: list[TransactionOut] = [t for t in transactions if t.is_anomaly]

    category_breakdown: dict[str, int] = {}
    for t in transactions:
        cat = t.category or "Unknown"
        category_breakdown[cat] = category_breakdown.get(cat, 0) + 1

    return JobResultsResponse(
        job_id=job_id,
        status=job.status,
        summary=summary_out,
        transactions=transactions,
        anomalies=anomalies,
        category_breakdown=category_breakdown,
    )


@app.get(
    "/jobs",
    response_model=List[JobResponse],
    summary="List all jobs",
)
async def list_jobs(
    job_status: Optional[str] = Query(
        default=None,
        alias="status",
        description="Filter by job status: pending | processing | completed | failed",
    ),
    db: AsyncSession = Depends(get_db),
) -> List[JobResponse]:
    """
    Returns all jobs, ordered by creation time (newest first).
    Optionally filter by `?status=<value>`.
    """
    query = select(Job).order_by(Job.created_at.desc())

    if job_status is not None:
        # Guard against values not in the allowed set
        valid_statuses = {"pending", "processing", "completed", "failed"}
        if job_status not in valid_statuses:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Invalid status '{job_status}'. Must be one of: {valid_statuses}",
            )
        query = query.where(Job.status == job_status)

    result = await db.execute(query)
    jobs = result.scalars().all()
    return [JobResponse.model_validate(j) for j in jobs]


# ── Health check ──────────────────────────────────────────────────────────────
@app.get("/health", summary="Health check", include_in_schema=False)
async def health() -> dict:
    """Simple liveness probe for container orchestration."""
    return {"status": "ok"}
