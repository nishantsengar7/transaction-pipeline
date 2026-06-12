"""
tasks.py
--------
Celery application and full CSV processing pipeline.

Why sync SQLAlchemy here (not async)?
--------------------------------------
Celery workers run inside a regular synchronous Python process.  They do not
have a running asyncio event loop.  Using SQLAlchemy's async API inside a
sync function requires ``asyncio.run()`` which spins up/tears down a full
event loop per call — that is wasteful and adds complexity.

The simpler, idiomatic approach is to use SQLAlchemy's *synchronous* engine
(backed by psycopg2) directly inside Celery tasks.  FastAPI continues to use
the async engine; the two engines coexist without conflict.

DATABASE_URL in .env uses the ``postgresql+asyncpg://`` scheme for FastAPI.
We derive the sync URL by replacing ``+asyncpg`` with the default psycopg2
scheme so no extra env var is needed.

Pipeline stages
---------------
  0. Fetch Job, mark "processing"
  1. Load CSV with pandas
  2. Clean & normalise (clean_dataframe)
  3. Anomaly detection (detect_anomalies)
  4. Bulk-insert Transaction rows
  5. LLM Classification — categorise uncategorised transactions (Phase 3)
  6. LLM Narrative Summary — generate structured JSON report (Phase 3)
  7. Save JobSummary to DB (Phase 3)
  8. Finalise: mark "completed", clean up temp file
"""

import logging
import os
import uuid
from contextlib import contextmanager
from datetime import datetime
from typing import Generator, Optional

import pandas as pd
from celery import Celery
from sqlalchemy import create_engine, func, text
from sqlalchemy.orm import Session, sessionmaker

from app.models import Job, JobSummary, Transaction
from app.utils.anomaly import detect_anomalies
from app.utils.cleaner import clean_dataframe
from app.utils.llm import classify_transactions, generate_narrative

# ── Logging ───────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)

# ── Celery app ────────────────────────────────────────────────────────────────
REDIS_URL: str = os.environ.get("REDIS_URL", "redis://localhost:6379/0")

celery_app = Celery(
    "tasks",
    broker=REDIS_URL,
    backend=REDIS_URL,
    include=["app.tasks"],
)

celery_app.conf.update(
    task_serializer="json",
    result_serializer="json",
    accept_content=["json"],
    timezone="UTC",
    enable_utc=True,
)

# ── Synchronous DB engine ─────────────────────────────────────────────────────
# Convert  "postgresql+asyncpg://..."  →  "postgresql://..."
# so psycopg2 (already installed via psycopg2-binary) is used instead.
_RAW_DB_URL: str = os.environ.get("DATABASE_URL", "")
SYNC_DATABASE_URL: str = _RAW_DB_URL.replace("postgresql+asyncpg://", "postgresql://")

engine = create_engine(
    SYNC_DATABASE_URL,
    pool_pre_ping=True,   # verify connections before use
    pool_size=5,
    max_overflow=10,
)
SessionLocal = sessionmaker(bind=engine)


# ── Session helper ────────────────────────────────────────────────────────────
@contextmanager
def get_db_session() -> Generator[Session, None, None]:
    """
    Context manager that yields a SQLAlchemy sync session.

    On any unhandled exception the session is rolled back automatically
    before being closed, keeping the connection pool clean.
    """
    session: Session = SessionLocal()
    try:
        yield session
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


# ── Celery task ───────────────────────────────────────────────────────────────
@celery_app.task(name="app.tasks.process_csv_job", bind=True, max_retries=3)
def process_csv_job(self, job_id: str) -> dict:
    """
    Full CSV processing pipeline.

    Runs inside a Celery worker process using a synchronous DB session.

    Parameters
    ----------
    job_id : str
        UUID string of the Job record created during upload.

    Returns
    -------
    dict
        ``{"job_id": ..., "status": "completed" | "failed"}``
    """
    logger.info("Starting job %s", job_id)

    with get_db_session() as session:
        # ── Step 0: Fetch Job ─────────────────────────────────────────────────
        job: Optional[Job] = session.get(Job, uuid.UUID(job_id))
        if job is None:
            logger.error("Job %s not found in database — aborting.", job_id)
            return {"error": f"job {job_id} not found"}

        job.status = "processing"
        session.commit()
        logger.info("Job %s marked as processing.", job_id)

        try:
            # ── Step 1: Load CSV ──────────────────────────────────────────────
            tmp_path = f"/tmp/{job_id}.csv"
            logger.info("Reading CSV from %s", tmp_path)
            df_raw: pd.DataFrame = pd.read_csv(tmp_path)

            if df_raw.empty:
                raise ValueError("Uploaded CSV contains no data rows.")

            job.row_count_raw = len(df_raw)
            session.commit()
            logger.info("Job %s: %d raw rows loaded.", job_id, job.row_count_raw)

            # ── Step 2: Data cleaning ─────────────────────────────────────────
            logger.info("Job %s: cleaning data…", job_id)
            df_clean: pd.DataFrame = clean_dataframe(df_raw)
            logger.info(
                "Job %s: %d rows after cleaning (removed %d).",
                job_id, len(df_clean), job.row_count_raw - len(df_clean),
            )

            # ── Step 3: Anomaly detection ─────────────────────────────────────
            logger.info("Job %s: running anomaly detection…", job_id)
            df_final: pd.DataFrame = detect_anomalies(df_clean)
            anomaly_count = int(df_final["is_anomaly"].sum())
            logger.info(
                "Job %s: anomaly detection complete — %d anomal%s found.",
                job_id, anomaly_count, "y" if anomaly_count == 1 else "ies",
            )

            # ── Step 4: Bulk-insert transactions ──────────────────────────────
            logger.info("Job %s: inserting %d transaction rows…", job_id, len(df_final))
            transactions = []
            for _, row in df_final.iterrows():
                transactions.append(
                    Transaction(
                        job_id=uuid.UUID(job_id),
                        txn_id=_safe_str(row.get("txn_id")),
                        date=_safe_date(row.get("date")),
                        merchant=_safe_str(row.get("merchant")),
                        amount=_safe_float(row.get("amount")),
                        currency=_safe_str(row.get("currency"), 10),
                        status=_safe_str(row.get("status"), 20),
                        category=_safe_str(row.get("category"), 50),
                        account_id=_safe_str(row.get("account_id")),
                        is_anomaly=bool(row.get("is_anomaly", False)),
                        anomaly_reason=_safe_str(row.get("anomaly_reason")),
                        llm_category=None,
                        llm_failed=False,
                    )
                )

            # bulk_save_objects is faster than individual session.add() calls
            # because it skips ORM state tracking overhead.
            session.bulk_save_objects(transactions)
            job.row_count_clean = len(df_final)
            session.commit()
            logger.info("Job %s: transactions committed to DB.", job_id)

            # ── Step 5: LLM Classification ────────────────────────────────────
            _run_llm_classification(session, job_id)

            # ── Step 6 & 7: LLM Narrative + Save JobSummary ───────────────────
            _run_llm_narrative(session, job)

            # ── Step 8: Finalise ──────────────────────────────────────────────
            job.status = "completed"
            job.completed_at = datetime.utcnow()
            session.commit()

            # Clean up the temp CSV to avoid disk accumulation
            try:
                os.remove(tmp_path)
                logger.debug("Deleted temp file %s", tmp_path)
            except OSError as remove_err:
                # Non-fatal; the job is already completed
                logger.warning("Could not delete %s: %s", tmp_path, remove_err)

            logger.info("Job %s completed successfully.", job_id)
            return {"job_id": job_id, "status": "completed"}

        except Exception as exc:
            # ── Error handler ─────────────────────────────────────────────────
            logger.exception("Job %s failed: %s", job_id, exc)
            try:
                session.rollback()          # discard any partial writes
                job.status = "failed"
                job.error_message = str(exc)[:2000]  # guard against huge tracebacks
                session.commit()
            except Exception as db_err:
                # If we can't even persist the failure, log it and move on
                logger.error(
                    "Could not persist failure state for job %s: %s",
                    job_id, db_err,
                )
            return {"job_id": job_id, "status": "failed", "error": str(exc)}


# ── Phase 3 helpers ───────────────────────────────────────────────────────────

def _run_llm_classification(session: Session, job_id: str) -> None:
    """
    Step 5: Query uncategorised transactions, classify them in one batch,
    and write the results back to DB.

    Failures are caught and logged; they never propagate up to crash the job.
    """
    job_uuid = uuid.UUID(job_id)

    try:
        uncategorised: list[Transaction] = (
            session.query(Transaction)
            .filter(
                Transaction.job_id == job_uuid,
                Transaction.category == "Uncategorised",
            )
            .all()
        )

        if not uncategorised:
            logger.info(
                "Job %s: no uncategorised transactions — skipping LLM classification.",
                job_id,
            )
            return

        logger.info(
            "Job %s: classifying %d uncategorised transaction(s) via LLM…",
            job_id,
            len(uncategorised),
        )

        # Build the batch payload — ONE prompt for ALL rows
        input_list = [
            {
                "index": i,
                "merchant": t.merchant or "",
                "amount": float(t.amount) if t.amount is not None else 0.0,
                "currency": t.currency or "",
            }
            for i, t in enumerate(uncategorised)
        ]

        categories = classify_transactions(input_list)

        # Detect fallback: all "Other" AND more than 3 rows → LLM likely failed
        all_other = all(c == "Other" for c in categories)
        is_fallback = all_other and len(categories) > 3

        if is_fallback:
            logger.warning(
                "Job %s: LLM classification returned all-'Other' fallback — "
                "marking %d transactions as llm_failed=True.",
                job_id,
                len(uncategorised),
            )
            for txn in uncategorised:
                txn.llm_failed = True
        else:
            for txn, cat in zip(uncategorised, categories):
                txn.llm_category = cat
                txn.category = cat   # update display category too

        session.commit()
        logger.info("Job %s: LLM classification committed.", job_id)

    except Exception as exc:  # noqa: BLE001
        logger.error(
            "Job %s: LLM classification step failed unexpectedly: %s — continuing.",
            job_id,
            exc,
        )
        session.rollback()


def _run_llm_narrative(session: Session, job: Job) -> None:
    """
    Step 6 & 7: Compute aggregated stats from DB, call generate_narrative(),
    and persist a JobSummary record.

    Failures are caught and logged; they never propagate up to crash the job.
    """
    job_id = str(job.id)
    job_uuid = job.id

    try:
        # a) total_spend_inr
        inr_row = session.execute(
            text(
                "SELECT COALESCE(SUM(amount), 0) FROM transactions "
                "WHERE job_id = :jid AND currency = 'INR' AND status = 'SUCCESS'"
            ),
            {"jid": job_uuid},
        ).fetchone()
        total_spend_inr = float(inr_row[0]) if inr_row else 0.0

        # b) total_spend_usd
        usd_row = session.execute(
            text(
                "SELECT COALESCE(SUM(amount), 0) FROM transactions "
                "WHERE job_id = :jid AND currency = 'USD' AND status = 'SUCCESS'"
            ),
            {"jid": job_uuid},
        ).fetchone()
        total_spend_usd = float(usd_row[0]) if usd_row else 0.0

        # c) top_3_merchants
        merchant_rows = session.execute(
            text(
                "SELECT merchant, SUM(amount) AS total FROM transactions "
                "WHERE job_id = :jid AND status = 'SUCCESS' "
                "GROUP BY merchant ORDER BY total DESC LIMIT 3"
            ),
            {"jid": job_uuid},
        ).fetchall()
        top_3_merchants = [
            {"merchant": r[0] or "", "total": float(r[1])}
            for r in merchant_rows
        ]

        # d) anomaly_count
        anomaly_row = session.execute(
            text(
                "SELECT COUNT(*) FROM transactions "
                "WHERE job_id = :jid AND is_anomaly = TRUE"
            ),
            {"jid": job_uuid},
        ).fetchone()
        anomaly_count = int(anomaly_row[0]) if anomaly_row else 0

        # e) category_breakdown
        cat_rows = session.execute(
            text(
                "SELECT category, COUNT(*) FROM transactions "
                "WHERE job_id = :jid GROUP BY category"
            ),
            {"jid": job_uuid},
        ).fetchall()
        category_breakdown = {
            (r[0] or "Unknown"): int(r[1]) for r in cat_rows
        }

        # f) total_transactions from job record (already committed)
        total_transactions = job.row_count_clean or 0

        summary_data = {
            "total_spend_inr": total_spend_inr,
            "total_spend_usd": total_spend_usd,
            "top_merchants": top_3_merchants,
            "anomaly_count": anomaly_count,
            "total_transactions": total_transactions,
            "category_breakdown": category_breakdown,
        }

        logger.info("Job %s: requesting LLM narrative…", job_id)
        narrative_result = generate_narrative(summary_data)

        # Create and persist JobSummary
        job_summary = JobSummary(
            job_id=job_uuid,
            total_spend_inr=total_spend_inr,
            total_spend_usd=total_spend_usd,
            top_merchants=top_3_merchants,
            anomaly_count=anomaly_count,
            total_transactions=total_transactions,
            narrative=narrative_result["narrative"],
            risk_level=narrative_result["risk_level"],
        )
        session.add(job_summary)
        session.commit()
        logger.info(
            "Job %s: JobSummary saved (risk_level=%s).",
            job_id,
            narrative_result["risk_level"],
        )

    except Exception as exc:  # noqa: BLE001
        logger.error(
            "Job %s: LLM narrative/summary step failed: %s — continuing without summary.",
            job_id,
            exc,
        )
        session.rollback()


# ── Value coercion helpers (module-level for clarity) ─────────────────────────

def _safe_str(val, max_len: Optional[int] = None) -> Optional[str]:
    """Convert to str or None; truncate to max_len if given."""
    try:
        if pd.isna(val):
            return None
    except (TypeError, ValueError):
        pass
    s = str(val)
    return s[:max_len] if max_len else s


def _safe_float(val) -> Optional[float]:
    """Convert to float or None for NaN."""
    try:
        if pd.isna(val):
            return None
    except (TypeError, ValueError):
        pass
    try:
        return float(val)
    except (TypeError, ValueError):
        return None


def _safe_date(val):
    """Return a date object or None."""
    if val is None:
        return None
    try:
        if pd.isna(val):
            return None
    except (TypeError, ValueError):
        pass
    return val
