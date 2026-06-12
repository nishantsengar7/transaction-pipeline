# AI-Powered Transaction Processing Pipeline

An AI-powered backend API that accepts a dirty CSV of financial transactions, processes it asynchronously through a Celery job queue (cleaning data, detecting anomalies, and classifying transactions via Gemini LLM), and returns structured results via a REST API.

![Python 3.12](https://img.shields.io/badge/Python-3.12-blue)
![FastAPI](https://img.shields.io/badge/FastAPI-0.111.0-009688)
![Celery](https://img.shields.io/badge/Celery-5.3.6-37814A)
![Docker](https://img.shields.io/badge/Docker-Compose-2496ED)
![PostgreSQL](https://img.shields.io/badge/PostgreSQL-15-336791)
![Redis](https://img.shields.io/badge/Redis-Alpine-DC382D)

## 🏛️ Architecture Overview

The system operates as a fully decoupled, asynchronous pipeline. Clients upload CSVs via the **FastAPI** interface, which saves the file and immediately enqueues a job into a **Redis Queue**. A background **Celery Worker** picks up the job, performs data cleaning, runs rule-based anomaly detection, saves transactions to a **PostgreSQL** database, and batches uncategorised rows to the **Gemini 1.5 Flash API** for LLM classification and narrative generation. Clients poll the API to retrieve the final structured payload.

## 📋 Prerequisites

- Docker Desktop installed
- Docker Compose v2+
- A free Gemini API key from [aistudio.google.com](https://aistudio.google.com/)
- Git

## 🚀 Quick Start

Follow these steps to get the pipeline running locally in under a minute.

**Step 1:** Clone the repository
```bash
git clone https://github.com/your-username/ai-transaction-pipeline.git
cd ai-transaction-pipeline
```

**Step 2:** Create `.env` file
```bash
cp .env.example .env
```
Open `.env` in your text editor and add your `GEMINI_API_KEY`.

**Step 3:** Start everything
```bash
docker compose up --build -d
```

**Step 4:** Verify all services are running
```bash
docker compose ps
```
*Expected output:*
```
NAME                 IMAGE                     COMMAND                  SERVICE    STATUS    PORTS
alemeno-api-1        alemeno-api               "uvicorn app.main:ap…"   api        Up        0.0.0.0:8000->8000/tcp
alemeno-postgres-1   postgres:15               "docker-entrypoint.s…"   postgres   Up        0.0.0.0:5432->5432/tcp
alemeno-redis-1      redis:alpine              "docker-entrypoint.s…"   redis      Up        0.0.0.0:6379->6379/tcp
alemeno-worker-1     alemeno-worker            "celery -A app.tasks…"   worker     Up        
```

**Step 5:** Wait for API startup
```bash
docker compose logs api -f
```
Wait until you see `Application startup complete.` in the logs.

## 🔌 API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| `POST` | `/jobs/upload` | Upload a dirty CSV file to trigger a new processing job. |
| `GET` | `/jobs/{job_id}/status` | Lightweight status check for a specific job. |
| `GET` | `/jobs/{job_id}/results` | Fetch the complete processed output of a completed job. |
| `GET` | `/jobs` | List all processed jobs, with optional filtering. |

### POST `/jobs/upload`
Upload a CSV file to enqueue a new transaction processing job.

- **Request:** `multipart/form-data`, field name `file`, CSV only.
- **Response:**
  ```json
  {
    "job_id": "550e8400-e29b-41d4-a716-446655440000",
    "message": "Job accepted. 95 rows enqueued for processing."
  }
  ```
- **Example:**
  ```bash
  curl -X POST http://localhost:8000/jobs/upload -F "file=@transactions.csv"
  ```

### GET `/jobs/{job_id}/status`
Check the status of a specific processing job.

- **Response (Pending):**
  ```json
  {
    "job_id": "550e8400-e29b-41d4-a716-446655440000",
    "status": "processing",
    "summary": null
  }
  ```
- **Response (Completed):**
  ```json
  {
    "job_id": "550e8400-e29b-41d4-a716-446655440000",
    "status": "completed",
    "summary": {
      "id": "da5ab1fb-a115-4ba8-9c59-d8975ed41d3b",
      "job_id": "550e8400-e29b-41d4-a716-446655440000",
      "total_spend_inr": 1548238.16,
      "total_spend_usd": 154784.81,
      "top_merchants": [
        { "total": 294248.81, "merchant": "Jio Recharge" }
      ],
      "anomaly_count": 21,
      "narrative": "Spending was concentrated in Food and Travel. Risk level is high due to multiple large anomalous transactions.",
      "risk_level": "high"
    }
  }
  ```
- **Example:**
  ```bash
  curl http://localhost:8000/jobs/550e8400-e29b-41d4-a716-446655440000/status
  ```

### GET `/jobs/{job_id}/results`
Retrieve the full transaction dataset, LLM classification, and financial summary for a completed job.

- **Example Response:**
  ```json
  {
    "job_id": "550e8400-e29b-41d4-a716-446655440000",
    "status": "completed",
    "summary": {
      "id": "da5ab1fb-a115-4ba8-9c59-d8975ed41d3b",
      "job_id": "550e8400-e29b-41d4-a716-446655440000",
      "total_spend_inr": 1548238.16,
      "total_spend_usd": 154784.81,
      "top_merchants": [
        { "total": 294248.81, "merchant": "Jio Recharge" }
      ],
      "anomaly_count": 21,
      "narrative": "Spending was concentrated in Food and Travel. Risk level is high due to multiple large anomalous transactions.",
      "risk_level": "high"
    },
    "transactions": [
      {
        "id": "808f6eac-202d-49b9-ad17-17ecbb3e5071",
        "job_id": "550e8400-e29b-41d4-a716-446655440000",
        "txn_id": "TXN001",
        "date": "2024-02-17",
        "merchant": "Swiggy",
        "amount": 450.0,
        "currency": "INR",
        "status": "SUCCESS",
        "category": "Food",
        "account_id": "ACC001",
        "is_anomaly": false,
        "anomaly_reason": null,
        "llm_category": "Food",
        "llm_failed": false
      }
    ],
    "anomalies": [
      {
        "id": "db575386-1d3b-4061-8a4b-d0ee4223f5c5",
        "job_id": "550e8400-e29b-41d4-a716-446655440000",
        "txn_id": "TXN2000",
        "date": "2024-07-15",
        "merchant": "Jio Recharge",
        "amount": 175917.65,
        "currency": "INR",
        "status": "SUCCESS",
        "category": "Utilities",
        "account_id": "ACC002",
        "is_anomaly": true,
        "anomaly_reason": "Amount exceeds 3x account median (median: 9837.85, amount: 175917.65)",
        "llm_category": "Utilities",
        "llm_failed": false
      }
    ],
    "category_breakdown": {
      "Uncategorised": 13,
      "Shopping": 17,
      "Food": 13
    }
  }
  ```
- **Example:**
  ```bash
  curl http://localhost:8000/jobs/550e8400-e29b-41d4-a716-446655440000/results
  ```

### GET `/jobs`
List all processed jobs in the system, ordered chronologically.

- **Query Parameters:** `?status=completed` (optional)
- **Example:**
  ```bash
  curl "http://localhost:8000/jobs?status=completed"
  ```

## 🛤️ Complete Walkthrough

Test the entire flow sequentially. 

**Upload a File:**
```bash
curl -X POST http://localhost:8000/jobs/upload -F "file=@transactions.csv"
```
*(Assume it returns `"job_id": "550e8400-e29b-41d4-a716-446655440000"`)*

**Poll Status:**
```bash
curl http://localhost:8000/jobs/550e8400-e29b-41d4-a716-446655440000/status
```
*(Wait a few seconds and run again until `"status": "completed"` is returned)*

**Retrieve Full Results:**
```bash
curl http://localhost:8000/jobs/550e8400-e29b-41d4-a716-446655440000/results
```

## ⚙️ Processing Pipeline

```ascii
┌─────────────────────────────────────────┐
│           CELERY WORKER PIPELINE        │
├─────────────────────────────────────────┤
│ Step 1: Data Cleaning                   │
│  ├── Normalize dates to ISO 8601        │
│  ├── Strip $ from amounts               │
│  ├── Uppercase status + currency        │
│  ├── Fill missing categories            │
│  └── Remove duplicate rows              │
│                                         │
│ Step 2: Anomaly Detection               │
│  ├── Flag amount > 3x account median    │
│  └── Flag USD + domestic merchant       │
│                                         │
│ Step 3: Save to PostgreSQL              │
│                                         │
│ Step 4: LLM Classification (Gemini)     │
│  ├── Batch all uncategorised rows       │
│  ├── Single API call                    │
│  └── Retry 3x with backoff              │
│                                         │
│ Step 5: LLM Narrative Summary           │
│  ├── Compute spend stats from DB        │
│  ├── Single Gemini call                 │
│  └── Returns narrative + risk_level     │
│                                         │
│ Step 6: Save JobSummary + Complete      │
└─────────────────────────────────────────┘
```

## 🧹 Data Cleaning Rules

Before any transaction touches the database, it is sanitised:

| Field | Issue | Fix Applied |
|---|---|---|
| `txn_id` | Missing or blank | Filled dynamically with `"TXN-{row_index}"` |
| `date` | Variable string formats | Parsed natively, cast to ISO 8601 format |
| `amount` | Symbols or whitespace | Stripped of `$` and cast to float |
| `currency` | Invalid strings | Uppercased. Stripped if not `INR` or `USD` |
| `status` | Invalid strings | Uppercased. Stripped if not `SUCCESS/FAILED/PENDING` |
| `category` | Missing or blank | Defaulted to `"Uncategorised"` |
| `merchant` | Missing or blank | Defaulted to `"Unknown"` |
| `account_id` | Missing or blank | Defaulted to `"UNKNOWN"` |
| *(Entire Row)* | Duplicate entries | Exact duplicates removed across `(merchant, amount, currency, date, account_id)` |

## 🚨 Anomaly Detection Rules

The worker executes pure algorithmic anomaly detection before LLM categorisation.

**Rule 1: Statistical Outlier**
- Automatically flags any transaction whose `amount` exceeds 3 times the median spending volume of its specific `account_id`.
- *Example Reason:* "Amount exceeds 3x account median (median: 5413.62, amount: 91185.10)"

**Rule 2: Currency Mismatch**
- Identifies explicitly Indian domestic merchants that were billed in `USD`.
- **Domestic Merchants Tracked:** Swiggy, Ola, IRCTC, Zomato, BigBasket, Flipkart, Myntra, Paytm, PhonePe.
- *Example Reason:* "USD transaction with domestic-only merchant: Zomato"

## 📁 Project Structure

```text
project/
├── app/
│   ├── main.py          # FastAPI app, all endpoints
│   ├── models.py        # SQLAlchemy models
│   ├── schemas.py       # Pydantic schemas
│   ├── database.py      # DB connection + session
│   ├── tasks.py         # Celery pipeline
│   └── utils/
│       ├── cleaner.py   # Data cleaning logic
│       ├── anomaly.py   # Anomaly detection logic
│       └── llm.py       # Gemini API integration
├── tests/
│   ├── test_cleaner.py  # Unit tests for data cleaner
│   ├── test_anomaly.py  # Unit tests for anomaly engine
│   └── test_llm.py      # Mocked LLM API unit tests
├── docker-compose.yml   # Multi-container orchestration
├── Dockerfile           # App image definition
├── requirements.txt     # Python dependencies
├── .env.example         # Environment template
└── README.md            # You are here
```

## 🔐 Environment Variables

| Variable | Required | Description | Example |
|---|---|---|---|
| `POSTGRES_USER` | Yes | Database username | `txn_user` |
| `POSTGRES_PASSWORD` | Yes | Database password | `changeme_secret` |
| `POSTGRES_DB` | Yes | Database name | `txn_db` |
| `DATABASE_URL` | Yes | Async SQLAlchemy connection string | `postgresql+asyncpg://user:pass@postgres:5432/txn_db` |
| `REDIS_URL` | Yes | Celery broker/backend URI | `redis://redis:6379/0` |
| `GEMINI_API_KEY` | Yes | API key for Gemini 2.5 Flash | `AIzaSyB8x...` |

## 🧪 Running Tests

The application features a comprehensive test suite executed entirely via Pytest. Run the tests inside the API container context:

```bash
docker compose exec api pytest tests/ -v
```

*Expected output:*
```
============================= test session starts =============================
plugins: anyio-4.13.0, langsmith-0.6.0
collected 23 items

tests/test_llm.py::TestClassifyTransactions::test_successful_classification PASSED [  4%]
tests/test_anomaly.py::TestDomesticMerchantUSD::test_swiggy_usd_flagged PASSED [ 60%]
...
============================= 23 passed in 4.15s ==============================
```

## 🛑 Stopping the Application

Stop and retain database volumes:
```bash
docker compose down
```

Stop and **destroy** all database volumes / queues:
```bash
docker compose down -v
```

## 🤔 Design Decisions

- **Why FastAPI over Django REST?**
  FastAPI natively supports asyncio, which is essential for the high-throughput, non-blocking polling endpoints (`/jobs/{id}/results`).
- **Why Celery over RQ?**
  Celery provides advanced pipeline features (chains, chords, exponential backoff, and robust error handling) suited for multi-stage external API tasks.
- **Why sync SQLAlchemy in Celery tasks?**
  Celery operates via `prefork` multi-processing which conflicts natively with asynchronous SQLAlchemy event loops. Synchronous ORM calls maintain stability within worker processes.
- **Why batch LLM calls instead of per-row?**
  Gemini API is heavily rate-limited and introduces latency. Packing up to 50+ unlabelled transactions into a single LLM prompt improves processing speed exponentially and saves network overhead.
- **Why polling instead of webhooks?**
  Polling keeps client integration extremely simple, requiring zero ingress routing or external webhook servers for the client.

## 🚧 Known Limitations & Future Improvements

**Current Limitations:**
- Single Celery worker is bottlenecked by the LLM response time on highly concurrent bulk uploads.
- The API is unauthenticated; anyone can trigger a job or read a payload.
- LLM latency scales directly with the number of unclassified rows submitted.
- No database connection pooling active.

**Future Improvements (Production Scale):**
- **Horizontal Scaling:** Deploy multiple Celery workers across a Kubernetes cluster.
- **pgBouncer:** Implement a robust DB connection pooler instead of native SQLAlchemy pooling.
- **WebSockets:** Stream real-time job processing states to clients.
- **Redis Streams:** Upgrade Celery broker from basic Redis pub/sub to Redis Streams for durability.
- **Rate Limiting:** Protect the upload endpoint against DDOS or spam using `slowapi`.
- **JWT Authentication:** Secure all endpoints via OAuth2 / JWT protocols.
