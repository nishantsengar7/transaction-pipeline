"""
app/utils/llm.py
----------------
Gemini 2.5 Flash integration for Phase 3.

Two pure functions:
  • classify_transactions()  – batch-classify uncategorised rows in one API call
  • generate_narrative()     – generate a structured JSON spending report

Both functions are:
  - Fully synchronous (safe to call from Celery workers)
  - Resilient: 3 attempts with exponential back-off; failures return safe defaults
  - Side-effect-free: no DB access, no file I/O

CRITICAL: classify_transactions() sends ALL rows in a SINGLE prompt — never
one call per row.
"""

import json
import logging
import os
import re
import time

from google import genai

logger = logging.getLogger(__name__)

# ── Gemini setup (lazy) ───────────────────────────────────────────────────────
# The new google.genai SDK validates the API key at Client() construction time.
# Initialising at module level would raise ValueError in tests (no key set).
# Instead we keep `client` as None and build it on the first real API call.
_MODEL = "gemini-2.5-flash"
client = None  # replaced by _get_client() on first use; also patched in tests


def _get_client():
    """Return the shared Gemini client, creating it on the first call."""
    global client
    if client is None:
        api_key = os.environ.get("GEMINI_API_KEY", "")
        client = genai.Client(api_key=api_key)
    return client


# ── Allowed categories ────────────────────────────────────────────────────────
CATEGORIES: list[str] = [
    "Food",
    "Shopping",
    "Travel",
    "Transport",
    "Utilities",
    "Cash Withdrawal",
    "Entertainment",
    "Other",
]


def _parse_retry_delay(exc: Exception, default: float = 5.0, cap: float = 60.0) -> float:
    """
    Extract the ``retryDelay`` seconds hint from a Gemini 429 error message.

    The API embeds strings like ``'retryDelay': '42s'`` in the error detail.
    Falls back to *default* if no delay can be parsed, and clamps to *cap*.
    """
    match = re.search(r"retryDelay['\"]?:\s*['\"]?(\d+)s", str(exc))
    if match:
        return min(float(match.group(1)), cap)
    return min(default, cap)


def _strip_markdown_fences(text: str) -> str:
    """
    Remove ```json ... ``` or ``` ... ``` wrappers that Gemini sometimes adds.

    Steps:
      1. Strip leading/trailing whitespace.
      2. Remove a leading fence line (``` or ```json).
      3. Remove a trailing ```.
    """
    text = text.strip()
    # Remove opening fence (handles ```json\n or ```\n)
    if text.startswith("```"):
        # drop the first line (the fence opener)
        first_newline = text.find("\n")
        if first_newline != -1:
            text = text[first_newline + 1:]
        else:
            text = text[3:]  # just the backticks with nothing after
    # Remove closing fence
    if text.endswith("```"):
        text = text[: text.rfind("```")]
    return text.strip()


# ── Function 1: classify_transactions ────────────────────────────────────────

def classify_transactions(transactions: list[dict]) -> list[str]:
    """
    Classify a batch of transactions into spending categories via Gemini.

    Parameters
    ----------
    transactions : list[dict]
        Each dict must have keys: index, merchant, amount, currency.
        Example::

            [
                {"index": 0, "merchant": "Swiggy",  "amount": 450.0,  "currency": "INR"},
                {"index": 1, "merchant": "IRCTC",   "amount": 1200.0, "currency": "INR"},
            ]

    Returns
    -------
    list[str]
        Category strings in the same order as the input.
        Falls back to ``["Other"] * len(transactions)`` on repeated failure.
    """
    n = len(transactions)
    if n == 0:
        return []

    prompt = f"""You are a financial transaction classifier.
Classify each transaction into exactly one of these categories:
Food, Shopping, Travel, Transport, Utilities, Cash Withdrawal, \
Entertainment, Other.

Transactions:
{json.dumps(transactions, indent=2)}

Rules:
- Return ONLY a valid JSON array of strings, one per transaction, in order.
- Array length must exactly match input length ({n}).
- Each element must be one of the allowed categories exactly.
- No explanation, no markdown, no extra text. Only the JSON array.

Example output for 3 transactions:
["Food", "Travel", "Shopping"]
"""

    for attempt in range(3):
        _last_exc: Exception = Exception()  # keeps exc alive past the except block
        try:
            response = _get_client().models.generate_content(
                model=_MODEL, contents=prompt
            )
            raw = _strip_markdown_fences(response.text)
            parsed = json.loads(raw)

            if not isinstance(parsed, list):
                raise ValueError(f"Expected a JSON array, got {type(parsed).__name__}")
            if len(parsed) != n:
                raise ValueError(
                    f"Response length mismatch: expected {n}, got {len(parsed)}"
                )

            # Validate every element is an allowed category
            validated: list[str] = []
            for item in parsed:
                validated.append(item if item in CATEGORIES else "Other")

            logger.info(
                "classify_transactions: classified %d transactions on attempt %d.",
                n,
                attempt + 1,
            )
            return validated

        except json.JSONDecodeError as exc:
            _last_exc = exc
            logger.warning(
                "classify_transactions attempt %d: malformed JSON — %s",
                attempt + 1,
                exc,
            )
        except Exception as exc:  # noqa: BLE001
            _last_exc = exc
            logger.warning(
                "classify_transactions attempt %d failed: %s",
                attempt + 1,
                exc,
            )

        if attempt < 2:
            sleep_s = (
                _parse_retry_delay(_last_exc)
                if "429" in str(_last_exc) or "RESOURCE_EXHAUSTED" in str(_last_exc)
                else 2 ** attempt
            )
            logger.info("Retrying classify_transactions in %.0fs…", sleep_s)
            time.sleep(sleep_s)

    # All 3 attempts exhausted
    logger.error(
        "classify_transactions: all 3 attempts failed for %d transactions. "
        "Returning fallback ['Other'] list.",
        n,
    )
    return ["Other"] * n


# ── Function 2: generate_narrative ───────────────────────────────────────────

def generate_narrative(summary_data: dict) -> dict:
    """
    Generate a structured spending narrative using Gemini.

    Parameters
    ----------
    summary_data : dict
        Pre-computed stats dict, e.g.::

            {
                "total_spend_inr": 45230.50,
                "total_spend_usd": 320.00,
                "top_merchants": [{"merchant": "Swiggy", "total": 3200.0}],
                "anomaly_count": 3,
                "total_transactions": 87,
                "category_breakdown": {"Food": 23, "Shopping": 15},
            }

    Returns
    -------
    dict
        ``{"narrative": str, "risk_level": "low"|"medium"|"high"}``
        Falls back to ``{"narrative": "Unable to generate narrative.",
        "risk_level": "medium"}`` on repeated failure.
    """
    _FALLBACK = {"narrative": "Unable to generate narrative.", "risk_level": "medium"}

    prompt = f"""You are a financial analyst generating a spending report.
Given this transaction summary data:
{json.dumps(summary_data, indent=2)}

Generate a JSON object with exactly these fields:
- "narrative": A 2-3 sentence spending summary. Mention top spending \
categories, any anomalies detected, and overall financial health.
- "risk_level": One of "low", "medium", or "high" based on:
  high   = anomaly_count > 5 or any single merchant > 30% of spend
  medium = anomaly_count 2-5 or irregular spending patterns
  low    = anomaly_count <= 1 and normal spending patterns

Return ONLY valid JSON. No markdown, no explanation, no extra text.

Example:
{{
  "narrative": "Spending was concentrated in Food and Transport categories...",
  "risk_level": "low"
}}
"""

    for attempt in range(3):
        _last_exc: Exception = Exception()  # keeps exc alive past the except block
        try:
            response = _get_client().models.generate_content(
                model=_MODEL, contents=prompt
            )
            raw = _strip_markdown_fences(response.text)
            parsed = json.loads(raw)

            if not isinstance(parsed, dict):
                raise ValueError(f"Expected a JSON object, got {type(parsed).__name__}")
            if "narrative" not in parsed or "risk_level" not in parsed:
                raise ValueError(
                    "Response missing required keys: 'narrative' or 'risk_level'"
                )

            # Normalise risk_level to one of the three allowed values
            if parsed["risk_level"] not in {"low", "medium", "high"}:
                parsed["risk_level"] = "medium"

            logger.info(
                "generate_narrative: success on attempt %d (risk_level=%s).",
                attempt + 1,
                parsed["risk_level"],
            )
            return {"narrative": str(parsed["narrative"]), "risk_level": parsed["risk_level"]}

        except json.JSONDecodeError as exc:
            _last_exc = exc
            logger.warning(
                "generate_narrative attempt %d: malformed JSON — %s",
                attempt + 1,
                exc,
            )
        except Exception as exc:  # noqa: BLE001
            _last_exc = exc
            logger.warning(
                "generate_narrative attempt %d failed: %s",
                attempt + 1,
                exc,
            )

        if attempt < 2:
            sleep_s = (
                _parse_retry_delay(_last_exc)
                if "429" in str(_last_exc) or "RESOURCE_EXHAUSTED" in str(_last_exc)
                else 2 ** attempt
            )
            logger.info("Retrying generate_narrative in %.0fs…", sleep_s)
            time.sleep(sleep_s)

    logger.error("generate_narrative: all 3 attempts failed. Returning fallback.")
    return _FALLBACK
