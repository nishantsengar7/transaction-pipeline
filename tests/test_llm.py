"""
tests/test_llm.py
-----------------
Unit tests for app.utils.llm — classify_transactions() and generate_narrative().

All Gemini API calls are mocked with unittest.mock so these tests run fully
offline without any API key.

SDK note: llm.py now uses the new `google.genai` SDK (v2+).
  The call path is:  client.models.generate_content(model=..., contents=...)
  So tests mock `app.utils.llm.client.models.generate_content`.

Run:
    pytest tests/test_llm.py -v
"""

import json
from unittest.mock import MagicMock, patch

import pytest

from app.utils.llm import classify_transactions, generate_narrative

# ── Helpers ───────────────────────────────────────────────────────────────────

def _make_response(text: str) -> MagicMock:
    """Build a fake Gemini response object with a .text attribute."""
    mock = MagicMock()
    mock.text = text
    return mock


def _make_transactions(n: int = 3) -> list[dict]:
    """Return n minimal transaction dicts."""
    merchants = ["Swiggy", "IRCTC", "Netflix", "Amazon", "Zomato"]
    return [
        {
            "index": i,
            "merchant": merchants[i % len(merchants)],
            "amount": float(100 * (i + 1)),
            "currency": "INR",
        }
        for i in range(n)
    ]


# ── classify_transactions tests ───────────────────────────────────────────────

class TestClassifyTransactions:
    """Tests for classify_transactions()."""

    # ── Test 1: successful classification ─────────────────────────────────────
    @patch("app.utils.llm.client")
    def test_successful_classification(self, mock_client):
        """Happy path: valid JSON array returned on first attempt."""
        mock_client.models.generate_content.return_value = _make_response(
            '["Food", "Transport", "Shopping"]'
        )

        result = classify_transactions(_make_transactions(3))

        assert result == ["Food", "Transport", "Shopping"]
        mock_client.models.generate_content.assert_called_once()

    # ── Test 2: malformed JSON retries and falls back ─────────────────────────
    @patch("app.utils.llm.time.sleep", return_value=None)  # skip actual delay
    @patch("app.utils.llm.client")
    def test_malformed_json_returns_fallback(self, mock_client, mock_sleep):
        """
        If all 3 attempts return invalid JSON, classify_transactions() returns
        ["Other"] * n instead of raising.
        """
        mock_client.models.generate_content.return_value = _make_response(
            "invalid json {{{{"
        )

        result = classify_transactions(_make_transactions(3))

        assert result == ["Other", "Other", "Other"]
        # Must have tried 3 times
        assert mock_client.models.generate_content.call_count == 3

    # ── Test 3: wrong-length response falls back ───────────────────────────────
    @patch("app.utils.llm.time.sleep", return_value=None)
    @patch("app.utils.llm.client")
    def test_wrong_length_response_returns_fallback(self, mock_client, mock_sleep):
        """
        A valid JSON array with the wrong length is treated as a failed attempt;
        after all retries the function falls back to ["Other"] * n.
        """
        # Returns only 1 element but input has 3 transactions
        mock_client.models.generate_content.return_value = _make_response('["Food"]')

        result = classify_transactions(_make_transactions(3))

        assert result == ["Other", "Other", "Other"]
        assert mock_client.models.generate_content.call_count == 3

    # ── Extra: empty input returns empty list ──────────────────────────────────
    @patch("app.utils.llm.client")
    def test_empty_input_returns_empty_list(self, mock_client):
        """No API call should be made for an empty input list."""
        result = classify_transactions([])

        assert result == []
        mock_client.models.generate_content.assert_not_called()

    # ── Extra: markdown-fenced JSON is handled correctly ──────────────────────
    @patch("app.utils.llm.client")
    def test_markdown_fenced_json_is_parsed(self, mock_client):
        """Gemini sometimes wraps output in ```json ... ``` — should be stripped."""
        mock_client.models.generate_content.return_value = _make_response(
            '```json\n["Food", "Transport", "Shopping"]\n```'
        )

        result = classify_transactions(_make_transactions(3))

        assert result == ["Food", "Transport", "Shopping"]


# ── generate_narrative tests ──────────────────────────────────────────────────

class TestGenerateNarrative:
    """Tests for generate_narrative()."""

    _SUMMARY = {
        "total_spend_inr": 45230.50,
        "total_spend_usd": 320.00,
        "top_merchants": [{"merchant": "Swiggy", "total": 3200.0}],
        "anomaly_count": 2,
        "total_transactions": 87,
        "category_breakdown": {"Food": 23, "Shopping": 15},
    }

    # ── Test 4: successful narrative ──────────────────────────────────────────
    @patch("app.utils.llm.client")
    def test_successful_narrative(self, mock_client):
        """
        A valid JSON response from Gemini should be parsed and returned with
        both 'narrative' and 'risk_level' keys present.
        """
        payload = json.dumps(
            {
                "narrative": "Spending was concentrated in Food and Transport categories.",
                "risk_level": "medium",
            }
        )
        mock_client.models.generate_content.return_value = _make_response(payload)

        result = generate_narrative(self._SUMMARY)

        assert "narrative" in result
        assert "risk_level" in result
        assert result["risk_level"] in {"low", "medium", "high"}
        assert len(result["narrative"]) > 0
        mock_client.models.generate_content.assert_called_once()

    # ── Test 5: narrative failure returns default ─────────────────────────────
    @patch("app.utils.llm.time.sleep", return_value=None)
    @patch("app.utils.llm.client")
    def test_narrative_failure_returns_default(self, mock_client, mock_sleep):
        """
        If Gemini raises on every attempt, generate_narrative() must return the
        safe default dict — never raise.
        """
        mock_client.models.generate_content.side_effect = Exception("API quota exceeded")

        result = generate_narrative(self._SUMMARY)

        assert result == {
            "narrative": "Unable to generate narrative.",
            "risk_level": "medium",
        }
        assert mock_client.models.generate_content.call_count == 3

    # ── Extra: malformed JSON narrative falls back ─────────────────────────────
    @patch("app.utils.llm.time.sleep", return_value=None)
    @patch("app.utils.llm.client")
    def test_malformed_json_narrative_falls_back(self, mock_client, mock_sleep):
        """Malformed JSON on all attempts triggers the fallback default."""
        mock_client.models.generate_content.return_value = _make_response(
            "not json at all"
        )

        result = generate_narrative(self._SUMMARY)

        assert result == {
            "narrative": "Unable to generate narrative.",
            "risk_level": "medium",
        }

    # ── Extra: markdown-fenced narrative is parsed ─────────────────────────────
    @patch("app.utils.llm.client")
    def test_markdown_fenced_narrative_is_parsed(self, mock_client):
        """Gemini wrapping narrative in ``` fences should still be parsed."""
        payload = (
            "```json\n"
            '{"narrative": "All good.", "risk_level": "low"}'
            "\n```"
        )
        mock_client.models.generate_content.return_value = _make_response(payload)

        result = generate_narrative(self._SUMMARY)

        assert result["narrative"] == "All good."
        assert result["risk_level"] == "low"
