"""The Gemini layer and its deterministic fallback."""
import logging

import pytest
from google import genai

from backend.app import assistant


class FakeClient:
    """Stands in for google.genai.Client and records each call."""
    calls: list[tuple[str, str]] = []
    reply = "ok"

    def __init__(self, api_key, http_options=None):
        self.key = api_key
        self.models = self

    def generate_content(self, model, contents):
        FakeClient.calls.append((self.key, model))
        if isinstance(FakeClient.reply, Exception):
            raise FakeClient.reply
        return type("Response", (), {"text": FakeClient.reply})()


@pytest.fixture
def gemini(monkeypatch):
    FakeClient.calls, FakeClient.reply = [], "ok"
    monkeypatch.setattr(genai, "Client", FakeClient)
    monkeypatch.setattr(assistant, "_owner_api_key", "owner-key")
    return FakeClient


def test_visitor_key_is_used_for_that_request_only(gemini):
    assistant._ask_gemini("hi", "visitor-key")
    assistant._ask_gemini("hi")
    assert [key for key, _ in gemini.calls] == ["visitor-key", "owner-key"]


def test_no_key_means_no_call(gemini, monkeypatch):
    monkeypatch.setattr(assistant, "_owner_api_key", "")
    assert assistant._ask_gemini("hi") is None
    assert gemini.calls == []


def test_failed_call_falls_back_and_is_logged_without_the_key(gemini, caplog):
    gemini.reply = RuntimeError("404 model not found owner-key")
    with caplog.at_level(logging.WARNING):
        text = assistant.explain_node_trace({"target_role": "Data Scientist"}, "SQL")
    assert "SQL" in text
    assert assistant.GEMINI_MODEL in caplog.text and "owner-key" not in caplog.text


def test_goal_accepts_fenced_json_and_rejects_unknown_roles(gemini):
    gemini.reply = '```json\n{"role": "UX Designer", "confidence": 0.9}\n```'
    assert assistant.parse_goal_to_role("I like drawing screens")["role"] == "UX Designer"
    gemini.reply = '{"role": "Astronaut"}'
    assert assistant.parse_goal_to_role("I want to be a data analyst")["role"] == "Data Analyst"
