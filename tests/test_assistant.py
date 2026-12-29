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


# --- Fallback matching: whole words, not substrings ---
@pytest.fixture
def offline(monkeypatch):
    monkeypatch.setattr(assistant, "_owner_api_key", "")


@pytest.mark.parametrize("question", [
    "What is the capital of France?",      # "api" in "capital"
    "Who won the match, is it digital?",   # "git" in "digital"
    "Can you explain gravity?",            # "ai" in "explain"
    "What is the greatest ocean?",         # "great" is not thanks
])
def test_offline_chat_admits_it_cannot_answer(offline, question):
    assert "can't answer that one offline" in assistant.answer_learner_query(question, {})


@pytest.mark.parametrize("question,heading", [
    ("What is a REST API?", "RESTful APIs"),
    ("how do APIs work", "RESTful APIs"),
    ("explain git", "Git Version Control"),
    ("What is AI?", "Machine Learning"),
    ("thanks a lot", "very welcome"),
])
def test_offline_chat_still_answers_built_in_topics(offline, question, heading):
    assert heading in assistant.answer_learner_query(question, {})


@pytest.mark.parametrize("goal,role", [
    ("I want to build things people use", None),               # "ui" in "build"
    ("I want to answer phones", None),                         # "swe" in "answer"
    ("I would like to do web development", "Full Stack Developer"),
    ("I want to work in AI", "ML Engineer"),
    ("UI work sounds fun", "UX Designer"),
    ("wireframes and prototypes", "UX Designer"),
])
def test_goal_keywords_match_whole_words(offline, goal, role):
    assert assistant.parse_goal_to_role(goal)["role"] == role
