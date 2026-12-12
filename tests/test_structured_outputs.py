"""Structured-output wiring for Gemini and Groq, fully mocked - no network.
What matters: the schema reaches the provider call, strict mode is attempted
first on Groq, and an unsupported-strict rejection falls back to non-strict
rather than burning the provider chain."""
from unittest.mock import MagicMock, patch

import pytest

import app.llm_client as lc


@pytest.fixture(autouse=True)
def _fake_keys(monkeypatch):
    """These tests exercise config wiring, not key handling - but the key
    guard fires before the mocked provider constructor is reached. Without
    this the suite only passes on machines that happen to have keys in .env
    (which is exactly why CI, keyless by design, failed)."""
    monkeypatch.setattr(lc, "GEMINI_API_KEY", "test-key")
    monkeypatch.setattr(lc, "GROQ_API_KEY", "test-key")


def test_gemini_passes_schema_when_given():
    mock_client = MagicMock()
    mock_client.models.generate_content.return_value.text = '{"items": []}'
    with patch("google.genai.Client", return_value=mock_client):
        out = lc.call_gemini("prompt", "system", json_schema={"type": "object"})

    assert out == '{"items": []}'
    config = mock_client.models.generate_content.call_args.kwargs["config"]
    assert config.response_mime_type == "application/json"
    assert config.response_json_schema == {"type": "object"}


def test_gemini_omits_schema_when_not_given():
    mock_client = MagicMock()
    mock_client.models.generate_content.return_value.text = "freeform"
    with patch("google.genai.Client", return_value=mock_client):
        lc.call_gemini("prompt", "system")

    config = mock_client.models.generate_content.call_args.kwargs["config"]
    assert config.response_mime_type is None
    assert config.response_json_schema is None


def _groq_client_mock():
    client = MagicMock()
    resp = MagicMock()
    resp.choices[0].message.content = '{"items": []}'
    client.chat.completions.create.return_value = resp
    return client


def test_groq_strict_mode_attempted_first():
    lc._GROQ_STRICT_WORKS = None
    client = _groq_client_mock()
    with patch("groq.Groq", return_value=client):
        lc.call_groq("prompt", "system", json_schema={"type": "object"})

    fmt = client.chat.completions.create.call_args.kwargs["response_format"]
    assert fmt["type"] == "json_schema"
    assert fmt["json_schema"]["strict"] is True
    assert lc._GROQ_STRICT_WORKS is True


def test_groq_strict_rejection_falls_back_to_non_strict():
    lc._GROQ_STRICT_WORKS = None
    client = _groq_client_mock()

    def create(**kwargs):
        fmt = kwargs.get("response_format")
        if fmt and fmt["json_schema"].get("strict"):
            raise Exception("400 response_format json_schema strict not supported for model")
        resp = MagicMock()
        resp.choices[0].message.content = '{"items": []}'
        return resp

    client.chat.completions.create.side_effect = create
    with patch("groq.Groq", return_value=client):
        out = lc.call_groq("prompt", "system", json_schema={"type": "object"})

    assert out == '{"items": []}'
    assert lc._GROQ_STRICT_WORKS is False
    strictness = [c.kwargs["response_format"]["json_schema"]["strict"] for c in client.chat.completions.create.call_args_list]
    assert strictness == [True, False]


def test_groq_non_schema_errors_propagate():
    """Quota/network failures must NOT be swallowed into the non-strict
    fallback - the provider chain depends on them surfacing."""
    lc._GROQ_STRICT_WORKS = None
    client = _groq_client_mock()
    client.chat.completions.create.side_effect = Exception("429 rate limit exceeded")
    with patch("groq.Groq", return_value=client):
        try:
            lc.call_groq("prompt", "system", json_schema={"type": "object"})
            assert False, "should have raised"
        except Exception as e:
            assert "429" in str(e)


def test_call_llm_forwards_schema_to_providers():
    lc._GROQ_STRICT_WORKS = None
    client = _groq_client_mock()
    with patch("groq.Groq", return_value=client):
        out = lc.call_llm("prompt", "system", provider="groq", json_schema={"type": "object"})
    assert out == '{"items": []}'
    assert "response_format" in client.chat.completions.create.call_args.kwargs
