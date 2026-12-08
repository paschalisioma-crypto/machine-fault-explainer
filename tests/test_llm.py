import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import llm  # noqa: E402


class FakeModels:
    def __init__(self, behaviour):
        self.behaviour, self.calls = behaviour, []

    def generate_content(self, model, contents, config):
        self.calls.append(model)
        outcome = self.behaviour.get(model, "404")
        if outcome == "404":
            raise RuntimeError("404 NOT_FOUND. This model is no longer available to new users")
        if outcome == "badkey":
            raise RuntimeError("400 INVALID_ARGUMENT. API key not valid. API_KEY_INVALID")
        return type("R", (), {"text": outcome})()


@pytest.fixture
def fake(monkeypatch):
    from google import genai

    holder = {}

    def make(behaviour):
        models = FakeModels(behaviour)
        monkeypatch.setattr(genai, "Client", lambda api_key: type("C", (), {"models": models})())
        monkeypatch.setattr(llm, "_working_model", None)
        monkeypatch.delenv("GEMINI_MODEL", raising=False)
        holder["models"] = models
        return models

    return make


def test_skips_retired_models_and_remembers_working_one(fake):
    models = fake({"gemini-3.6-flash": '{"ok": 1}'})
    assert llm.gemini_json("sys", ["hi"], api_key="k") == {"ok": 1}
    assert models.calls[-1] == "gemini-3.6-flash"
    assert llm.active_model() == "gemini-3.6-flash"
    models.calls.clear()
    llm.gemini_json("sys", ["hi"], api_key="k")
    assert models.calls == ["gemini-3.6-flash"]  # goes straight to the remembered model


def test_bad_key_stops_immediately_with_short_message(fake):
    models = fake({m: "badkey" for m in llm.CANDIDATE_MODELS})
    with pytest.raises(llm.LLMUnavailable, match="API key not valid"):
        llm.gemini_json("sys", ["hi"], api_key="k")
    assert len(models.calls) == 1


def test_all_models_retired(fake):
    fake({})
    with pytest.raises(llm.LLMUnavailable, match="NOT_FOUND"):
        llm.gemini_json("sys", ["hi"], api_key="k")


def test_non_json_reply(fake):
    fake({"gemini-flash-latest": "not json"})
    with pytest.raises(llm.LLMUnavailable, match="JSON"):
        llm.gemini_json("sys", ["hi"], api_key="k")
