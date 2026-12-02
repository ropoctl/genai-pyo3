"""Decision models (System One / Jev and OpenAI Decisions via rust-sysone)."""

from __future__ import annotations

import asyncio
import json

import genai_pyo3 as g
import pytest

JEV_RESPONSE_OK = {
    "model": "jev-latest",
    "answers": {
        "urgent": {"type": "noul", "noul": 0.91},
        "q0": {
            "type": "choice",
            "choice": "billing",
            "confidence": 0.94,
            "probabilities": {"billing": 0.96, "support": 0.04},
        },
        "severity": {
            "type": "score",
            "score": 1.6,
            "confidence": 0.82,
            "probabilities": {"low": 0.1, "medium": 0.2, "high": 0.7},
            "legend": {"0": "low", "1": "medium", "2": "high"},
        },
    },
    "usage": {"input_tokens": 1_000_000, "output_tokens": 0},
}

OPENAI_DECISIONS_OK = {
    "model": "gpt-6-luna",
    "answers": [
        {"type": "predicate", "name": "urgent", "probability": 0.92},
        {
            "type": "choice",
            "name": "q0",
            "choice": "billing",
            "confidence": 0.93,
            "probabilities": [
                {"value": "billing", "probability": 0.95},
                {"value": "support", "probability": 0.05},
            ],
        },
        {
            "type": "score",
            "name": "severity",
            "score": 1.1,
            "confidence": 0.55,
            "probabilities": [
                {"value": 0, "label": "Cosmetic", "probability": 0.1},
                {"value": 1, "label": "Workaround", "probability": 0.7},
                {"value": 2, "label": "Blocked", "probability": 0.2},
            ],
        },
    ],
    "usage": {"input_tokens": 2_000_000, "output_tokens": 0},
}


def test_decision_adapter_kind_parsing_and_defaults():
    jev = g.DecisionAdapterKind("jev")
    openai = g.DecisionAdapterKind(" OpenAI ")

    assert jev.name == "jev"
    assert jev.default_endpoint == "https://api.typesafe.ai/v1/systemone"
    assert jev.default_model == "jev-latest"
    assert jev.default_key_env_name == "TYPESAFE_API_KEY"
    assert str(jev) == "jev"
    assert repr(jev) == 'DecisionAdapterKind("jev")'

    assert openai.name == "openai"
    assert openai.default_endpoint == "https://api.openai.com/v1/decisions"
    assert openai.default_model == "gpt-6-luna"
    assert openai.default_key_env_name == "OPENAI_API_KEY"

    assert g.DecisionAdapterKind.all() == [jev, openai]
    assert jev != openai
    assert hash(jev) == hash(g.DecisionAdapterKind("JEV"))

    with pytest.raises(ValueError, match="invalid decision adapter"):
        g.DecisionAdapterKind("anthropic")


def test_question_constructors_and_serialization():
    noul = g.DecisionQuestion.noul(
        "Is this urgent?",
        true_criteria="Customer is blocked",
        false_criteria="Routine inquiry",
    )
    assert noul.kind == "noul"
    assert noul.instructions == "Is this urgent?"
    assert noul.criteria == {
        "true": "Customer is blocked",
        "false": "Routine inquiry",
    }
    assert noul.to_dict() == {
        "type": "noul",
        "instructions": "Is this urgent?",
        "criteria": {
            "true": "Customer is blocked",
            "false": "Routine inquiry",
        },
    }

    choice = g.DecisionQuestion.choice(
        "Which team?",
        {"billing": "Invoices and charges", "support": "Technical help"},
    )
    assert choice.kind == "choice"
    assert choice.criteria["billing"] == "Invoices and charges"

    score = g.DecisionQuestion.score(
        "How severe?", levels=["Cosmetic", "Workaround", "Blocked"]
    )
    assert score.kind == "score"
    assert score.criteria == ["Cosmetic", "Workaround", "Blocked"]

    score_map = g.DecisionQuestion.score(
        "Band", criteria={"low": "Minor", "high": "Major"}
    )
    assert score_map.criteria == {"low": "Minor", "high": "Major"}

    with pytest.raises(ValueError, match="not both"):
        g.DecisionQuestion.score("x", levels=["a"], criteria=["a"])
    with pytest.raises(TypeError):
        g.DecisionQuestion.score("x", levels="abc")


def test_request_builder_lookup_and_validation():
    req = (
        g.DecisionRequest({"ticket": "double-billed"})
        .with_question("urgent", g.DecisionQuestion.noul("Is it urgent?"))
        .with_question(0, {"type": "choice", "instructions": "Route", "criteria": {"a": "A"}})
    )
    req.add_question(
        "severity",
        g.DecisionQuestion.score("Severity", levels=["low", "high"]),
    )

    assert len(req) == 3
    assert req.question_count() == 3
    assert req.state == {"ticket": "double-billed"}
    assert list(req.questions.keys()) == ["urgent", "q0", "severity"]
    assert req.question("urgent").kind == "noul"
    assert req.question(0).kind == "choice"
    assert req.question("q0").kind == "choice"
    assert req.question("missing") is None

    as_dict = req.to_dict()
    assert as_dict["state"] == {"ticket": "double-billed"}
    assert set(as_dict["questions"].keys()) == {"urgent", "q0", "severity"}

    with pytest.raises(TypeError):
        g.DecisionRequest("x", {True: g.DecisionQuestion.noul("q")})
    with pytest.raises(ValueError):
        g.DecisionRequest("x", {-1: g.DecisionQuestion.noul("q")})
    with pytest.raises(ValueError):
        g.DecisionRequest("x", {"q": {"type": "bogus", "instructions": "q"}})


def test_jev_async_and_sync(fake_provider):
    fake_provider.respond(body=json.dumps(JEV_RESPONSE_OK))

    client = (
        g.DecisionClient.builder()
        .adapter_kind("jev")
        .endpoint(fake_provider.base_url + "systemone")
        .api_key("ts-secret-key")
        .header("x-trace-id", "trace-123")
        .build()
    )
    assert client.adapter_kind == g.DecisionAdapterKind("jev")
    assert client.model == "jev-latest"
    assert "ts-secret-key" not in repr(client)

    req = (
        g.DecisionRequest({"text": "My card was charged twice."})
        .with_question("urgent", g.DecisionQuestion.noul("Is it urgent?"))
        .with_question(
            0,
            g.DecisionQuestion.choice(
                "Which team?",
                {"billing": "Charges and invoices", "support": "Bugs"},
            ),
        )
        .with_question(
            "severity",
            g.DecisionQuestion.score("How severe?", levels=["low", "medium", "high"]),
        )
    )

    async def run():
        return await client.adecide(req)

    res = asyncio.run(run())

    assert res.model == "jev-latest"
    assert len(res) == 3
    assert res.input_tokens == 1_000_000
    assert res.output_tokens == 0
    assert res.cost == pytest.approx(0.042)

    urgent = res.answer("urgent")
    assert isinstance(urgent, g.NoulAnswer)
    assert urgent.kind == "noul"
    assert urgent.noul == pytest.approx(0.91)
    assert urgent.probability == pytest.approx(0.91)

    team = res.answer(0)
    assert isinstance(team, g.ChoiceAnswer)
    assert team.choice == "billing"
    assert team.confidence == pytest.approx(0.94)
    assert team.probabilities["billing"] == pytest.approx(0.96)
    assert res.answer("q0").choice == "billing"

    severity = res.answer("severity")
    assert isinstance(severity, g.ScoreAnswer)
    assert severity.score == pytest.approx(1.6)
    assert severity.legend["2"] == "high"
    assert res.answer("absent") is None

    as_dict = res.to_dict()
    assert as_dict["answers"]["urgent"] == {"type": "noul", "noul": 0.91}
    assert as_dict["answers"]["q0"]["choice"] == "billing"

    wire = fake_provider.requests[0]
    headers = {k.lower(): v for k, v in wire["headers"].items()}
    assert wire["path"] == "/v1/systemone"
    assert headers.get("authorization") == "Bearer ts-secret-key"
    assert headers.get("x-trace-id") == "trace-123"
    assert wire["body"]["model"] == "jev-latest"
    assert wire["body"]["state"] == {"text": "My card was charged twice."}
    assert set(wire["body"]["questions"].keys()) == {"urgent", "q0", "severity"}

    # Blocking call with plain dict form
    sync_res = client.decide(
        {
            "state": "plain text state",
            "questions": {
                "urgent": {"type": "noul", "instructions": "Is it urgent?"}
            },
        }
    )
    assert sync_res.answer("urgent").noul == pytest.approx(0.91)
    assert fake_provider.requests[1]["body"]["state"] == "plain text state"


def test_openai_decisions_wire_format_and_response(fake_provider):
    fake_provider.respond(body=json.dumps(OPENAI_DECISIONS_OK))

    client = (
        g.DecisionClient.builder()
        .adapter_kind(g.DecisionAdapterKind("openai"))
        .endpoint(fake_provider.base_url + "decisions")
        .api_key("sk-openai-test")
        .default_headers({"x-org": "acme"})
        .build()
    )
    assert client.adapter_kind == g.DecisionAdapterKind("openai")
    assert client.model == "gpt-6-luna"

    req = (
        g.DecisionRequest("I was charged twice for my order.")
        .with_question("urgent", g.DecisionQuestion.noul("Is it urgent?"))
        .with_question(
            0,
            g.DecisionQuestion.choice(
                "Which team?",
                {"billing": "Billing queries", "support": "Tech support"},
            ),
        )
        .with_question(
            "severity",
            g.DecisionQuestion.score(
                "How severe?", levels=["Cosmetic", "Workaround", "Blocked"]
            ),
        )
    )

    async def run():
        return await client.adecide(req)

    res = asyncio.run(run())

    assert res.model == "gpt-6-luna"
    assert res.input_tokens == 2_000_000
    assert res.output_tokens == 0
    assert res.cost == pytest.approx(0.20)
    assert res.answer("urgent").probability == pytest.approx(0.92)
    assert res.answer(0).choice == "billing"
    assert res.answer("severity").score == pytest.approx(1.1)
    assert res.answer("severity").probabilities["Workaround"] == pytest.approx(0.7)

    wire = fake_provider.requests[0]
    headers = {k.lower(): v for k, v in wire["headers"].items()}
    assert wire["path"] == "/v1/decisions"
    assert headers.get("authorization") == "Bearer sk-openai-test"
    assert headers.get("x-org") == "acme"
    assert wire["body"]["model"] == "gpt-6-luna"
    assert wire["body"]["input"] == [
        {
            "role": "user",
            "content": [
                {"type": "input_text", "text": "I was charged twice for my order."}
            ],
        }
    ]
    questions = wire["body"]["questions"]
    assert questions[0] == {
        "type": "predicate",
        "name": "urgent",
        "instructions": "Is it urgent?",
    }
    assert questions[1]["type"] == "choice"
    assert questions[1]["name"] == "q0"
    assert questions[2]["type"] == "score"
    assert questions[2]["levels"] == [
        {"label": "Cosmetic"},
        {"label": "Workaround"},
        {"label": "Blocked"},
    ]


def test_openai_structured_state_uses_input_json(fake_provider):
    fake_provider.respond(body=json.dumps(OPENAI_DECISIONS_OK))
    client = (
        g.DecisionClient.builder()
        .adapter_kind("openai")
        .endpoint(fake_provider.base_url + "decisions")
        .api_key("sk-test")
        .build()
    )
    client.decide(
        g.DecisionRequest(
            {"amount": 42},
            {"urgent": g.DecisionQuestion.noul("Urgent?")},
        )
    )
    part = fake_provider.requests[0]["body"]["input"][0]["content"][0]
    assert part == {"type": "input_json", "data": {"amount": 42}}


def test_error_mapping(fake_provider, monkeypatch):
    monkeypatch.delenv("TYPESAFE_API_KEY", raising=False)
    unauthed = (
        g.DecisionClient.builder()
        .endpoint(fake_provider.base_url + "systemone")
        .build()
    )
    req = g.DecisionRequest("hi", {"q": g.DecisionQuestion.noul("ok?")})

    with pytest.raises(g.AuthError) as excinfo:
        unauthed.decide(req)
    assert excinfo.value.kind == "auth_not_present"
    assert excinfo.value.retryable is False

    authed = (
        g.DecisionClient.builder()
        .endpoint(fake_provider.base_url + "systemone")
        .api_key("ts-key")
        .build()
    )

    fake_provider.respond(status=400, body='{"error":"bad request"}')
    with pytest.raises(g.BadRequestError) as excinfo:
        authed.decide(req)
    assert excinfo.value.status == 400
    assert excinfo.value.retryable is False
    assert "bad request" in (excinfo.value.body or "")

    fake_provider.respond(status=429, body="rate limited")
    with pytest.raises(g.RateLimitError) as excinfo:
        authed.decide(req)
    assert excinfo.value.status == 429
    assert excinfo.value.retryable is True

    fake_provider.respond(status=503, body="unavailable")
    with pytest.raises(g.ServerError) as excinfo:
        authed.decide(req)
    assert excinfo.value.status == 503
    assert excinfo.value.retryable is True


def test_builder_validation_and_reusability(fake_provider):
    builder = (
        g.DecisionClient.builder()
        .adapter_kind("openai")
        .endpoint(fake_provider.base_url + "decisions")
        .model("custom-decider")
        .api_key("secret-value")
        .timeouts(connect_seconds=5.0, read_seconds=15.0, total_seconds=30.0)
        .gzip(False)
        .tcp_nodelay(True)
    )
    assert "secret-value" not in repr(builder)

    c1 = builder.build()
    c2 = builder.build()
    assert c1.model == "custom-decider"
    assert c2.endpoint == fake_provider.base_url + "decisions"

    with pytest.raises(g.ConfigError):
        g.DecisionClient.from_endpoint("not-a-valid-url")
    with pytest.raises(ValueError, match="invalid proxy scheme"):
        g.DecisionClient.builder().proxy("http://127.0.0.1:8080", scheme="socks5")
    with pytest.raises(ValueError, match="non-negative finite"):
        g.DecisionClient.builder().timeouts(connect_seconds=-1.0)
    with pytest.raises(ValueError, match="model name cannot be empty"):
        g.DecisionClient.builder().model("   ")


def test_sync_decide_rejects_running_event_loop(fake_provider):
    fake_provider.respond(body=json.dumps(JEV_RESPONSE_OK))
    client = (
        g.DecisionClient.builder()
        .endpoint(fake_provider.base_url + "systemone")
        .api_key("ts-key")
        .build()
    )
    req = g.DecisionRequest("hello", {"urgent": g.DecisionQuestion.noul("urgent?")})

    async def run():
        client.decide(req)

    with pytest.raises(RuntimeError, match="running async runtime"):
        asyncio.run(run())
