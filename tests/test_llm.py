"""Tests for :mod:`craftwright.llm`: a fake opener stands in for the network."""

from __future__ import annotations

import io
import json
import urllib.error
import urllib.request
from typing import Any

import pytest

from craftwright.llm import Client, LlmError, Provider, ToolCall, ToolTurn, validate

OPENAI = Provider(kind="openai", base_url="https://api.openai.com/v1", model="gpt-4o-mini", api_key="sk-test")
OLLAMA = Provider(kind="openai", base_url="http://localhost:11434/v1", model="qwen2.5:7b")
ANTHROPIC = Provider(
    kind="anthropic", base_url="https://api.anthropic.com", model="claude-sonnet-4-5", api_key="ant-test"
)
SYSTEM = "You are the mission designer."
MESSAGES = [{"role": "user", "content": "Reach a 100 km orbit."}]

SPEC_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["name", "payload"],
    "properties": {
        "name": {"type": "string", "minLength": 1},
        "payload": {
            "type": "object",
            "additionalProperties": False,
            "required": ["mass_t"],
            "properties": {
                "mass_t": {"type": "array", "items": {"type": "number", "minimum": 0}, "minItems": 1},
                "stages": {"type": "integer", "minimum": 1, "maximum": 9},
            },
        },
        "note": {"anyOf": [{"type": "string"}, {"type": "null"}]},
    },
}
SPEC = {"name": "Orbiter", "payload": {"mass_t": [1.5], "stages": 2}, "note": None}


class FakeResponse:
    """The parts of ``http.client.HTTPResponse`` the client touches."""

    def __init__(self, status: int, body: bytes | str, headers: dict[str, str] | None = None) -> None:
        self.status = status
        self.headers = headers or {"content-type": "application/json"}
        self._stream = io.BytesIO(body if isinstance(body, bytes) else body.encode("utf-8"))
        self.closed = False

    def read(self) -> bytes:
        return self._stream.read()

    def close(self) -> None:
        self.closed = True

    def __enter__(self) -> "FakeResponse":
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()


class FakeOpener:
    """Records every request and replays canned responses (or raises canned errors)."""

    def __init__(self, *steps: FakeResponse | BaseException) -> None:
        self.steps = list(steps)
        self.requests: list[urllib.request.Request] = []
        self.bodies: list[dict[str, Any]] = []
        self.timeouts: list[float] = []

    def __call__(self, request: urllib.request.Request, timeout: float | None = None) -> Any:
        self.requests.append(request)
        self.timeouts.append(timeout if timeout is not None else -1.0)
        self.bodies.append(json.loads(request.data.decode("utf-8")))
        if not self.steps:
            raise AssertionError("the client made more requests than the test scripted")
        step = self.steps.pop(0)
        if isinstance(step, BaseException):
            raise step
        return step


def ok(payload: Any) -> FakeResponse:
    return FakeResponse(200, json.dumps(payload))


def openai_answer(content: Any) -> FakeResponse:
    return ok({"id": "cmpl-1", "choices": [{"index": 0, "message": {"role": "assistant", "content": content}}]})


def anthropic_text(*texts: str) -> FakeResponse:
    return ok(
        {
            "id": "msg-1",
            "content": [{"type": "text", "text": text} for text in texts],
        }
    )


def anthropic_tool(payload: Any) -> FakeResponse:
    return ok(
        {
            "id": "msg-1",
            "content": [
                {"type": "text", "text": "Here you go."},
                {"type": "tool_use", "id": "toolu_1", "name": "emit", "input": payload},
            ],
        }
    )


def http_error(status: int, body: str) -> urllib.error.HTTPError:
    return urllib.error.HTTPError(
        url="https://example.invalid",
        code=status,
        msg="error",
        hdrs=None,  # type: ignore[arg-type]
        fp=io.BytesIO(body.encode("utf-8")),
    )


def header(request: urllib.request.Request, name: str) -> str | None:
    return request.get_header(name)


# -- Provider.from_env ------------------------------------------------------


def test_from_env_defaults_to_openai() -> None:
    provider = Provider.from_env({"CRAFTWRIGHT_LLM_MODEL": "gpt-4o", "OPENAI_API_KEY": "sk-env"})
    assert provider == Provider(
        kind="openai", base_url="https://api.openai.com/v1", model="gpt-4o", api_key="sk-env", timeout=120.0
    )


def test_from_env_anthropic_defaults() -> None:
    provider = Provider.from_env(
        {"CRAFTWRIGHT_LLM_PROVIDER": "anthropic", "CRAFTWRIGHT_LLM_MODEL": "claude", "ANTHROPIC_API_KEY": "ant"}
    )
    assert provider.kind == "anthropic"
    assert provider.base_url == "https://api.anthropic.com"
    assert provider.api_key == "ant"


def test_from_env_explicit_values_win_and_trailing_slash_is_stripped() -> None:
    provider = Provider.from_env(
        {
            "CRAFTWRIGHT_LLM_PROVIDER": "OpenAI",
            "CRAFTWRIGHT_LLM_BASE_URL": "http://localhost:11434/v1/",
            "CRAFTWRIGHT_LLM_MODEL": "qwen2.5:7b",
            "CRAFTWRIGHT_LLM_API_KEY": "explicit",
            "OPENAI_API_KEY": "sk-env",
        }
    )
    assert provider.kind == "openai"
    assert provider.base_url == "http://localhost:11434/v1"
    assert provider.api_key == "explicit"


def test_from_env_key_fallback_follows_kind() -> None:
    env = {"CRAFTWRIGHT_LLM_MODEL": "m", "OPENAI_API_KEY": "sk", "ANTHROPIC_API_KEY": "ant"}
    assert Provider.from_env(env).api_key == "sk"
    assert Provider.from_env({**env, "CRAFTWRIGHT_LLM_PROVIDER": "anthropic"}).api_key == "ant"


def test_from_env_without_model_names_the_variable() -> None:
    with pytest.raises(LlmError, match="CRAFTWRIGHT_LLM_MODEL"):
        Provider.from_env({"OPENAI_API_KEY": "sk"})


def test_from_env_rejects_unknown_kind() -> None:
    with pytest.raises(LlmError, match="CRAFTWRIGHT_LLM_PROVIDER"):
        Provider.from_env({"CRAFTWRIGHT_LLM_PROVIDER": "gemini", "CRAFTWRIGHT_LLM_MODEL": "m"})


def test_no_request_is_made_when_from_env_fails() -> None:
    opener = FakeOpener(openai_answer("never used"))

    with pytest.raises(LlmError, match="CRAFTWRIGHT_LLM_MODEL"):
        Client(Provider.from_env({}), opener=opener)
    with pytest.raises(LlmError, match="CRAFTWRIGHT_LLM_PROVIDER"):
        Client(Provider.from_env({"CRAFTWRIGHT_LLM_PROVIDER": "gemini", "CRAFTWRIGHT_LLM_MODEL": "m"}), opener=opener)
    assert opener.requests == []


# -- complete ---------------------------------------------------------------


def test_complete_openai_request_and_answer() -> None:
    opener = FakeOpener(openai_answer("Use a two-stage launcher."))
    client = Client(OPENAI, opener=opener)

    assert client.complete(SYSTEM, MESSAGES, max_tokens=256, temperature=0.1) == "Use a two-stage launcher."

    (request,) = opener.requests
    assert request.full_url == "https://api.openai.com/v1/chat/completions"
    assert request.get_method() == "POST"
    assert header(request, "Authorization") == "Bearer sk-test"
    assert opener.timeouts == [120.0]
    assert opener.bodies == [
        {
            "model": "gpt-4o-mini",
            "messages": [
                {"role": "system", "content": SYSTEM},
                {"role": "user", "content": "Reach a 100 km orbit."},
            ],
            "max_tokens": 256,
            "temperature": 0.1,
        }
    ]


def test_complete_openai_without_key_sends_no_authorization() -> None:
    opener = FakeOpener(openai_answer("ok"))
    Client(OLLAMA, opener=opener).complete(SYSTEM, MESSAGES)

    (request,) = opener.requests
    assert request.full_url == "http://localhost:11434/v1/chat/completions"
    assert header(request, "Authorization") is None


def test_complete_openai_joins_text_parts() -> None:
    opener = FakeOpener(openai_answer([{"type": "text", "text": "stage "}, {"type": "text", "text": "two"}]))
    assert Client(OPENAI, opener=opener).complete(SYSTEM, MESSAGES) == "stage two"


def test_complete_anthropic_request_and_answer() -> None:
    opener = FakeOpener(anthropic_text("First part. ", "Second part."))
    client = Client(ANTHROPIC, opener=opener)

    assert client.complete(SYSTEM, MESSAGES, max_tokens=300, temperature=0.0) == "First part. Second part."

    (request,) = opener.requests
    assert request.full_url == "https://api.anthropic.com/v1/messages"
    assert header(request, "X-api-key") == "ant-test"
    assert header(request, "Anthropic-version") == "2023-06-01"
    assert header(request, "Content-type") == "application/json"
    assert opener.bodies == [
        {
            "model": "claude-sonnet-4-5",
            "max_tokens": 300,
            "temperature": 0.0,
            "system": SYSTEM,
            "messages": [{"role": "user", "content": "Reach a 100 km orbit."}],
        }
    ]


def test_anthropic_merges_consecutive_turns_of_the_same_role() -> None:
    opener = FakeOpener(anthropic_text("ok"))
    Client(ANTHROPIC, opener=opener).complete(
        SYSTEM,
        [
            {"role": "user", "content": "one"},
            {"role": "user", "content": "two"},
            {"role": "assistant", "content": "three"},
        ],
    )
    assert opener.bodies[0]["messages"] == [
        {"role": "user", "content": "one\n\ntwo"},
        {"role": "assistant", "content": "three"},
    ]


# -- complete_json ----------------------------------------------------------


def test_complete_json_openai_sends_response_format_and_parses() -> None:
    opener = FakeOpener(openai_answer(json.dumps(SPEC)))
    client = Client(OPENAI, opener=opener)

    assert client.complete_json(SYSTEM, MESSAGES, SPEC_SCHEMA) == SPEC

    (body,) = opener.bodies
    assert body["response_format"] == {
        "type": "json_schema",
        "json_schema": {"name": "emit", "schema": SPEC_SCHEMA, "strict": True},
    }
    assert body["messages"][0] == {"role": "system", "content": SYSTEM}
    assert "tools" not in body and "tool_choice" not in body


def test_complete_json_openai_strips_a_code_fence() -> None:
    fenced = "```json\n" + json.dumps(SPEC) + "\n```"
    opener = FakeOpener(openai_answer(fenced))
    assert Client(OPENAI, opener=opener).complete_json(SYSTEM, MESSAGES, SPEC_SCHEMA) == SPEC


def test_complete_json_anthropic_sends_tool_and_reads_tool_input() -> None:
    opener = FakeOpener(anthropic_tool(SPEC))
    client = Client(ANTHROPIC, opener=opener)

    assert client.complete_json(SYSTEM, MESSAGES, SPEC_SCHEMA) == SPEC

    (body,) = opener.bodies
    assert body["tools"] == [
        {
            "name": "emit",
            "description": "Emit the answer. The tool input must satisfy the schema exactly.",
            "input_schema": SPEC_SCHEMA,
        }
    ]
    assert body["tool_choice"] == {"type": "tool", "name": "emit"}
    assert body["system"] == SYSTEM
    assert "response_format" not in body


def test_complete_json_repairs_once_after_a_schema_violation() -> None:
    bad = {"name": "Orbiter", "payload": {"mass_t": [1.5], "stages": 0}}
    opener = FakeOpener(openai_answer(json.dumps(bad)), openai_answer(json.dumps(SPEC)))
    client = Client(OPENAI, opener=opener)

    assert client.complete_json(SYSTEM, MESSAGES, SPEC_SCHEMA) == SPEC

    first, second = opener.bodies
    assert len(first["messages"]) == 2
    repair = second["messages"]
    assert repair[:2] == first["messages"]
    assert repair[2] == {"role": "assistant", "content": json.dumps(bad)}
    assert repair[3]["role"] == "user"
    assert "$.payload.stages" in repair[3]["content"]
    assert "-1" in repair[3]["content"] or "minimum" in repair[3]["content"]
    assert second["response_format"] == first["response_format"]


def test_complete_json_anthropic_repair_quotes_the_rejected_input() -> None:
    bad = {"name": "Orbiter", "payload": {"mass_t": [], "stages": 2}}
    opener = FakeOpener(anthropic_tool(bad), anthropic_tool(SPEC))
    client = Client(ANTHROPIC, opener=opener)

    assert client.complete_json(SYSTEM, MESSAGES, SPEC_SCHEMA) == SPEC

    second = opener.bodies[1]["messages"]
    assert second[1] == {"role": "assistant", "content": json.dumps(bad)}
    assert "$.payload.mass_t" in second[2]["content"]


def test_complete_json_raises_when_the_repair_is_still_invalid() -> None:
    bad = {"name": "", "payload": {"mass_t": [1.5], "stages": 0}}
    opener = FakeOpener(openai_answer(json.dumps(bad)), openai_answer(json.dumps(bad)))
    client = Client(OPENAI, opener=opener)

    with pytest.raises(LlmError) as caught:
        client.complete_json(SYSTEM, MESSAGES, SPEC_SCHEMA)

    message = str(caught.value)
    assert "$.name" in message and "$.payload.stages" in message
    assert len(opener.requests) == 2


def test_complete_json_repairs_an_answer_that_is_not_json() -> None:
    opener = FakeOpener(openai_answer("Sure! Here is the spec."), openai_answer(json.dumps(SPEC)))
    client = Client(OPENAI, opener=opener)
    assert client.complete_json(SYSTEM, MESSAGES, SPEC_SCHEMA) == SPEC
    assert len(opener.requests) == 2


# -- OpenAI 400 fallbacks ---------------------------------------------------


def test_fallback_to_max_completion_tokens() -> None:
    opener = FakeOpener(
        http_error(400, '{"error": {"message": "Unsupported parameter: \'max_tokens\' is not supported."}}'),
        openai_answer("done"),
    )
    assert Client(OPENAI, opener=opener).complete(SYSTEM, MESSAGES, max_tokens=99) == "done"

    first, second = opener.bodies
    assert first["max_tokens"] == 99 and "max_completion_tokens" not in first
    assert second["max_completion_tokens"] == 99 and "max_tokens" not in second
    assert second["temperature"] == first["temperature"]


def test_fallback_drops_temperature() -> None:
    opener = FakeOpener(
        http_error(400, '{"error": {"message": "temperature must be 1 for this model"}}'),
        openai_answer("done"),
    )
    assert Client(OPENAI, opener=opener).complete(SYSTEM, MESSAGES) == "done"

    first, second = opener.bodies
    assert first["temperature"] == 0.2
    assert "temperature" not in second
    assert second["max_tokens"] == first["max_tokens"]


def test_fallback_to_json_object_mode_appends_the_schema_to_the_system_prompt() -> None:
    opener = FakeOpener(
        http_error(400, '{"error": {"message": "response_format is not supported by this model"}}'),
        openai_answer(json.dumps(SPEC)),
    )
    client = Client(OPENAI, opener=opener)

    assert client.complete_json(SYSTEM, MESSAGES, SPEC_SCHEMA) == SPEC

    first, second = opener.bodies
    assert first["response_format"]["type"] == "json_schema"
    assert second["response_format"] == {"type": "json_object"}
    system = second["messages"][0]
    assert system["role"] == "system"
    assert system["content"].startswith(SYSTEM)
    assert json.dumps(SPEC_SCHEMA, indent=2) in system["content"]
    assert first["messages"][0]["content"] == SYSTEM


def test_fallbacks_are_applied_at_most_once_each() -> None:
    opener = FakeOpener(
        http_error(400, '{"error": {"message": "max_tokens is not supported"}}'),
        http_error(400, '{"error": {"message": "max_tokens is still not supported"}}'),
    )
    with pytest.raises(LlmError) as caught:
        Client(OPENAI, opener=opener).complete(SYSTEM, MESSAGES)

    assert len(opener.requests) == 2
    assert "400" in str(caught.value)
    assert "still not supported" in str(caught.value)


def test_fallback_tuning_carries_into_the_repair_request() -> None:
    bad = {"name": "Orbiter", "payload": {"mass_t": [1.5], "stages": 0}}
    opener = FakeOpener(
        http_error(400, '{"error": {"message": "response_format is not supported"}}'),
        openai_answer(json.dumps(bad)),
        openai_answer(json.dumps(SPEC)),
    )
    client = Client(OPENAI, opener=opener)

    assert client.complete_json(SYSTEM, MESSAGES, SPEC_SCHEMA) == SPEC
    assert opener.bodies[2]["response_format"] == {"type": "json_object"}


def test_400_without_a_known_hint_is_not_retried() -> None:
    opener = FakeOpener(http_error(400, '{"error": {"message": "model not found"}}'))
    with pytest.raises(LlmError, match="model not found"):
        Client(OPENAI, opener=opener).complete(SYSTEM, MESSAGES)
    assert len(opener.requests) == 1


# -- error paths ------------------------------------------------------------


def test_http_500_includes_status_and_body() -> None:
    opener = FakeOpener(FakeResponse(500, "upstream exploded at stage 3"))
    with pytest.raises(LlmError) as caught:
        Client(OPENAI, opener=opener).complete(SYSTEM, MESSAGES)

    message = str(caught.value)
    assert "500" in message
    assert "upstream exploded at stage 3" in message


def test_http_error_body_is_truncated_to_500_characters() -> None:
    body = "A" * 500 + "B" * 400
    opener = FakeOpener(FakeResponse(503, body))
    with pytest.raises(LlmError) as caught:
        Client(OPENAI, opener=opener).complete(SYSTEM, MESSAGES)

    message = str(caught.value)
    assert "A" * 500 in message
    assert "B" not in message


def test_anthropic_http_error_mentions_the_server_text() -> None:
    opener = FakeOpener(FakeResponse(429, "rate limit exceeded, slow down"))
    with pytest.raises(LlmError) as caught:
        Client(ANTHROPIC, opener=opener).complete(SYSTEM, MESSAGES)

    message = str(caught.value)
    assert "429" in message and "rate limit exceeded" in message
    assert len(opener.requests) == 1


def test_malformed_json_response() -> None:
    opener = FakeOpener(FakeResponse(200, "<html>gateway timeout</html>"))
    with pytest.raises(LlmError) as caught:
        Client(OPENAI, opener=opener).complete(SYSTEM, MESSAGES)

    message = str(caught.value)
    assert "not valid JSON" in message
    assert "gateway timeout" in message


def test_missing_choices() -> None:
    opener = FakeOpener(ok({"id": "cmpl-1", "object": "chat.completion", "error": "no choices for you"}))
    with pytest.raises(LlmError) as caught:
        Client(OPENAI, opener=opener).complete(SYSTEM, MESSAGES)

    message = str(caught.value)
    assert "choices[0].message.content" in message
    assert "no choices for you" in message


def test_empty_choices_list() -> None:
    opener = FakeOpener(ok({"choices": []}))
    with pytest.raises(LlmError, match="choices"):
        Client(OPENAI, opener=opener).complete(SYSTEM, MESSAGES)


def test_empty_content() -> None:
    opener = FakeOpener(openai_answer("   "))
    with pytest.raises(LlmError) as caught:
        Client(OPENAI, opener=opener).complete(SYSTEM, MESSAGES)
    assert "empty answer" in str(caught.value)


def test_anthropic_empty_text() -> None:
    opener = FakeOpener(ok({"content": [{"type": "text", "text": ""}]}))
    with pytest.raises(LlmError, match="empty answer"):
        Client(ANTHROPIC, opener=opener).complete(SYSTEM, MESSAGES)


def test_anthropic_missing_tool_use() -> None:
    opener = FakeOpener(anthropic_text("I would rather explain in prose."))
    with pytest.raises(LlmError) as caught:
        Client(ANTHROPIC, opener=opener).complete_json(SYSTEM, MESSAGES, SPEC_SCHEMA)

    message = str(caught.value)
    assert "tool_use" in message
    assert "explain in prose" in message


def test_anthropic_missing_content_list() -> None:
    opener = FakeOpener(ok({"id": "msg-1", "stop_reason": "end_turn"}))
    with pytest.raises(LlmError, match="content"):
        Client(ANTHROPIC, opener=opener).complete(SYSTEM, MESSAGES)


def test_connection_refused() -> None:
    opener = FakeOpener(urllib.error.URLError(ConnectionRefusedError(111, "Connection refused")))
    with pytest.raises(LlmError) as caught:
        Client(OPENAI, opener=opener).complete(SYSTEM, MESSAGES)

    assert "Connection refused" in str(caught.value)
    assert len(opener.requests) == 1


def test_dns_failure() -> None:
    opener = FakeOpener(urllib.error.URLError("Name or service not known"))
    with pytest.raises(LlmError, match="Name or service not known"):
        Client(OPENAI, opener=opener).complete(SYSTEM, MESSAGES)


def test_timeout() -> None:
    opener = FakeOpener(TimeoutError("timed out"))
    with pytest.raises(LlmError) as caught:
        Client(OPENAI, opener=opener).complete(SYSTEM, MESSAGES)
    assert "timed out" in str(caught.value).lower()


def test_socket_timeout_is_wrapped() -> None:
    import socket

    opener = FakeOpener(socket.timeout("timed out"))
    with pytest.raises(LlmError):
        Client(OPENAI, opener=opener).complete(SYSTEM, MESSAGES)


def test_arbitrary_opener_failure_is_wrapped() -> None:
    opener = FakeOpener(OSError("broken pipe"))
    with pytest.raises(LlmError) as caught:
        Client(OPENAI, opener=opener).complete(SYSTEM, MESSAGES)
    assert "broken pipe" in str(caught.value)


def test_response_that_cannot_be_read_is_wrapped() -> None:
    class Exploding(FakeResponse):
        def read(self) -> bytes:
            raise OSError("connection reset by peer")

    opener = FakeOpener(Exploding(200, ""))
    with pytest.raises(LlmError, match="connection reset by peer"):
        Client(OPENAI, opener=opener).complete(SYSTEM, MESSAGES)


def test_non_http_url_is_refused_without_a_request() -> None:
    opener = FakeOpener()
    client = Client(Provider(kind="openai", base_url="file:///etc/passwd", model="m"), opener=opener)
    with pytest.raises(LlmError, match="http"):
        client.complete(SYSTEM, MESSAGES)
    assert opener.requests == []


def test_unknown_provider_kind_is_rejected() -> None:
    with pytest.raises(LlmError, match="unknown provider kind"):
        Client(Provider(kind="gemini", base_url="https://example.com", model="m"))


def test_bad_role_is_rejected_without_a_request() -> None:
    opener = FakeOpener()
    with pytest.raises(LlmError, match="role"):
        Client(OPENAI, opener=opener).complete(SYSTEM, [{"role": "system", "content": "x"}])
    assert opener.requests == []


# -- validate ---------------------------------------------------------------


def test_validate_accepts_the_spec() -> None:
    assert validate(SPEC, SPEC_SCHEMA) == []


def test_validate_type_mismatch_reports_path_and_value() -> None:
    problems = validate({"name": 7, "payload": {"mass_t": [1.0], "stages": 2}}, SPEC_SCHEMA)
    assert len(problems) == 1
    assert problems[0].startswith("$.name:")
    assert "expected string" in problems[0]
    assert "7" in problems[0]


def test_validate_boolean_is_not_an_integer() -> None:
    problems = validate(True, {"type": "integer"})
    assert len(problems) == 1
    assert "expected integer, got boolean" in problems[0]


def test_validate_boolean_is_not_a_number() -> None:
    problems = validate(False, {"type": "number"})
    assert len(problems) == 1
    assert "expected number, got boolean" in problems[0]


def test_validate_integer_satisfies_number() -> None:
    assert validate(3, {"type": "number"}) == []


def test_validate_list_of_types() -> None:
    schema = {"type": ["string", "null"]}
    assert validate("x", schema) == []
    assert validate(None, schema) == []
    assert validate(1, schema)


def test_validate_none_needs_a_nullable_schema() -> None:
    assert validate(None, {"type": "null"}) == []
    assert validate(None, {"type": ["object", "null"]}) == []
    assert validate(None, {"type": "object"})
    assert validate(None, {"type": "string"})
    assert validate(None, {})


def test_validate_required() -> None:
    problems = validate({"payload": {"mass_t": [1.0]}}, SPEC_SCHEMA)
    assert any(problem.startswith("$.name:") and "required" in problem for problem in problems)


def test_validate_additional_properties_false() -> None:
    instance = dict(SPEC, extra=1)
    problems = validate(instance, SPEC_SCHEMA)
    assert problems == ["$.extra: unexpected property"]


def test_validate_additional_properties_schema() -> None:
    schema = {"type": "object", "additionalProperties": {"type": "integer"}}
    assert validate({"a": 1}, schema) == []
    assert validate({"a": "x"}, schema) == ["$.a: expected integer, got string (\"x\")"]


def test_validate_nested_path_uses_dots_and_indexes() -> None:
    instance = {"name": "n", "payload": {"mass_t": [1.0, -2.0, "heavy"]}}
    problems = validate(instance, SPEC_SCHEMA)
    assert problems == [
        "$.payload.mass_t[1]: -2.0 is below the minimum 0",
        '$.payload.mass_t[2]: expected number, got string ("heavy")',
    ]


def test_validate_enum() -> None:
    schema = {"type": "string", "enum": ["orbital", "suborbital"]}
    assert validate("orbital", schema) == []
    problems = validate("deep", schema)
    assert len(problems) == 1 and "not one of" in problems[0]


def test_validate_enum_does_not_confuse_one_and_true() -> None:
    assert validate(True, {"enum": [1]})
    assert validate(1, {"enum": [True]})
    assert validate(1, {"enum": [1]}) == []


def test_validate_const() -> None:
    schema = {"const": "ksp"}
    assert validate("ksp", schema) == []
    assert validate("ksp2", schema)
    assert validate({"a": [1, 2]}, {"const": {"a": [1, 2]}}) == []
    assert validate({"a": [1, 2]}, {"const": {"a": [1, 3]}})


def test_validate_minimum_and_maximum() -> None:
    schema = {"type": "number", "minimum": 0, "maximum": 10}
    assert validate(0, schema) == []
    assert validate(10, schema) == []
    assert validate(-0.5, schema) == ["$: -0.5 is below the minimum 0"]
    assert validate(10.5, schema) == ["$: 10.5 is above the maximum 10"]


def test_validate_min_and_max_length() -> None:
    schema = {"type": "string", "minLength": 2, "maxLength": 4}
    assert validate("ab", schema) == []
    assert validate("abcd", schema) == []
    assert validate("a", schema)
    assert validate("abcde", schema)


def test_validate_items_and_item_counts() -> None:
    schema = {"type": "array", "items": {"type": "integer"}, "minItems": 1, "maxItems": 2}
    assert validate([1, 2], schema) == []
    assert validate([], schema)
    assert validate([1, 2, 3], schema)
    assert validate([1, "two"], schema) == ['$[1]: expected integer, got string ("two")']


def test_validate_any_of() -> None:
    schema = {"anyOf": [{"type": "string", "minLength": 1}, {"type": "integer", "minimum": 1}]}
    assert validate("x", schema) == []
    assert validate(5, schema) == []
    problems = validate(0, schema)
    assert len(problems) == 1 and "any allowed schema" in problems[0]


def test_validate_any_of_nested_with_object() -> None:
    schema = {
        "anyOf": [
            {"type": "object", "required": ["a"], "properties": {"a": {"type": "string"}}},
            {"type": "object", "required": ["b"], "properties": {"b": {"type": "number"}}},
        ]
    }
    assert validate({"a": "x"}, schema) == []
    assert validate({"b": 1.5}, schema) == []
    assert validate({"c": 1}, schema)


def test_validate_ignores_unknown_keywords() -> None:
    schema = {
        "type": "string",
        "title": "Name",
        "description": "anything",
        "pattern": "^[a-z]+$",
        "format": "uri",
        "$defs": {"unused": {"type": "integer"}},
        "default": "x",
    }
    assert validate("NOT-lowercase", schema) == []


def test_validate_reports_an_unknown_declared_type() -> None:
    problems = validate(1, {"type": "int"})
    assert len(problems) == 1 and "unknown type" in problems[0]


def test_validate_reports_a_malformed_schema_type() -> None:
    problems = validate(1, {"type": 3})
    assert len(problems) == 1 and "'type'" in problems[0]


def test_validate_quotes_awkward_property_names() -> None:
    schema = {"type": "object", "properties": {"a b": {"type": "integer"}, "2x": {"type": "integer"}}}
    problems = validate({"a b": "x", "2x": "y"}, schema)
    assert problems == [
        '$["a b"]: expected integer, got string ("x")',
        '$["2x"]: expected integer, got string ("y")',
    ]


# -- complete_tools / tool_results ------------------------------------------

TOOLS: list[dict[str, Any]] = [
    {
        "name": "add_part",
        "description": "Add a part to the rocket.",
        "parameters": {
            "type": "object",
            "required": ["part"],
            "properties": {"part": {"type": "string"}, "stack": {"type": "integer"}},
        },
    },
    {
        "name": "check_delta_v",
        "description": "Estimate the delta-v of the current design.",
        "parameters": {"type": "object", "properties": {}},
    },
]
OPENAI_WIRE_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": tool["name"],
            "description": tool["description"],
            "parameters": tool["parameters"],
        },
    }
    for tool in TOOLS
]
ANTHROPIC_WIRE_TOOLS = [
    {"name": tool["name"], "description": tool["description"], "input_schema": tool["parameters"]}
    for tool in TOOLS
]


def openai_message(message: dict[str, Any]) -> FakeResponse:
    return ok({"id": "cmpl-1", "choices": [{"index": 0, "message": message}]})


def openai_call(call_id: str, name: str, arguments: Any) -> dict[str, Any]:
    return {"id": call_id, "type": "function", "function": {"name": name, "arguments": arguments}}


def anthropic_blocks(*blocks: Any) -> FakeResponse:
    return ok({"id": "msg-1", "content": list(blocks)})


def tool_use(call_id: str, name: str, arguments: Any) -> dict[str, Any]:
    return {"type": "tool_use", "id": call_id, "name": name, "input": arguments}


def test_complete_tools_openai_request_shape() -> None:
    opener = FakeOpener(openai_message({"role": "assistant", "content": "Thinking."}))
    turn = Client(OPENAI, opener=opener).complete_tools(SYSTEM, MESSAGES, TOOLS, max_tokens=512, temperature=0.0)

    assert turn == ToolTurn(text="Thinking.", calls=(), message={"role": "assistant", "content": "Thinking."})
    assert opener.requests[0].full_url == "https://api.openai.com/v1/chat/completions"
    assert opener.bodies == [
        {
            "model": "gpt-4o-mini",
            "messages": [
                {"role": "system", "content": SYSTEM},
                {"role": "user", "content": "Reach a 100 km orbit."},
            ],
            "max_tokens": 512,
            "temperature": 0.0,
            "tools": OPENAI_WIRE_TOOLS,
            "tool_choice": "auto",
        }
    ]


def test_complete_tools_anthropic_request_shape() -> None:
    opener = FakeOpener(anthropic_blocks({"type": "text", "text": "Thinking."}))
    turn = Client(ANTHROPIC, opener=opener).complete_tools(SYSTEM, MESSAGES, TOOLS, max_tokens=512, temperature=0.0)

    assert turn == ToolTurn(
        text="Thinking.",
        calls=(),
        message={"role": "assistant", "content": [{"type": "text", "text": "Thinking."}]},
    )
    assert opener.requests[0].full_url == "https://api.anthropic.com/v1/messages"
    assert opener.bodies == [
        {
            "model": "claude-sonnet-4-5",
            "max_tokens": 512,
            "temperature": 0.0,
            "system": SYSTEM,
            "messages": [{"role": "user", "content": "Reach a 100 km orbit."}],
            "tools": ANTHROPIC_WIRE_TOOLS,
            "tool_choice": {"type": "auto"},
        }
    ]


def test_complete_tools_openai_one_call() -> None:
    message = {
        "role": "assistant",
        "content": None,
        "tool_calls": [openai_call("call_1", "add_part", '{"part": "lv-909", "stack": 1}')],
    }
    opener = FakeOpener(openai_message(message))

    turn = Client(OPENAI, opener=opener).complete_tools(SYSTEM, MESSAGES, TOOLS)

    assert turn.text == ""
    assert turn.calls == (ToolCall(id="call_1", name="add_part", arguments={"part": "lv-909", "stack": 1}),)
    assert turn.message == message


def test_complete_tools_openai_several_calls_with_text() -> None:
    message = {
        "role": "assistant",
        "content": [{"type": "text", "text": "Two "}, {"type": "text", "text": "steps."}],
        "tool_calls": [
            openai_call("call_1", "add_part", '{"part": "lv-909"}'),
            openai_call("call_2", "check_delta_v", "{}"),
        ],
    }
    opener = FakeOpener(openai_message(message))

    turn = Client(OPENAI, opener=opener).complete_tools(SYSTEM, MESSAGES, TOOLS)

    assert turn.text == "Two steps."
    assert turn.calls == (
        ToolCall(id="call_1", name="add_part", arguments={"part": "lv-909"}),
        ToolCall(id="call_2", name="check_delta_v", arguments={}),
    )
    assert turn.message == message


def test_complete_tools_anthropic_one_call() -> None:
    block = tool_use("toolu_1", "add_part", {"part": "lv-909", "stack": 1})
    opener = FakeOpener(anthropic_blocks(block))

    turn = Client(ANTHROPIC, opener=opener).complete_tools(SYSTEM, MESSAGES, TOOLS)

    assert turn.text == ""
    assert turn.calls == (ToolCall(id="toolu_1", name="add_part", arguments={"part": "lv-909", "stack": 1}),)
    assert turn.message == {"role": "assistant", "content": [block]}


def test_complete_tools_anthropic_several_calls_with_text() -> None:
    blocks = [
        {"type": "text", "text": "Two steps. "},
        tool_use("toolu_1", "add_part", {"part": "lv-909"}),
        tool_use("toolu_2", "check_delta_v", {}),
    ]
    opener = FakeOpener(anthropic_blocks(*blocks))

    turn = Client(ANTHROPIC, opener=opener).complete_tools(SYSTEM, MESSAGES, TOOLS)

    assert turn.text == "Two steps. "
    assert turn.calls == (
        ToolCall(id="toolu_1", name="add_part", arguments={"part": "lv-909"}),
        ToolCall(id="toolu_2", name="check_delta_v", arguments={}),
    )
    assert turn.message == {"role": "assistant", "content": blocks}


def test_complete_tools_text_only_turn_has_no_calls() -> None:
    opener = FakeOpener(openai_message({"role": "assistant", "content": "No tool needed."}))
    assert Client(OPENAI, opener=opener).complete_tools(SYSTEM, MESSAGES, TOOLS).calls == ()

    opener = FakeOpener(anthropic_blocks({"type": "text", "text": "No tool needed."}))
    assert Client(ANTHROPIC, opener=opener).complete_tools(SYSTEM, MESSAGES, TOOLS).calls == ()


def test_complete_tools_empty_turn_is_not_an_error() -> None:
    opener = FakeOpener(openai_message({"role": "assistant", "content": None}))
    turn = Client(OPENAI, opener=opener).complete_tools(SYSTEM, MESSAGES, TOOLS)
    assert turn.text == "" and turn.calls == ()

    opener = FakeOpener(anthropic_blocks())
    turn = Client(ANTHROPIC, opener=opener).complete_tools(SYSTEM, MESSAGES, TOOLS)
    assert turn.text == "" and turn.calls == ()
    assert turn.message == {"role": "assistant", "content": []}


def test_complete_tools_ignores_unknown_content_blocks() -> None:
    opener = FakeOpener(
        openai_message(
            {
                "role": "assistant",
                "content": [{"type": "image_url", "image_url": {"url": "data:,"}}, {"type": "text", "text": "ok"}],
                "tool_calls": [openai_call("call_1", "check_delta_v", "{}")],
            }
        )
    )
    turn = Client(OPENAI, opener=opener).complete_tools(SYSTEM, MESSAGES, TOOLS)
    assert turn.text == "ok" and len(turn.calls) == 1

    opener = FakeOpener(
        anthropic_blocks(
            {"type": "thinking", "thinking": "hmm"},
            tool_use("toolu_1", "check_delta_v", {}),
            "not even a block",
        )
    )
    turn = Client(ANTHROPIC, opener=opener).complete_tools(SYSTEM, MESSAGES, TOOLS)
    assert turn.text == "" and turn.calls == (ToolCall(id="toolu_1", name="check_delta_v", arguments={}),)


def test_complete_tools_omits_tools_when_the_list_is_empty() -> None:
    opener = FakeOpener(openai_message({"role": "assistant", "content": "ok"}))
    Client(OPENAI, opener=opener).complete_tools(SYSTEM, MESSAGES, [])
    assert "tools" not in opener.bodies[0] and "tool_choice" not in opener.bodies[0]

    opener = FakeOpener(anthropic_blocks({"type": "text", "text": "ok"}))
    Client(ANTHROPIC, opener=opener).complete_tools(SYSTEM, MESSAGES, [])
    assert "tools" not in opener.bodies[0] and "tool_choice" not in opener.bodies[0]


def test_openai_tool_results_and_the_next_request_round_trip() -> None:
    message = {
        "role": "assistant",
        "content": None,
        "tool_calls": [
            openai_call("call_1", "add_part", '{"part": "lv-909"}'),
            openai_call("call_2", "check_delta_v", "{}"),
        ],
    }
    opener = FakeOpener(openai_message(message), openai_message({"role": "assistant", "content": "done"}))
    client = Client(OPENAI, opener=opener)

    turn = client.complete_tools(SYSTEM, MESSAGES, TOOLS)
    results = client.tool_results(turn, [{"ok": True}, {"delta_v": 3200}])
    assert results == [
        {"role": "tool", "tool_call_id": "call_1", "content": '{"ok": true}'},
        {"role": "tool", "tool_call_id": "call_2", "content": '{"delta_v": 3200}'},
    ]

    client.complete_tools(SYSTEM, [*MESSAGES, turn.message, *results], TOOLS)
    assert opener.bodies[1]["messages"] == [
        {"role": "system", "content": SYSTEM},
        *MESSAGES,
        message,
        *results,
    ]


def test_anthropic_tool_results_and_the_next_request_round_trip() -> None:
    blocks = [tool_use("toolu_1", "add_part", {"part": "lv-909"}), tool_use("toolu_2", "check_delta_v", {})]
    opener = FakeOpener(anthropic_blocks(*blocks), anthropic_blocks({"type": "text", "text": "done"}))
    client = Client(ANTHROPIC, opener=opener)

    turn = client.complete_tools(SYSTEM, MESSAGES, TOOLS)
    results = client.tool_results(turn, [{"ok": True}, {"delta_v": 3200}])
    assert results == [
        {
            "role": "user",
            "content": [
                {"type": "tool_result", "tool_use_id": "toolu_1", "content": '{"ok": true}'},
                {"type": "tool_result", "tool_use_id": "toolu_2", "content": '{"delta_v": 3200}'},
            ],
        }
    ]

    client.complete_tools(SYSTEM, [*MESSAGES, turn.message, *results], TOOLS)
    assert opener.bodies[1]["messages"] == [
        *MESSAGES,
        {"role": "assistant", "content": blocks},
        *results,
    ]


def test_tool_results_for_a_turn_without_calls_is_empty() -> None:
    turn = ToolTurn(text="nothing to do", calls=(), message={"role": "assistant", "content": "nothing to do"})
    assert Client(OPENAI).tool_results(turn, []) == []
    assert Client(ANTHROPIC).tool_results(turn, []) == []


def test_tool_results_encode_any_json_serialisable_value() -> None:
    turn = ToolTurn(
        text="",
        calls=(
            ToolCall(id="c1", name="t", arguments={}),
            ToolCall(id="c2", name="t", arguments={}),
            ToolCall(id="c3", name="t", arguments={}),
            ToolCall(id="c4", name="t", arguments={}),
            ToolCall(id="c5", name="t", arguments={}),
        ),
        message={"role": "assistant", "content": None},
    )
    results = Client(OPENAI).tool_results(turn, [None, "plain", 1.5, [1, "two"], {1: "int key"}])
    assert [message["content"] for message in results] == ["null", '"plain"', "1.5", '[1, "two"]', '{"1": "int key"}']


def test_tool_results_must_answer_every_call() -> None:
    turn = ToolTurn(text="", calls=(ToolCall(id="c1", name="t", arguments={}),), message={})
    with pytest.raises(LlmError, match="tool results"):
        Client(OPENAI).tool_results(turn, [])


def test_openai_tool_arguments_that_are_not_json() -> None:
    opener = FakeOpener(
        openai_message(
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [openai_call("call_1", "add_part", '{"part": "lv-909"')],
            }
        )
    )
    with pytest.raises(LlmError) as caught:
        Client(OPENAI, opener=opener).complete_tools(SYSTEM, MESSAGES, TOOLS)

    message = str(caught.value)
    assert "add_part" in message
    assert '{"part": "lv-909"' in message


def test_openai_tool_arguments_that_are_not_an_object() -> None:
    opener = FakeOpener(
        openai_message(
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [openai_call("call_1", "add_part", '["lv-909"]')],
            }
        )
    )
    with pytest.raises(LlmError) as caught:
        Client(OPENAI, opener=opener).complete_tools(SYSTEM, MESSAGES, TOOLS)

    message = str(caught.value)
    assert "add_part" in message
    assert '["lv-909"]' in message


def test_anthropic_tool_input_that_is_not_an_object() -> None:
    opener = FakeOpener(anthropic_blocks({"type": "tool_use", "id": "toolu_1", "name": "add_part", "input": ["lv-909"]}))
    with pytest.raises(LlmError) as caught:
        Client(ANTHROPIC, opener=opener).complete_tools(SYSTEM, MESSAGES, TOOLS)

    message = str(caught.value)
    assert "add_part" in message
    assert '["lv-909"]' in message


def test_tool_request_falls_back_to_max_completion_tokens() -> None:
    opener = FakeOpener(
        http_error(400, '{"error": {"message": "Unsupported parameter: \'max_tokens\' is not supported."}}'),
        openai_message({"role": "assistant", "content": "done"}),
    )
    turn = Client(OPENAI, opener=opener).complete_tools(SYSTEM, MESSAGES, TOOLS, max_tokens=99)

    assert turn.text == "done"
    first, second = opener.bodies
    assert first["max_tokens"] == 99 and "max_completion_tokens" not in first
    assert second["max_completion_tokens"] == 99 and "max_tokens" not in second
    assert second["tools"] == OPENAI_WIRE_TOOLS
    assert second["tool_choice"] == "auto"
    assert "response_format" not in second


def test_tool_request_400_without_a_known_hint_is_not_retried() -> None:
    opener = FakeOpener(http_error(400, '{"error": {"message": "model not found"}}'))
    with pytest.raises(LlmError, match="model not found"):
        Client(OPENAI, opener=opener).complete_tools(SYSTEM, MESSAGES, TOOLS)
    assert len(opener.requests) == 1


def test_complete_tools_rejects_a_role_it_does_not_own() -> None:
    opener = FakeOpener()
    with pytest.raises(LlmError, match="role"):
        Client(OPENAI, opener=opener).complete_tools(SYSTEM, [{"role": "system", "content": "x"}], TOOLS)
    assert opener.requests == []
