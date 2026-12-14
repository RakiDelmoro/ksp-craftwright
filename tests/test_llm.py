"""Tests for :mod:`craftwright.llm`: a fake opener stands in for the network."""

from __future__ import annotations

import io
import json
import socket
import urllib.error
import urllib.request
from typing import Any

import pytest

from craftwright.llm import Client, LlmError, Model, Provider, ToolCall, ToolTurn, list_models, validate

PPQ = Provider(base_url="https://api.ppq.ai/v1", model="deepseek/deepseek-v4.1-flash", api_key="sk-test")
LOCAL = Provider(base_url="http://127.0.0.1:11434/v1", model="qwen2.5:7b")
SYSTEM = "You are the mission designer."
MESSAGES = [{"role": "user", "content": "Reach a 100 km orbit."}]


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
        self.bodies: list[dict[str, Any] | None] = []
        self.timeouts: list[float] = []

    def __call__(self, request: urllib.request.Request, timeout: float | None = None) -> Any:
        self.requests.append(request)
        self.timeouts.append(timeout if timeout is not None else -1.0)
        self.bodies.append(json.loads(request.data.decode("utf-8")) if request.data is not None else None)
        if not self.steps:
            raise AssertionError("the client made more requests than the test scripted")
        step = self.steps.pop(0)
        if isinstance(step, BaseException):
            raise step
        return step


def ok(payload: Any) -> FakeResponse:
    return FakeResponse(200, json.dumps(payload))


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


# -- list_models ------------------------------------------------------------

MODELS = {
    "object": "list",
    "data": [
        {
            "id": "deepseek/deepseek-v4.1-flash", "type": "chat", "name": "DeepSeek V4.1 Flash", "popular": True,
            "context_length": 1048576,
            "supported_parameters": ["tools", "tool_choice", "max_tokens", "temperature"],
            "pricing": {"input_per_1M_tokens": 0.3165, "output_per_1M_tokens": 1.266},
        },
        {"id": "z/unknown", "type": "chat", "supported_parameters": None,
         "pricing": {"input_per_1M_tokens": -1, "output_per_1M_tokens": -1}},
        {"id": "a/no-tools", "type": "chat", "name": "No Tools", "supported_parameters": ["max_tokens"]},
        {"id": "b/no-choice", "type": "chat", "name": "No Choice", "supported_parameters": ["tools", "max_tokens"]},
        {"id": "c/no-limit", "type": "chat", "name": "No Limit", "supported_parameters": ["tools", "tool_choice"]},
        {"id": "d/other-limit", "type": "chat", "name": "Other Limit",
         "supported_parameters": ["tools", "tool_choice", "max_completion_tokens"]},
        {"id": "img/painter", "type": "image", "name": "Painter"},
    ],
}


def test_list_models_says_which_models_can_be_driven() -> None:
    opener = FakeOpener(ok(MODELS))
    models = list_models("https://api.ppq.ai/v1/", opener=opener)

    (request,) = opener.requests
    assert request.full_url == "https://api.ppq.ai/v1/models"
    assert request.get_method() == "GET" and request.data is None
    assert header(request, "Authorization") is None  # the list needs no key
    assert opener.timeouts == [30.0]
    # Popular first, then by name; an image model is not a chat model.
    assert [m.id for m in models] == [
        "deepseek/deepseek-v4.1-flash", "b/no-choice", "c/no-limit", "a/no-tools", "d/other-limit", "z/unknown",
    ]
    assert models[0] == Model(
        id="deepseek/deepseek-v4.1-flash", name="DeepSeek V4.1 Flash", popular=True, context=1048576,
        input_price=0.3165, output_price=1.266, usable=True,
    )
    by_id = {m.id: m for m in models}
    assert (by_id["z/unknown"].usable, by_id["z/unknown"].reason) == (False, "tool support unknown")
    assert by_id["z/unknown"].name == "z/unknown"  # a model without a name is shown by its id
    assert by_id["z/unknown"].input_price is None and by_id["z/unknown"].context == 0  # -1: the price varies
    assert [by_id[i].reason for i in ("a/no-tools", "b/no-choice", "c/no-limit")] == [
        "no tool calling", "no tool_choice", "no token limit",
    ]
    assert by_id["d/other-limit"].usable  # max_completion_tokens is a token limit too


def test_list_models_reports_what_the_server_said() -> None:
    with pytest.raises(LlmError) as caught:
        list_models("https://api.ppq.ai/v1", opener=FakeOpener(FakeResponse(503, "the gateway is down")))
    assert "GET https://api.ppq.ai/v1/models failed with HTTP 503" in str(caught.value)
    assert "the gateway is down" in str(caught.value)

    with pytest.raises(LlmError, match="no 'data' list"):
        list_models("https://api.ppq.ai/v1", opener=FakeOpener(ok({"object": "list"})))
    with pytest.raises(LlmError, match="entry without an id"):
        list_models("https://api.ppq.ai/v1", opener=FakeOpener(ok({"data": [{"name": "nameless"}]})))


def test_list_models_refuses_a_url_that_is_not_http() -> None:
    opener = FakeOpener()
    with pytest.raises(LlmError, match="only http"):
        list_models("file:///etc/passwd", opener=opener)
    assert opener.requests == []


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
WIRE_TOOLS = [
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


def message(message: dict[str, Any]) -> FakeResponse:
    return ok({"id": "cmpl-1", "choices": [{"index": 0, "message": message}]})


def call(call_id: str, name: str, arguments: Any) -> dict[str, Any]:
    return {"id": call_id, "type": "function", "function": {"name": name, "arguments": arguments}}


def test_request_shape() -> None:
    opener = FakeOpener(message({"role": "assistant", "content": "Thinking."}))
    turn = Client(PPQ, opener=opener).complete_tools(SYSTEM, MESSAGES, TOOLS, max_tokens=512, temperature=0.0)

    assert turn == ToolTurn(text="Thinking.", calls=(), message={"role": "assistant", "content": "Thinking."})
    assert opener.requests[0].full_url == "https://api.ppq.ai/v1/chat/completions"
    assert opener.requests[0].get_method() == "POST"
    assert header(opener.requests[0], "Authorization") == "Bearer sk-test"
    assert opener.timeouts == [120.0]
    assert opener.bodies == [
        {
            "model": "deepseek/deepseek-v4.1-flash",
            "messages": [
                {"role": "system", "content": SYSTEM},
                {"role": "user", "content": "Reach a 100 km orbit."},
            ],
            "max_tokens": 512,
            "temperature": 0.0,
            "tools": WIRE_TOOLS,
            "tool_choice": "auto",
        }
    ]


def test_without_a_key_no_authorization_is_sent() -> None:
    opener = FakeOpener(message({"role": "assistant", "content": "ok"}))
    Client(LOCAL, opener=opener).complete_tools(SYSTEM, MESSAGES, TOOLS)
    assert header(opener.requests[0], "Authorization") is None


def test_one_call() -> None:
    reply = {
        "role": "assistant",
        "content": None,
        "tool_calls": [call("call_1", "add_part", '{"part": "lv-909", "stack": 1}')],
    }
    opener = FakeOpener(message(reply))

    turn = Client(PPQ, opener=opener).complete_tools(SYSTEM, MESSAGES, TOOLS)

    assert turn.text == ""
    assert turn.calls == (ToolCall(id="call_1", name="add_part", arguments={"part": "lv-909", "stack": 1}),)
    assert turn.message == reply


def test_several_calls_with_text() -> None:
    reply = {
        "role": "assistant",
        "content": [{"type": "text", "text": "Two "}, {"type": "text", "text": "steps."}],
        "tool_calls": [call("call_1", "add_part", '{"part": "lv-909"}'), call("call_2", "check_delta_v", "{}")],
    }
    opener = FakeOpener(message(reply))

    turn = Client(PPQ, opener=opener).complete_tools(SYSTEM, MESSAGES, TOOLS)

    assert turn.text == "Two steps."
    assert turn.calls == (
        ToolCall(id="call_1", name="add_part", arguments={"part": "lv-909"}),
        ToolCall(id="call_2", name="check_delta_v", arguments={}),
    )
    assert turn.message == reply


def test_a_text_only_turn_has_no_calls() -> None:
    opener = FakeOpener(message({"role": "assistant", "content": "No tool needed."}))
    assert Client(PPQ, opener=opener).complete_tools(SYSTEM, MESSAGES, TOOLS).calls == ()


def test_an_empty_turn_is_not_an_error() -> None:
    opener = FakeOpener(message({"role": "assistant", "content": None}))
    turn = Client(PPQ, opener=opener).complete_tools(SYSTEM, MESSAGES, TOOLS)
    assert turn.text == "" and turn.calls == ()


def test_unknown_content_blocks_are_ignored() -> None:
    opener = FakeOpener(
        message(
            {
                "role": "assistant",
                "content": [{"type": "image_url", "image_url": {"url": "data:,"}}, {"type": "text", "text": "ok"}],
                "tool_calls": [call("call_1", "check_delta_v", "{}")],
            }
        )
    )
    turn = Client(PPQ, opener=opener).complete_tools(SYSTEM, MESSAGES, TOOLS)
    assert turn.text == "ok" and len(turn.calls) == 1


def test_tools_are_omitted_when_the_list_is_empty() -> None:
    opener = FakeOpener(message({"role": "assistant", "content": "ok"}))
    Client(PPQ, opener=opener).complete_tools(SYSTEM, MESSAGES, [])
    assert "tools" not in opener.bodies[0] and "tool_choice" not in opener.bodies[0]


def test_tool_results_and_the_next_request_round_trip() -> None:
    reply = {
        "role": "assistant",
        "content": None,
        "tool_calls": [call("call_1", "add_part", '{"part": "lv-909"}'), call("call_2", "check_delta_v", "{}")],
    }
    opener = FakeOpener(message(reply), message({"role": "assistant", "content": "done"}))
    client = Client(PPQ, opener=opener)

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
        reply,
        *results,
    ]


@pytest.mark.parametrize(
    "reply",
    [
        {"role": "assistant", "content": None},  # an empty turn
        {"role": "assistant"},  # no content at all
        {"role": "assistant", "content": ["Two ", {"type": "text", "text": "steps."}]},  # a bare string among blocks
        {"role": "assistant", "content": {"type": "text", "text": "Thinking."}},  # a single block
    ],
)
def test_an_answer_can_always_be_sent_back(reply: dict[str, Any]) -> None:
    opener = FakeOpener(message(reply), message({"role": "assistant", "content": "done"}))
    client = Client(PPQ, opener=opener)

    turn = client.complete_tools(SYSTEM, MESSAGES, TOOLS)
    client.complete_tools(SYSTEM, [*MESSAGES, turn.message], TOOLS)  # the agent's next request

    assert opener.bodies[1]["messages"][2] == {"role": "assistant", "content": turn.text}


def test_tool_results_for_a_turn_without_calls_is_empty() -> None:
    turn = ToolTurn(text="nothing to do", calls=(), message={"role": "assistant", "content": "nothing to do"})
    assert Client(PPQ).tool_results(turn, []) == []


def test_tool_results_encode_any_json_serialisable_value() -> None:
    turn = ToolTurn(
        text="",
        calls=tuple(ToolCall(id=f"c{n}", name="t", arguments={}) for n in range(5)),
        message={"role": "assistant", "content": None},
    )
    results = Client(PPQ).tool_results(turn, [None, "plain", 1.5, [1, "two"], {1: "int key"}])
    assert [m["content"] for m in results] == ["null", '"plain"', "1.5", '[1, "two"]', '{"1": "int key"}']


def test_tool_results_must_answer_every_call() -> None:
    turn = ToolTurn(text="", calls=(ToolCall(id="c1", name="t", arguments={}),), message={})
    with pytest.raises(LlmError, match="tool results"):
        Client(PPQ).tool_results(turn, [])


def test_tool_arguments_that_are_not_json() -> None:
    opener = FakeOpener(
        message({"role": "assistant", "content": None, "tool_calls": [call("call_1", "add_part", '{"part": "lv-909"')]})
    )
    turn = Client(PPQ, opener=opener).complete_tools(SYSTEM, MESSAGES, TOOLS)

    assert turn.calls[0].arguments == {}
    assert "add_part" in turn.calls[0].problem and '{"part": "lv-909"' in turn.calls[0].problem


def test_tool_arguments_that_are_not_an_object() -> None:
    opener = FakeOpener(
        message({"role": "assistant", "content": None, "tool_calls": [call("call_1", "add_part", '["lv-909"]')]})
    )
    turn = Client(PPQ, opener=opener).complete_tools(SYSTEM, MESSAGES, TOOLS)

    assert turn.calls[0].arguments == {}
    assert "add_part" in turn.calls[0].problem and '["lv-909"]' in turn.calls[0].problem


def test_a_role_it_does_not_own_is_rejected_without_a_request() -> None:
    opener = FakeOpener()
    with pytest.raises(LlmError, match="role"):
        Client(PPQ, opener=opener).complete_tools(SYSTEM, [{"role": "system", "content": "x"}], TOOLS)
    assert opener.requests == []


def test_a_malformed_tool_definition_is_rejected_without_a_request() -> None:
    opener = FakeOpener()
    client = Client(PPQ, opener=opener)
    for tool in ({"description": "no name", "parameters": {}}, {"name": "x", "parameters": "not a schema"},
                 {"name": "x", "description": 5, "parameters": {}}):
        with pytest.raises(LlmError):
            client.complete_tools(SYSTEM, MESSAGES, [tool])
    assert opener.requests == []


# -- 400 fallbacks ----------------------------------------------------------


def test_fallback_to_max_completion_tokens() -> None:
    opener = FakeOpener(
        http_error(400, '{"error": {"message": "Unsupported parameter: \'max_tokens\' is not supported."}}'),
        message({"role": "assistant", "content": "done"}),
    )
    turn = Client(PPQ, opener=opener).complete_tools(SYSTEM, MESSAGES, TOOLS, max_tokens=99)

    assert turn.text == "done"
    first, second = opener.bodies
    assert first is not None and second is not None
    assert first["max_tokens"] == 99 and "max_completion_tokens" not in first
    assert second["max_completion_tokens"] == 99 and "max_tokens" not in second
    assert second["temperature"] == first["temperature"]
    assert second["tools"] == WIRE_TOOLS
    assert second["tool_choice"] == "auto"


def test_fallback_drops_temperature() -> None:
    opener = FakeOpener(
        http_error(400, '{"error": {"message": "temperature must be 1 for this model"}}'),
        message({"role": "assistant", "content": "done"}),
    )
    assert Client(PPQ, opener=opener).complete_tools(SYSTEM, MESSAGES, TOOLS).text == "done"

    first, second = opener.bodies
    assert first is not None and second is not None
    assert first["temperature"] == 0.2
    assert "temperature" not in second
    assert second["max_tokens"] == first["max_tokens"]


def test_a_tool_call_with_broken_arguments_is_reported_not_fatal() -> None:
    opener = FakeOpener(message({"role": "assistant", "content": None,
                                 "tool_calls": [call("c1", "part_info", '{"part":"HeatShield0')]}))
    turn = Client(PPQ, opener=opener).complete_tools(SYSTEM, MESSAGES, TOOLS)
    assert turn.calls[0].name == "part_info" and turn.calls[0].arguments == {}
    assert "not valid JSON" in turn.calls[0].problem and "HeatShield0" in turn.calls[0].problem


def test_require_tool_call_sends_required() -> None:
    opener = FakeOpener(message({"role": "assistant", "content": "done"}))
    Client(PPQ, opener=opener).complete_tools(SYSTEM, MESSAGES, TOOLS, require_tool_call=True)
    body = opener.bodies[0]
    assert body is not None and body["tool_choice"] == "required" and body["tools"] == WIRE_TOOLS


def test_a_provider_without_required_is_retried_with_auto() -> None:
    opener = FakeOpener(
        http_error(400, '{"error": {"message": "Unsupported value: tool_choice must be auto or none"}}'),
        message({"role": "assistant", "content": "done"}),
    )
    assert Client(PPQ, opener=opener).complete_tools(
        SYSTEM, MESSAGES, TOOLS, require_tool_call=True).text == "done"
    first, second = opener.bodies
    assert first is not None and first["tool_choice"] == "required"
    assert second is not None and second["tool_choice"] == "auto"


def test_fallbacks_are_applied_at_most_once_each() -> None:
    opener = FakeOpener(
        http_error(400, '{"error": {"message": "max_tokens is not supported"}}'),
        http_error(400, '{"error": {"message": "max_tokens is still not supported"}}'),
    )
    with pytest.raises(LlmError) as caught:
        Client(PPQ, opener=opener).complete_tools(SYSTEM, MESSAGES, TOOLS)

    assert len(opener.requests) == 2
    assert "400" in str(caught.value)
    assert "still not supported" in str(caught.value)


def test_400_without_a_known_hint_is_not_retried() -> None:
    opener = FakeOpener(http_error(400, '{"error": {"message": "model not found"}}'))
    with pytest.raises(LlmError, match="model not found"):
        Client(PPQ, opener=opener).complete_tools(SYSTEM, MESSAGES, TOOLS)
    assert len(opener.requests) == 1


# -- error paths ------------------------------------------------------------


def test_http_500_includes_status_and_body() -> None:
    opener = FakeOpener(FakeResponse(500, "upstream exploded at stage 3"))
    with pytest.raises(LlmError) as caught:
        Client(PPQ, opener=opener).complete_tools(SYSTEM, MESSAGES, TOOLS)

    text = str(caught.value)
    assert "500" in text
    assert "upstream exploded at stage 3" in text


def test_http_error_body_is_truncated_to_500_characters() -> None:
    body = "A" * 500 + "B" * 400
    opener = FakeOpener(FakeResponse(503, body))
    with pytest.raises(LlmError) as caught:
        Client(PPQ, opener=opener).complete_tools(SYSTEM, MESSAGES, TOOLS)

    text = str(caught.value)
    assert "A" * 500 in text
    assert "B" not in text


# -- Keeping the API key out of sight ---------------------------------------


def test_a_key_the_server_quotes_back_is_hidden() -> None:
    opener = FakeOpener(FakeResponse(401, '{"error": {"message": "Invalid API key: sk-secret1234567890abcdef"}}'))
    with pytest.raises(LlmError) as caught:
        Client(PPQ, opener=opener).complete_tools(SYSTEM, MESSAGES, TOOLS)

    text = str(caught.value)
    assert "sk-secret" not in text
    assert "[key hidden]" in text and "Invalid API key" in text


def test_a_key_that_straddles_the_cut_is_hidden_whole() -> None:
    body = "A" * 495 + " sk-secret1234567890abcdef"
    opener = FakeOpener(FakeResponse(503, body))
    with pytest.raises(LlmError) as caught:
        Client(PPQ, opener=opener).complete_tools(SYSTEM, MESSAGES, TOOLS)

    text = str(caught.value)
    assert "sk-secret" not in text and text.endswith("...")


def test_the_configured_key_is_hidden_whatever_its_shape() -> None:
    key = "0123456789abcdef0123456789abcdef"  # not shaped like sk-...
    opener = FakeOpener(FakeResponse(401, json.dumps({"error": {"message": f"key {key} is not valid"}})))
    client = Client(Provider(base_url="https://api.example.com/v1", model="m", api_key=key), opener=opener)
    with pytest.raises(LlmError) as caught:
        client.complete_tools(SYSTEM, MESSAGES, TOOLS)

    assert key not in str(caught.value) and "[key hidden]" in str(caught.value)


def test_a_provider_never_shows_its_key() -> None:
    assert PPQ.api_key == "sk-test"
    assert "sk-test" not in repr(PPQ) and "sk-test" not in str(PPQ)
    assert "sk-test" not in repr((PPQ, "x"))


def test_the_key_is_never_sent_in_clear_text() -> None:
    opener = FakeOpener()
    client = Client(Provider(base_url="http://api.example.com/v1", model="m", api_key="sk-test"), opener=opener)
    with pytest.raises(LlmError, match="clear text"):
        client.complete_tools(SYSTEM, MESSAGES, TOOLS)
    assert opener.requests == []


def test_a_local_endpoint_still_takes_a_key_over_http() -> None:
    opener = FakeOpener(message({"role": "assistant", "content": "ok"}))
    local = Provider(base_url="http://127.0.0.1:11434/v1", model="m", api_key="sk-local")
    assert Client(local, opener=opener).complete_tools(SYSTEM, MESSAGES, TOOLS).text == "ok"
    assert header(opener.requests[0], "Authorization") == "Bearer sk-local"


# -- transport failures -----------------------------------------------------


def test_malformed_json_response() -> None:
    opener = FakeOpener(FakeResponse(200, "<html>gateway timeout</html>"))
    with pytest.raises(LlmError) as caught:
        Client(PPQ, opener=opener).complete_tools(SYSTEM, MESSAGES, TOOLS)

    text = str(caught.value)
    assert "not valid JSON" in text
    assert "gateway timeout" in text


def test_missing_choices() -> None:
    opener = FakeOpener(ok({"id": "cmpl-1", "object": "chat.completion", "error": "no choices for you"}))
    with pytest.raises(LlmError) as caught:
        Client(PPQ, opener=opener).complete_tools(SYSTEM, MESSAGES, TOOLS)

    text = str(caught.value)
    assert "choices[0].message" in text
    assert "no choices for you" in text


def test_empty_choices_list() -> None:
    opener = FakeOpener(ok({"choices": []}))
    with pytest.raises(LlmError, match="choices"):
        Client(PPQ, opener=opener).complete_tools(SYSTEM, MESSAGES, TOOLS)


def test_a_tool_calls_field_that_is_not_a_list() -> None:
    opener = FakeOpener(message({"role": "assistant", "content": None, "tool_calls": {"id": "call_1"}}))
    with pytest.raises(LlmError, match="tool_calls field that is not a list"):
        Client(PPQ, opener=opener).complete_tools(SYSTEM, MESSAGES, TOOLS)


def test_connection_refused() -> None:
    opener = FakeOpener(urllib.error.URLError(ConnectionRefusedError(111, "Connection refused")))
    with pytest.raises(LlmError) as caught:
        Client(PPQ, opener=opener).complete_tools(SYSTEM, MESSAGES, TOOLS)

    assert "Connection refused" in str(caught.value)
    assert len(opener.requests) == 1


def test_dns_failure() -> None:
    opener = FakeOpener(urllib.error.URLError("Name or service not known"))
    with pytest.raises(LlmError, match="Name or service not known"):
        Client(PPQ, opener=opener).complete_tools(SYSTEM, MESSAGES, TOOLS)


def test_timeout() -> None:
    opener = FakeOpener(TimeoutError("timed out"))
    with pytest.raises(LlmError) as caught:
        Client(PPQ, opener=opener).complete_tools(SYSTEM, MESSAGES, TOOLS)
    assert "timed out" in str(caught.value).lower()


def test_socket_timeout_is_wrapped() -> None:
    opener = FakeOpener(socket.timeout("timed out"))
    with pytest.raises(LlmError):
        Client(PPQ, opener=opener).complete_tools(SYSTEM, MESSAGES, TOOLS)


def test_arbitrary_opener_failure_is_wrapped() -> None:
    opener = FakeOpener(OSError("broken pipe"))
    with pytest.raises(LlmError) as caught:
        Client(PPQ, opener=opener).complete_tools(SYSTEM, MESSAGES, TOOLS)
    assert "broken pipe" in str(caught.value)


def test_response_that_cannot_be_read_is_wrapped() -> None:
    class Exploding(FakeResponse):
        def read(self) -> bytes:
            raise OSError("connection reset by peer")

    opener = FakeOpener(Exploding(200, ""))
    with pytest.raises(LlmError, match="connection reset by peer"):
        Client(PPQ, opener=opener).complete_tools(SYSTEM, MESSAGES, TOOLS)


def test_non_http_url_is_refused_without_a_request() -> None:
    opener = FakeOpener()
    client = Client(Provider(base_url="file:///etc/passwd", model="m"), opener=opener)
    with pytest.raises(LlmError, match="only http"):
        client.complete_tools(SYSTEM, MESSAGES, TOOLS)
    assert opener.requests == []


# -- validate ---------------------------------------------------------------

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
    assert validate("ksp", {"const": "ksp"}) == []
    assert validate("ksp2", {"const": "ksp"})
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
