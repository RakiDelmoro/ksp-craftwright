"""LLM client: one narrow interface over the OpenAI-compatible chat API that PPQ serves.

The module speaks plain HTTP with :mod:`urllib.request`; it makes no network call at
import time and sends nothing anywhere except the ``base_url`` the caller configured. An API
key goes out only over ``https://``, or to ``localhost``, and never appears in an error message.
"""

from __future__ import annotations

import json
import math
import re
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

__all__ = ["Client", "LlmError", "Model", "Provider", "ToolCall", "ToolTurn", "list_models", "validate"]

_ERROR_BODY_LIMIT = 500
_LOOPBACK = ("localhost", "127.0.0.1", "::1")
_KEY = re.compile(r"sk-[A-Za-z0-9_-]{8,}")  # what an API key looks like, to keep it out of messages


class LlmError(RuntimeError):
    """Any failure to obtain a usable answer; the message says what failed and what the server said."""


@dataclass(frozen=True, slots=True)
class Provider:
    """Where and how to talk to a model."""

    base_url: str  # "https://api.ppq.ai/v1"
    model: str
    api_key: str = field(default="", repr=False)  # never shown
    timeout: float = 120.0


class _HttpStatus(Exception):
    """A non-2xx response, kept separate so the 400 fallbacks can inspect it."""

    def __init__(self, status: int, body: str) -> None:
        super().__init__(f"HTTP {status}")
        self.status = status
        self.body = body


@dataclass
class _Tuning:
    """Body adjustments applied after a 400; each one is applied at most once."""

    max_completion_tokens: bool = False
    drop_temperature: bool = False
    relax_tool_choice: bool = False


def _snippet(text: str, limit: int = _ERROR_BODY_LIMIT) -> str:
    """A short piece of server text for an error message, with anything shaped like an API key hidden.

    A provider that rejects a key may quote it back in the error body, and that body is shown on
    the page and in the console. The key is hidden before the text is cut, so a key that straddles
    the cut is hidden whole.
    """
    collapsed = _KEY.sub("[key hidden]", text.strip())
    if len(collapsed) > limit:
        collapsed = collapsed[:limit] + "..."
    return collapsed


def _plain(value: Any) -> Any:
    """Deep-convert mappings and sequences into the dict/list types :func:`json.dumps` accepts."""
    if isinstance(value, Mapping):
        return {str(key): _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    return value


def _content_text(content: Any) -> str:
    """Flatten an OpenAI ``message.content`` that is a string or a list of text parts."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for part in content:
            if isinstance(part, str):
                parts.append(part)
            elif isinstance(part, Mapping) and isinstance(part.get("text"), str):
                parts.append(part["text"])
        return "".join(parts)
    return ""


def _echoable_content(content: Any, *, calls: bool) -> Any:
    """An assistant ``content`` in a shape every OpenAI-compatible API takes back.

    The message a provider sends is appended to the conversation and sent again, so it has to be
    what :func:`_check_inputs` accepts. Text and lists of blocks go back as they came; a turn that
    only calls tools keeps ``null``; anything else (no content at all, a single block, a list that
    mixes blocks with bare strings) goes back as its text.
    """
    if isinstance(content, str):
        return content
    if isinstance(content, list) and all(isinstance(block, Mapping) for block in content):
        return content
    if content is None and calls:
        return None
    return _content_text(content)


def _read_error_body(exc: urllib.error.HTTPError) -> str:
    try:
        raw = exc.read()
    except Exception:
        return str(exc.reason)
    if isinstance(raw, bytes):
        return raw.decode("utf-8", "replace")
    return str(raw)


def _status_and_body(response: Any) -> tuple[int, str]:
    status = getattr(response, "status", None)
    if status is None:
        status = response.getcode()
    raw = response.read()
    text = raw.decode("utf-8", "replace") if isinstance(raw, bytes) else str(raw)
    return int(status), text


def _read_response(response: Any, url: str, timeout: float) -> tuple[int, str]:
    try:
        if hasattr(response, "__enter__"):
            with response as opened:
                return _status_and_body(opened)
        try:
            return _status_and_body(response)
        finally:
            close = getattr(response, "close", None)
            if callable(close):
                close()
    except TimeoutError as exc:
        raise LlmError(f"the request to {url} timed out after {timeout} s") from exc
    except Exception as exc:
        raise LlmError(f"reading the response from {url} failed: {exc}") from exc


def _request_json(
    url: str,
    headers: Mapping[str, str],
    payload: Mapping[str, Any] | None,
    timeout: float,
    opener: Callable[..., Any],
    hide: Callable[[str], str],
) -> dict[str, Any]:
    """One request and its JSON-object answer. ``payload`` None sends a GET, anything else a POST.

    Whatever goes wrong is an :class:`LlmError` (or :class:`_HttpStatus` for a non-2xx answer)
    that says what failed and what the server said, with ``hide`` applied to the server's text.
    """
    if urllib.parse.urlsplit(url).scheme not in ("http", "https"):
        raise LlmError(f"refusing to send a request to {url!r}: only http:// and https:// are supported")
    method = "GET" if payload is None else "POST"
    try:
        data = None if payload is None else json.dumps(payload, ensure_ascii=False).encode("utf-8")
    except (TypeError, ValueError) as exc:
        raise LlmError(f"the request body could not be encoded as JSON: {exc}") from exc
    request = urllib.request.Request(url, data=data, headers=dict(headers), method=method)
    try:
        response = opener(request, timeout=timeout)
    except urllib.error.HTTPError as exc:
        raise _HttpStatus(exc.code, hide(_read_error_body(exc))) from exc
    except urllib.error.URLError as exc:
        if isinstance(exc.reason, TimeoutError):
            raise LlmError(f"{method} {url} timed out after {timeout} s") from exc
        raise LlmError(f"{method} {url} failed: {exc.reason}") from exc
    except TimeoutError as exc:
        raise LlmError(f"{method} {url} timed out after {timeout} s") from exc
    except Exception as exc:
        raise LlmError(f"{method} {url} failed: {exc}") from exc
    status, text = _read_response(response, url, timeout)
    text = hide(text)  # from here on, nothing quoted from the server can carry the key
    if not 200 <= status < 300:
        raise _HttpStatus(status, text)
    try:
        parsed = json.loads(text)
    except ValueError as exc:
        raise LlmError(
            f"the response from {url} is not valid JSON ({exc}); server said: {_snippet(text)}"
        ) from exc
    if not isinstance(parsed, dict):
        raise LlmError(
            f"the response from {url} is not a JSON object; server said: {_snippet(text)}"
        )
    return parsed


@dataclass(frozen=True, slots=True)
class ToolCall:
    """One tool the model asked for in a :class:`ToolTurn`."""

    id: str  # the provider's id for this call; "" if the provider gave none
    name: str
    arguments: dict[str, Any]  # the parsed JSON object the model sent
    problem: str = ""  # why the arguments cannot be used, when they are not a JSON object


@dataclass(frozen=True, slots=True)
class ToolTurn:
    """One assistant turn that may contain tool calls instead of (or beside) text."""

    text: str  # the assistant's text in this turn; "" when it sent none
    calls: tuple[ToolCall, ...]  # empty when the model called no tool
    message: dict[str, Any]  # the assistant message to append to `messages` verbatim


class Client:
    """Sends chat requests to one :class:`Provider` and returns the model's tool-calling turns."""

    def __init__(
        self,
        provider: Provider,
        *,
        opener: Callable[..., Any] = urllib.request.urlopen,
    ) -> None:
        self.provider = provider
        self._opener = opener

    # -- public API ---------------------------------------------------------

    def complete_tools(
        self,
        system: str,
        messages: Sequence[Mapping[str, Any]],
        tools: Sequence[Mapping[str, Any]],
        *,
        max_tokens: int = 4096,
        temperature: float = 0.2,
        require_tool_call: bool = False,
    ) -> ToolTurn:
        """Return one assistant turn, which may hold text, tool calls, both or neither.

        ``require_tool_call`` asks the provider to refuse an answer with no tool call, so a loop
        that must keep going cannot stall on a plain-text reply. A provider that rejects
        ``tool_choice: required`` is retried once with ``auto``.
        """
        try:
            _check_inputs(system, messages)
            wire_tools = [_wire_tool(tool, index) for index, tool in enumerate(tools)]
            url = f"{self.provider.base_url.rstrip('/')}/chat/completions"
            tuning = _Tuning()
            while True:
                body = self._body(system, messages, max_tokens, temperature, tuning)
                _add_tools(body, wire_tools)
                if require_tool_call and wire_tools and not tuning.relax_tool_choice:
                    body["tool_choice"] = "required"
                try:
                    data = self._exchange(url, body)
                except _HttpStatus as exc:
                    if exc.status == 400 and _apply_fallbacks(exc.body, tuning):
                        continue
                    raise LlmError(
                        f"POST {url} failed with HTTP {exc.status}: {_snippet(exc.body)}"
                    ) from exc
                break
            return _tool_turn(data, url)
        except LlmError:
            raise
        except Exception as exc:  # no urllib/socket/json/KeyError/IndexError/TypeError escapes
            raise LlmError(f"the request failed: {exc!r}") from exc

    def tool_results(self, turn: ToolTurn, results: Sequence[Any]) -> list[dict[str, Any]]:
        """The messages that answer ``turn.calls``, one per call and in the same order.

        ``results`` are JSON-serialisable values (usually dicts); each is sent as JSON text.
        Works for a turn with zero calls (returns ``[]``).
        """
        try:
            answers = list(results)
            if len(answers) != len(turn.calls):
                raise LlmError(
                    f"got {len(answers)} tool results for {len(turn.calls)} tool calls"
                )
            encoded = [_dumps_result(result) for result in answers]
        except LlmError:
            raise
        except Exception as exc:
            raise LlmError(f"the tool results could not be built: {exc!r}") from exc
        return [
            {"role": "tool", "tool_call_id": call.id, "content": text}
            for call, text in zip(turn.calls, encoded)
        ]

    # -- transport ----------------------------------------------------------

    def _hide(self, text: str) -> str:
        """Server text with this provider's key taken out, whatever shape the key has."""
        key = self.provider.api_key
        return text.replace(key, "[key hidden]") if len(key) >= 8 else text

    def _exchange(self, url: str, payload: Mapping[str, Any]) -> dict[str, Any]:
        target = urllib.parse.urlsplit(url)
        if self.provider.api_key and target.scheme == "http" and target.hostname not in _LOOPBACK:
            raise LlmError(f"refusing to send the API key to {url!r} in clear text: use https://")
        headers = {"content-type": "application/json", "accept": "application/json"}
        if self.provider.api_key:
            headers["authorization"] = f"Bearer {self.provider.api_key}"
        return _request_json(url, headers, payload, self.provider.timeout, self._opener, self._hide)

    def _body(
        self,
        system: str,
        messages: Sequence[Mapping[str, Any]],
        max_tokens: int,
        temperature: float,
        tuning: _Tuning,
    ) -> dict[str, Any]:
        body: dict[str, Any] = {
            "model": self.provider.model,
            "messages": [{"role": "system", "content": system}, *_wire_messages(messages)],
            "max_tokens": max_tokens,
        }
        if tuning.max_completion_tokens:
            del body["max_tokens"]
            body["max_completion_tokens"] = max_tokens
        if not tuning.drop_temperature:
            body["temperature"] = temperature
        return body


@dataclass(frozen=True, slots=True)
class Model:
    """One chat model an OpenAI-compatible ``/models`` endpoint lists."""

    id: str
    name: str
    popular: bool
    context: int  # tokens; 0 when the endpoint does not say
    input_price: float | None  # USD per million tokens; None when it varies or is not given
    output_price: float | None
    usable: bool  # whether this client's tool calls can drive it
    reason: str = ""  # why not, when it cannot


def _unusable_reason(parameters: Any) -> str:
    """Why this client cannot drive a model that declares ``parameters``, or "" when it can.

    :meth:`Client.complete_tools` sends ``tools``, ``tool_choice`` and a token limit, so a model
    has to take all three. No list at all means unknown, which is not assumed to work.
    """
    if not isinstance(parameters, (list, tuple)):
        return "tool support unknown"
    if "tools" not in parameters:
        return "no tool calling"
    if "tool_choice" not in parameters:
        return "no tool_choice"
    if "max_tokens" not in parameters and "max_completion_tokens" not in parameters:
        return "no token limit"
    return ""


def _count(value: Any) -> int:
    return int(value) if _is_number(value) and value >= 0 else 0


def _price(value: Any) -> float | None:
    """A price per million tokens; None when it is not given or varies (PPQ writes -1 for routers)."""
    return float(value) if _is_number(value) and value >= 0 else None


def _model(entry: Mapping[str, Any]) -> Model:
    reason = _unusable_reason(entry.get("supported_parameters"))
    pricing = entry.get("pricing")
    pricing = pricing if isinstance(pricing, Mapping) else {}
    name = entry.get("name")
    return Model(
        id=entry["id"],
        name=name if isinstance(name, str) and name else entry["id"],
        popular=entry.get("popular") is True,
        context=_count(entry.get("context_length")),
        input_price=_price(pricing.get("input_per_1M_tokens")),
        output_price=_price(pricing.get("output_per_1M_tokens")),
        usable=not reason,
        reason=reason,
    )


def list_models(
    base_url: str,
    *,
    timeout: float = 30.0,
    opener: Callable[..., Any] = urllib.request.urlopen,
) -> list[Model]:
    """The chat models at ``base_url/models``: popular ones first, then by name."""
    url = f"{base_url.rstrip('/')}/models"
    try:
        data = _request_json(url, {"accept": "application/json"}, None, timeout, opener, lambda text: text)
    except _HttpStatus as exc:
        raise LlmError(f"GET {url} failed with HTTP {exc.status}: {_snippet(exc.body)}") from exc
    entries = data.get("data")
    if not isinstance(entries, list):
        raise LlmError(
            f"the model list from {url} has no 'data' list; server said: {_snippet(json.dumps(data))}"
        )
    models: list[Model] = []
    for entry in entries:
        if not isinstance(entry, Mapping) or not isinstance(entry.get("id"), str) or not entry["id"]:
            raise LlmError(
                f"the model list from {url} has an entry without an id; "
                f"server said: {_snippet(json.dumps(data))}"
            )
        if entry.get("type", "chat") == "chat":
            models.append(_model(entry))
    models.sort(key=lambda m: (not m.popular, m.name.casefold(), m.id))
    return models


def _wire_messages(messages: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Copy the messages onto the wire, keeping any extra keys (tool calls) verbatim."""
    return [_plain(dict(message)) for message in messages]


_ROLES = ("user", "assistant", "tool")


def _check_inputs(system: str, messages: Sequence[Mapping[str, Any]]) -> None:
    if not isinstance(system, str):
        raise LlmError(f"the system prompt must be a string, got {type(system).__name__}")
    for index, message in enumerate(messages):
        if not isinstance(message, Mapping):
            raise LlmError(f"messages[{index}] must be a mapping with 'role' and 'content'")
        role = message.get("role")
        if role not in _ROLES:
            raise LlmError(
                f"messages[{index}].role must be 'user', 'assistant' or 'tool', got {role!r}"
            )
        content = message.get("content")
        if isinstance(content, str):
            continue
        if isinstance(content, list) and all(isinstance(block, Mapping) for block in content):
            continue
        # An assistant turn that only calls tools carries ``content: null``.
        if content is None and role == "assistant" and "tool_calls" in message:
            continue
        raise LlmError(f"messages[{index}].content must be a string or a list of content blocks")


def _wire_tool(tool: Mapping[str, Any], index: int) -> dict[str, Any]:
    """Map one provider-neutral tool onto the function shape the API takes."""
    if not isinstance(tool, Mapping):
        raise LlmError(f"tools[{index}] must be a mapping with 'name', 'description' and 'parameters'")
    name = tool.get("name")
    if not isinstance(name, str) or not name:
        raise LlmError(f"tools[{index}].name must be a non-empty string")
    description = tool.get("description", "")
    if not isinstance(description, str):
        raise LlmError(f"tools[{index}].description must be a string")
    parameters = tool.get("parameters")
    if not isinstance(parameters, Mapping):
        raise LlmError(f"tools[{index}].parameters must be a JSON Schema object")
    return {
        "type": "function",
        "function": {"name": name, "description": description, "parameters": _plain(parameters)},
    }


def _add_tools(body: dict[str, Any], tools: list[dict[str, Any]]) -> None:
    if tools:
        body["tools"] = tools
        body["tool_choice"] = "auto"


def _quote_raw(value: Any) -> str:
    """The model's raw arguments as text for an error message."""
    if isinstance(value, str):
        return _snippet(value) or repr(value)
    try:
        return _snippet(json.dumps(value, ensure_ascii=False, default=str)) or repr(value)
    except (TypeError, ValueError):
        return _snippet(repr(value))


def _tool_arguments(raw: Any, name: str, url: str) -> tuple[dict[str, Any], str]:
    """The parsed JSON object a tool call carries, or ``{}`` and why it cannot be used.

    The model sometimes cuts a JSON argument short (a dropped connection, a token limit). That is
    the model's mistake to fix on the next turn, not a reason to end the run: the caller sends the
    problem back as the tool's answer.
    """
    if isinstance(raw, Mapping):
        return _plain(dict(raw)), ""
    if not isinstance(raw, str):
        return {}, (f"the arguments for tool {name!r} are not a JSON object; "
                    f"the model sent: {_quote_raw(raw)}")
    try:
        value = json.loads(raw)
    except ValueError as exc:
        return {}, (f"the arguments for tool {name!r} are not valid JSON ({exc}); send one complete "
                    f"JSON object this time. The model sent: {_quote_raw(raw)}")
    if not isinstance(value, dict):
        return {}, (f"the arguments for tool {name!r} are not a JSON object; "
                    f"the model sent: {_quote_raw(raw)}")
    return value, ""


def _call_id(value: Any) -> str:
    return "" if value is None else str(value)


def _tool_turn(data: Mapping[str, Any], url: str) -> ToolTurn:
    try:
        message = data["choices"][0]["message"]
    except (KeyError, IndexError, TypeError) as exc:
        raise LlmError(
            f"the response from {url} has no choices[0].message ({exc}); "
            f"server said: {_snippet(json.dumps(data))}"
        ) from exc
    if not isinstance(message, Mapping):
        raise LlmError(
            f"the response from {url} has no choices[0].message object; "
            f"server said: {_snippet(json.dumps(data))}"
        )
    wire = _plain(dict(message))
    wire["role"] = "assistant"
    raw_calls = wire.get("tool_calls")
    if raw_calls is not None and not isinstance(raw_calls, list):
        raise LlmError(
            f"the response from {url} has a tool_calls field that is not a list; "
            f"server said: {_snippet(json.dumps(data))}"
        )
    wire["content"] = _echoable_content(wire.get("content"), calls=bool(raw_calls))
    text = _content_text(wire["content"])
    calls: list[ToolCall] = []
    for entry in raw_calls or []:
        if not isinstance(entry, Mapping):
            raise LlmError(
                f"the response from {url} has a tool call that is not an object; "
                f"server said: {_snippet(json.dumps(data))}"
            )
        function = entry.get("function")
        if not isinstance(function, Mapping):
            raise LlmError(
                f"the response from {url} has a tool call without a function object; "
                f"server said: {_snippet(json.dumps(data))}"
            )
        name = function.get("name")
        if not isinstance(name, str) or not name:
            raise LlmError(
                f"the response from {url} has a tool call without a function name; "
                f"server said: {_snippet(json.dumps(data))}"
            )
        arguments, problem = _tool_arguments(function.get("arguments", ""), name, url)
        calls.append(ToolCall(id=_call_id(entry.get("id")), name=name, arguments=arguments, problem=problem))
    return ToolTurn(text=text, calls=tuple(calls), message=wire)


def _dumps_result(result: Any) -> str:
    try:
        return json.dumps(_plain(result), ensure_ascii=False, default=str)
    except (TypeError, ValueError) as exc:
        raise LlmError(f"a tool result could not be encoded as JSON: {exc}") from exc


def _apply_fallbacks(body: str, tuning: _Tuning) -> bool:
    """Flip every fallback the 400 body asks for that has not been applied yet."""
    text = body.lower().replace("max_completion_tokens", "")
    changed = False
    if "max_tokens" in text and not tuning.max_completion_tokens:
        tuning.max_completion_tokens = True
        changed = True
    if "temperature" in text and not tuning.drop_temperature:
        tuning.drop_temperature = True
        changed = True
    if "tool_choice" in text and not tuning.relax_tool_choice:
        tuning.relax_tool_choice = True
        changed = True
    return changed


# -- JSON Schema subset -----------------------------------------------------

_TYPE_NAMES = ("object", "array", "string", "number", "integer", "boolean", "null")
_IDENTIFIER = frozenset("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_")


def validate(instance: Any, schema: Mapping[str, Any]) -> list[str]:
    """Return a list of human-readable problems (empty = valid) for a JSON Schema subset.

    Supported: ``type`` (a name or a list of names), ``required``, ``properties``,
    ``additionalProperties`` (``False`` or a schema), ``enum``, ``const``, ``minimum``,
    ``maximum``, ``minLength``, ``maxLength``, ``items``, ``minItems``, ``maxItems``, ``anyOf``.
    Unknown keywords are ignored.
    """
    problems: list[str] = []
    _validate(instance, schema, "$", problems)
    return problems


def _type_name(value: Any) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "boolean"
    if isinstance(value, int):
        return "integer"
    if isinstance(value, float):
        return "number"
    if isinstance(value, str):
        return "string"
    if isinstance(value, list):
        return "array"
    if isinstance(value, dict):
        return "object"
    return type(value).__name__


def _matches_type(value: Any, name: str) -> bool:
    if name == "object":
        return isinstance(value, dict)
    if name == "array":
        return isinstance(value, list)
    if name == "string":
        return isinstance(value, str)
    if name == "number":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if name == "integer":
        if isinstance(value, bool):
            return False
        if isinstance(value, int):
            return True
        # JSON Schema counts a number with a zero fractional part as an integer.
        return isinstance(value, float) and value.is_integer()
    if name == "boolean":
        return isinstance(value, bool)
    if name == "null":
        return value is None
    return False


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _json_equal(left: Any, right: Any) -> bool:
    if isinstance(left, bool) or isinstance(right, bool):
        return isinstance(left, bool) and isinstance(right, bool) and left == right
    if left is None or right is None:
        return left is None and right is None
    if _is_number(left) and _is_number(right):
        return left == right
    if isinstance(left, str) and isinstance(right, str):
        return left == right
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(map(_json_equal, left, right))
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(
            _json_equal(left[key], right[key]) for key in left
        )
    return False


def _show(value: Any) -> str:
    try:
        text = json.dumps(value, ensure_ascii=False, default=str)
    except (TypeError, ValueError):
        text = repr(value)
    return text if len(text) <= 120 else text[:117] + "..."


def _child(path: str, key: str) -> str:
    if key and not key[0].isdigit() and set(key) <= _IDENTIFIER:
        return f"{path}.{key}"
    return f"{path}[{json.dumps(key)}]"


def _validate(instance: Any, schema: Any, path: str, problems: list[str]) -> None:
    if not isinstance(schema, Mapping):
        return

    declared = schema.get("type")
    if declared is not None:
        if isinstance(declared, str):
            names = [declared]
        elif isinstance(declared, (list, tuple)):
            names = list(declared)
        else:
            problems.append(f"{path}: schema 'type' must be a name or a list of names")
            return
        unknown = [name for name in names if name not in _TYPE_NAMES]
        if not names:
            problems.append(f"{path}: schema 'type' must name at least one type")
            return
        if unknown:
            problems.append(f"{path}: schema declares unknown type {unknown[0]!r}")
            return
        if not any(_matches_type(instance, name) for name in names):
            problems.append(
                f"{path}: expected {' or '.join(names)}, got {_type_name(instance)} "
                f"({_show(instance)})"
            )
            return
    elif (
        instance is None
        and "const" not in schema
        and "enum" not in schema
        and "anyOf" not in schema
    ):
        problems.append(f"{path}: expected a value, got null")
        return

    if "const" in schema and not _json_equal(instance, schema["const"]):
        problems.append(
            f"{path}: must equal {_show(schema['const'])}, got {_show(instance)}"
        )

    if "enum" in schema:
        allowed = schema["enum"]
        if not isinstance(allowed, (list, tuple)) or not any(
            _json_equal(instance, option) for option in allowed
        ):
            problems.append(
                f"{path}: {_show(instance)} is not one of {_show(list(allowed) if isinstance(allowed, (list, tuple)) else allowed)}"
            )

    if "anyOf" in schema:
        branches = schema["anyOf"]
        if not isinstance(branches, (list, tuple)) or not branches:
            problems.append(f"{path}: schema 'anyOf' must be a non-empty list")
            return
        failures: list[list[str]] = []
        for branch in branches:
            branch_problems: list[str] = []
            _validate(instance, branch, path, branch_problems)
            failures.append(branch_problems)
        if all(failures):
            detail = " | ".join("; ".join(failure) for failure in failures)
            problems.append(f"{path}: does not match any allowed schema ({detail})")
            return

    if _is_number(instance):
        if not math.isfinite(instance):
            # JSON has no NaN or infinity: such a value can never come from a model, and sending
            # it to a tool would pass a number the schema's bounds cannot describe.
            problems.append(f"{path}: {_show(instance)} is not a finite number")
            return
        minimum = schema.get("minimum")
        if _is_number(minimum) and instance < minimum:
            problems.append(f"{path}: {_show(instance)} is below the minimum {minimum}")
        maximum = schema.get("maximum")
        if _is_number(maximum) and instance > maximum:
            problems.append(f"{path}: {_show(instance)} is above the maximum {maximum}")

    if isinstance(instance, str):
        min_length = schema.get("minLength")
        if isinstance(min_length, int) and not isinstance(min_length, bool) and len(instance) < min_length:
            problems.append(f"{path}: string is shorter than minLength {min_length}")
        max_length = schema.get("maxLength")
        if isinstance(max_length, int) and not isinstance(max_length, bool) and len(instance) > max_length:
            problems.append(f"{path}: string is longer than maxLength {max_length}")

    if isinstance(instance, list):
        min_items = schema.get("minItems")
        if isinstance(min_items, int) and not isinstance(min_items, bool) and len(instance) < min_items:
            problems.append(f"{path}: array has {len(instance)} items, fewer than minItems {min_items}")
        max_items = schema.get("maxItems")
        if isinstance(max_items, int) and not isinstance(max_items, bool) and len(instance) > max_items:
            problems.append(f"{path}: array has {len(instance)} items, more than maxItems {max_items}")
        items = schema.get("items")
        if isinstance(items, Mapping):
            for index, item in enumerate(instance):
                _validate(item, items, f"{path}[{index}]", problems)

    if isinstance(instance, dict):
        properties = schema.get("properties")
        if not isinstance(properties, Mapping):
            properties = {}
        required = schema.get("required")
        if isinstance(required, (list, tuple)):
            for name in required:
                if isinstance(name, str) and name not in instance:
                    problems.append(f"{_child(path, name)}: missing required property")
        for key, sub_schema in properties.items():
            if key in instance:
                _validate(instance[key], sub_schema, _child(path, key), problems)
        additional = schema.get("additionalProperties", True)
        if additional is False:
            for key in instance:
                if key not in properties:
                    problems.append(f"{_child(path, key)}: unexpected property")
        elif isinstance(additional, Mapping):
            for key, item in instance.items():
                if key not in properties:
                    _validate(item, additional, _child(path, key), problems)
