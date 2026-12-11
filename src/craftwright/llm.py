"""LLM client: one narrow interface over the OpenAI-compatible and Anthropic wire protocols.

The module speaks plain HTTP with :mod:`urllib.request`; it makes no network call at
import time and sends nothing anywhere except the ``base_url`` the caller configured.
"""

from __future__ import annotations

import json
import math
import os
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

__all__ = ["Client", "LlmError", "Provider", "ToolCall", "ToolTurn", "validate"]

_ENV_PROVIDER = "CRAFTWRIGHT_LLM_PROVIDER"
_ENV_BASE_URL = "CRAFTWRIGHT_LLM_BASE_URL"
_ENV_MODEL = "CRAFTWRIGHT_LLM_MODEL"
_ENV_API_KEY = "CRAFTWRIGHT_LLM_API_KEY"

_DEFAULT_BASE_URLS = {
    "openai": "https://api.openai.com/v1",
    "anthropic": "https://api.anthropic.com",
}
_FALLBACK_KEY_VARS = {"openai": "OPENAI_API_KEY", "anthropic": "ANTHROPIC_API_KEY"}
_ANTHROPIC_VERSION = "2023-06-01"
_EMIT_TOOL_DESCRIPTION = "Emit the answer. The tool input must satisfy the schema exactly."
_ERROR_BODY_LIMIT = 500


class LlmError(RuntimeError):
    """Any failure to obtain a usable answer; the message says what failed and what the server said."""


@dataclass(frozen=True, slots=True)
class Provider:
    """Where and how to talk to a model."""

    kind: str  # "openai" | "anthropic"
    base_url: str  # "https://api.openai.com/v1" | "http://localhost:11434/v1" | "https://api.anthropic.com"
    model: str
    api_key: str = ""  # may be empty for a local endpoint
    timeout: float = 120.0

    @staticmethod
    def from_env(env: Mapping[str, str] | None = None) -> "Provider":
        """Build a provider from ``CRAFTWRIGHT_LLM_*`` (plus the usual vendor key variables)."""
        source: Mapping[str, str] = os.environ if env is None else env
        kind = (source.get(_ENV_PROVIDER) or "").strip().lower() or "openai"
        if kind not in _DEFAULT_BASE_URLS:
            raise LlmError(f"{_ENV_PROVIDER} must be 'openai' or 'anthropic', got {kind!r}")
        model = (source.get(_ENV_MODEL) or "").strip()
        if not model:
            raise LlmError(
                f"{_ENV_MODEL} is not set; export it to the name of the model your provider serves"
            )
        base_url = (source.get(_ENV_BASE_URL) or "").strip().rstrip("/") or _DEFAULT_BASE_URLS[kind]
        api_key = (source.get(_ENV_API_KEY) or "").strip() or (
            source.get(_FALLBACK_KEY_VARS[kind]) or ""
        ).strip()
        return Provider(kind=kind, base_url=base_url, model=model, api_key=api_key)


class _HttpStatus(Exception):
    """A non-2xx response, kept separate so the OpenAI 400 fallbacks can inspect it."""

    def __init__(self, status: int, body: str) -> None:
        super().__init__(f"HTTP {status}")
        self.status = status
        self.body = body


@dataclass
class _OpenAiTuning:
    """Body adjustments applied after a 400; each one is applied at most once."""

    max_completion_tokens: bool = False
    drop_temperature: bool = False
    json_object: bool = False


def _snippet(text: str, limit: int = _ERROR_BODY_LIMIT) -> str:
    collapsed = text.strip()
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


def _schema_instruction(schema: Mapping[str, Any]) -> str:
    return (
        "Answer with a single JSON object and nothing else. It must validate against this "
        "JSON Schema:\n" + json.dumps(schema, indent=2, ensure_ascii=False)
    )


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


def _parse_json_answer(text: str) -> Any:
    """Parse a model answer as JSON, tolerating a ```json fence around it."""
    candidate = text.strip()
    if "```" in candidate:
        rest = candidate[candidate.index("```") + 3 :]
        newline = rest.find("\n")
        if newline == -1:
            raise ValueError("the code fence is never closed")
        rest = rest[newline + 1 :]
        closing = rest.find("```")
        candidate = (rest[:closing] if closing != -1 else rest).strip()
    return json.loads(candidate)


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
        raise LlmError(f"POST {url} timed out after {timeout} s") from exc
    except Exception as exc:
        raise LlmError(f"reading the response from {url} failed: {exc}") from exc


@dataclass(frozen=True, slots=True)
class ToolCall:
    """One tool the model asked for in a :class:`ToolTurn`."""

    id: str  # the provider's id for this call; "" if the provider gave none
    name: str
    arguments: dict[str, Any]  # the parsed JSON object the model sent


@dataclass(frozen=True, slots=True)
class ToolTurn:
    """One assistant turn that may contain tool calls instead of (or beside) text."""

    text: str  # the assistant's text in this turn; "" when it sent none
    calls: tuple[ToolCall, ...]  # empty when the model called no tool
    message: dict[str, Any]  # the assistant message to append to `messages` verbatim, in this provider's own shape


class Client:
    """Sends chat requests to one :class:`Provider` and returns the model's text or JSON."""

    def __init__(
        self,
        provider: Provider,
        *,
        opener: Callable[..., Any] = urllib.request.urlopen,
    ) -> None:
        if provider.kind not in _DEFAULT_BASE_URLS:
            raise LlmError(f"unknown provider kind {provider.kind!r}; expected 'openai' or 'anthropic'")
        self.provider = provider
        self._opener = opener

    # -- public API ---------------------------------------------------------

    def complete(
        self,
        system: str,
        messages: Sequence[Mapping[str, str]],
        *,
        max_tokens: int = 4096,
        temperature: float = 0.2,
    ) -> str:
        """Return the assistant's text answer."""
        try:
            _check_inputs(system, messages)
            answer, _ = self._call(
                system,
                messages,
                max_tokens=max_tokens,
                temperature=temperature,
                schema=None,
                tuning=_OpenAiTuning(),
            )
            return answer
        except LlmError:
            raise
        except Exception as exc:  # no urllib/socket/json/KeyError/IndexError/TypeError escapes
            raise LlmError(f"the {self.provider.kind} request failed: {exc!r}") from exc

    def complete_json(
        self,
        system: str,
        messages: Sequence[Mapping[str, str]],
        schema: Mapping[str, Any],
        *,
        max_tokens: int = 4096,
        temperature: float = 0.2,
    ) -> dict[str, Any]:
        """Return an answer that satisfies ``schema``, asking the model once to repair a violation."""
        try:
            _check_inputs(system, messages)
            plain_schema = _plain(schema)
            if not isinstance(plain_schema, dict):
                raise LlmError("schema must be a JSON object")
            tuning = _OpenAiTuning()
            raw, _ = self._call(
                system,
                messages,
                max_tokens=max_tokens,
                temperature=temperature,
                schema=plain_schema,
                tuning=tuning,
            )
            value, problems = _decode_and_validate(raw, plain_schema)
            if problems:
                raw, _ = self._call(
                    system,
                    [*messages, {"role": "assistant", "content": raw},
                     {"role": "user", "content": _repair_instruction(problems)}],
                    max_tokens=max_tokens,
                    temperature=temperature,
                    schema=plain_schema,
                    tuning=tuning,
                )
                value, problems = _decode_and_validate(raw, plain_schema)
                if problems:
                    raise LlmError(
                        "the model's answer still does not satisfy the schema after one repair "
                        "request: " + "; ".join(problems)
                    )
            return value
        except LlmError:
            raise
        except Exception as exc:
            raise LlmError(f"the {self.provider.kind} request failed: {exc!r}") from exc

    def complete_tools(
        self,
        system: str,
        messages: Sequence[Mapping[str, Any]],
        tools: Sequence[Mapping[str, Any]],
        *,
        max_tokens: int = 4096,
        temperature: float = 0.2,
    ) -> ToolTurn:
        """Return one assistant turn, which may hold text, tool calls, both or neither."""
        try:
            _check_inputs(system, messages)
            wire_tools = [_wire_tool(tool, index, self.provider.kind) for index, tool in enumerate(tools)]
            if self.provider.kind == "openai":
                url = f"{self.provider.base_url.rstrip('/')}/chat/completions"
                tuning = _OpenAiTuning()
                while True:
                    body = self._openai_body(
                        system, messages, max_tokens, temperature, None, tuning
                    )
                    _add_tools(body, wire_tools, "auto")
                    try:
                        data = self._exchange(url, self._openai_headers(), body)
                    except _HttpStatus as exc:
                        if exc.status == 400 and _apply_openai_fallbacks(
                            exc.body, tuning, has_schema=False
                        ):
                            continue
                        raise LlmError(
                            f"POST {url} failed with HTTP {exc.status}: {_snippet(exc.body)}"
                        ) from exc
                    break
                return _openai_tool_turn(data, url)
            url = self._anthropic_url()
            body = self._anthropic_body(system, messages, max_tokens, temperature, None)
            _add_tools(body, wire_tools, {"type": "auto"})
            try:
                data = self._exchange(url, self._anthropic_headers(), body)
            except _HttpStatus as exc:
                raise LlmError(
                    f"POST {url} failed with HTTP {exc.status}: {_snippet(exc.body)}"
                ) from exc
            return _anthropic_tool_turn(data, url)
        except LlmError:
            raise
        except Exception as exc:
            raise LlmError(f"the {self.provider.kind} request failed: {exc!r}") from exc

    def tool_results(self, turn: ToolTurn, results: Sequence[Any]) -> list[dict[str, Any]]:
        """The messages that answer ``turn.calls``, one per call and in the same order, in this
        provider's shape. ``results`` are JSON-serialisable values (usually dicts); each is sent
        as JSON text. Works for a turn with zero calls (returns ``[]``)."""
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
        if self.provider.kind == "openai":
            return [
                {"role": "tool", "tool_call_id": call.id, "content": text}
                for call, text in zip(turn.calls, encoded)
            ]
        if not turn.calls:
            return []
        return [
            {
                "role": "user",
                "content": [
                    {"type": "tool_result", "tool_use_id": call.id, "content": text}
                    for call, text in zip(turn.calls, encoded)
                ],
            }
        ]

    # -- transport ----------------------------------------------------------

    def _call(
        self,
        system: str,
        messages: Sequence[Mapping[str, str]],
        *,
        max_tokens: int,
        temperature: float,
        schema: Mapping[str, Any] | None,
        tuning: _OpenAiTuning,
    ) -> tuple[str, Any]:
        """Return ``(text to quote back to the model, decoded answer)``."""
        if self.provider.kind == "openai":
            text = self._openai_call(
                system,
                messages,
                max_tokens=max_tokens,
                temperature=temperature,
                schema=schema,
                tuning=tuning,
            )
            return text, text
        data = self._anthropic_call(
            system,
            messages,
            max_tokens=max_tokens,
            temperature=temperature,
            schema=schema,
        )
        url = self._anthropic_url()
        if schema is None:
            return _anthropic_text(data, url), None
        value = _anthropic_tool_input(data, url)
        try:
            raw = json.dumps(value, ensure_ascii=False)
        except (TypeError, ValueError) as exc:
            raise LlmError(f"the tool input from the model is not JSON-encodable: {exc}") from exc
        return raw, value

    def _exchange(
        self, url: str, headers: Mapping[str, str], payload: Mapping[str, Any]
    ) -> dict[str, Any]:
        if urllib.parse.urlsplit(url).scheme not in ("http", "https"):
            raise LlmError(f"refusing to POST to {url!r}: only http:// and https:// are supported")
        try:
            data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        except (TypeError, ValueError) as exc:
            raise LlmError(f"the request body could not be encoded as JSON: {exc}") from exc
        request = urllib.request.Request(url, data=data, headers=dict(headers), method="POST")
        timeout = self.provider.timeout
        try:
            response = self._opener(request, timeout=timeout)
        except urllib.error.HTTPError as exc:
            raise _HttpStatus(exc.code, _read_error_body(exc)) from exc
        except urllib.error.URLError as exc:
            if isinstance(exc.reason, TimeoutError):
                raise LlmError(f"POST {url} timed out after {timeout} s") from exc
            raise LlmError(f"POST {url} failed: {exc.reason}") from exc
        except TimeoutError as exc:
            raise LlmError(f"POST {url} timed out after {timeout} s") from exc
        except Exception as exc:
            raise LlmError(f"POST {url} failed: {exc}") from exc
        status, text = _read_response(response, url, timeout)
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

    # -- OpenAI-compatible --------------------------------------------------

    def _openai_call(
        self,
        system: str,
        messages: Sequence[Mapping[str, str]],
        *,
        max_tokens: int,
        temperature: float,
        schema: Mapping[str, Any] | None,
        tuning: _OpenAiTuning,
    ) -> str:
        url = f"{self.provider.base_url.rstrip('/')}/chat/completions"
        headers = self._openai_headers()
        while True:
            body = self._openai_body(
                system, messages, max_tokens, temperature, schema, tuning
            )
            try:
                data = self._exchange(url, headers, body)
            except _HttpStatus as exc:
                if exc.status == 400 and _apply_openai_fallbacks(
                    exc.body, tuning, has_schema=schema is not None
                ):
                    continue
                raise LlmError(
                    f"POST {url} failed with HTTP {exc.status}: {_snippet(exc.body)}"
                ) from exc
            return _openai_text(data, url)

    def _openai_headers(self) -> dict[str, str]:
        headers = {"content-type": "application/json", "accept": "application/json"}
        if self.provider.api_key:
            headers["authorization"] = f"Bearer {self.provider.api_key}"
        return headers

    def _openai_body(
        self,
        system: str,
        messages: Sequence[Mapping[str, Any]],
        max_tokens: int,
        temperature: float,
        schema: Mapping[str, Any] | None,
        tuning: _OpenAiTuning,
    ) -> dict[str, Any]:
        prompt = system
        if schema is not None and tuning.json_object:
            prompt = f"{system}\n\n{_schema_instruction(schema)}"
        body: dict[str, Any] = {
            "model": self.provider.model,
            "messages": [
                {"role": "system", "content": prompt},
                *_wire_messages(messages, merge_roles=False),
            ],
            "max_tokens": max_tokens,
        }
        if tuning.max_completion_tokens:
            del body["max_tokens"]
            body["max_completion_tokens"] = max_tokens
        if not tuning.drop_temperature:
            body["temperature"] = temperature
        if schema is not None:
            body["response_format"] = (
                {"type": "json_object"}
                if tuning.json_object
                else {
                    "type": "json_schema",
                    "json_schema": {"name": "emit", "schema": schema, "strict": True},
                }
            )
        return body

    # -- Anthropic ----------------------------------------------------------

    def _anthropic_url(self) -> str:
        return f"{self.provider.base_url.rstrip('/')}/v1/messages"

    def _anthropic_call(
        self,
        system: str,
        messages: Sequence[Mapping[str, str]],
        *,
        max_tokens: int,
        temperature: float,
        schema: Mapping[str, Any] | None,
    ) -> dict[str, Any]:
        url = self._anthropic_url()
        body = self._anthropic_body(system, messages, max_tokens, temperature, schema)
        try:
            return self._exchange(url, self._anthropic_headers(), body)
        except _HttpStatus as exc:
            raise LlmError(
                f"POST {url} failed with HTTP {exc.status}: {_snippet(exc.body)}"
            ) from exc

    def _anthropic_headers(self) -> dict[str, str]:
        headers = {"content-type": "application/json", "anthropic-version": _ANTHROPIC_VERSION}
        if self.provider.api_key:
            headers["x-api-key"] = self.provider.api_key
        return headers

    def _anthropic_body(
        self,
        system: str,
        messages: Sequence[Mapping[str, Any]],
        max_tokens: int,
        temperature: float,
        schema: Mapping[str, Any] | None,
    ) -> dict[str, Any]:
        body: dict[str, Any] = {
            "model": self.provider.model,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "system": system,
            "messages": _wire_messages(messages, merge_roles=True),
        }
        if schema is not None:
            body["tools"] = [
                {"name": "emit", "description": _EMIT_TOOL_DESCRIPTION, "input_schema": schema}
            ]
            body["tool_choice"] = {"type": "tool", "name": "emit"}
        return body


def _wire_messages(messages: Sequence[Mapping[str, Any]], *, merge_roles: bool) -> list[dict[str, Any]]:
    """Copy the messages onto the wire, keeping any extra keys (tool calls, blocks) verbatim.

    ``merge_roles`` joins consecutive same-role turns, which the Anthropic API rejects: string
    contents are joined with a blank line and block lists are concatenated, so neither the
    assistant turn nor its tool results are altered.
    """
    wire: list[dict[str, Any]] = []
    for message in messages:
        turn = _plain(dict(message))
        previous = wire[-1] if wire else None
        if merge_roles and previous is not None and previous["role"] == turn["role"]:
            before, after = previous.get("content"), turn.get("content")
            if isinstance(before, str) and isinstance(after, str):
                previous["content"] = before + "\n\n" + after
                continue
            if isinstance(before, list) and isinstance(after, list):
                previous["content"] = [*before, *after]
                continue
        wire.append(turn)
    return wire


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
        # An OpenAI assistant turn that only calls tools carries ``content: null``.
        if content is None and role == "assistant" and "tool_calls" in message:
            continue
        raise LlmError(f"messages[{index}].content must be a string or a list of content blocks")


def _wire_tool(tool: Mapping[str, Any], index: int, kind: str) -> dict[str, Any]:
    """Map one provider-neutral tool onto the provider's own tool shape."""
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
    schema = _plain(parameters)
    if kind == "openai":
        return {
            "type": "function",
            "function": {"name": name, "description": description, "parameters": schema},
        }
    return {"name": name, "description": description, "input_schema": schema}


def _add_tools(body: dict[str, Any], tools: list[dict[str, Any]], tool_choice: Any) -> None:
    if tools:
        body["tools"] = tools
        body["tool_choice"] = tool_choice


def _quote_raw(value: Any) -> str:
    """The model's raw arguments as text for an error message."""
    if isinstance(value, str):
        return _snippet(value) or repr(value)
    try:
        return _snippet(json.dumps(value, ensure_ascii=False, default=str)) or repr(value)
    except (TypeError, ValueError):
        return _snippet(repr(value))


def _tool_arguments(raw: Any, name: str, url: str) -> dict[str, Any]:
    """The parsed JSON object a tool call carries; anything else is an :class:`LlmError`."""
    if isinstance(raw, Mapping):
        return _plain(dict(raw))
    if not isinstance(raw, str):
        raise LlmError(
            f"the arguments for tool {name!r} from {url} are not a JSON object; "
            f"the model sent: {_quote_raw(raw)}"
        )
    try:
        value = json.loads(raw)
    except ValueError as exc:
        raise LlmError(
            f"the arguments for tool {name!r} from {url} are not valid JSON ({exc}); "
            f"the model sent: {_quote_raw(raw)}"
        ) from exc
    if not isinstance(value, dict):
        raise LlmError(
            f"the arguments for tool {name!r} from {url} are not a JSON object; "
            f"the model sent: {_quote_raw(raw)}"
        )
    return value


def _call_id(value: Any) -> str:
    return "" if value is None else str(value)


def _openai_tool_turn(data: Mapping[str, Any], url: str) -> ToolTurn:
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
    text = _content_text(wire.get("content"))
    raw_calls = wire.get("tool_calls")
    if raw_calls is not None and not isinstance(raw_calls, list):
        raise LlmError(
            f"the response from {url} has a tool_calls field that is not a list; "
            f"server said: {_snippet(json.dumps(data))}"
        )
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
        calls.append(
            ToolCall(
                id=_call_id(entry.get("id")),
                name=name,
                arguments=_tool_arguments(function.get("arguments", ""), name, url),
            )
        )
    return ToolTurn(text=text, calls=tuple(calls), message=wire)


def _anthropic_tool_turn(data: Mapping[str, Any], url: str) -> ToolTurn:
    blocks = _anthropic_blocks(data, url)
    parts: list[str] = []
    calls: list[ToolCall] = []
    for block in blocks:
        if not isinstance(block, Mapping):
            continue
        kind = block.get("type")
        if kind == "text":
            if isinstance(block.get("text"), str):
                parts.append(block["text"])
        elif kind == "tool_use":
            name = block.get("name")
            if not isinstance(name, str) or not name:
                raise LlmError(
                    f"the response from {url} has a tool_use block without a name; "
                    f"server said: {_snippet(json.dumps(data))}"
                )
            raw = block.get("input")
            if not isinstance(raw, Mapping):
                raise LlmError(
                    f"the arguments for tool {name!r} from {url} are not a JSON object; "
                    f"the model sent: {_quote_raw(raw)}"
                )
            calls.append(
                ToolCall(id=_call_id(block.get("id")), name=name, arguments=_plain(dict(raw)))
            )
    return ToolTurn(
        text="".join(parts),
        calls=tuple(calls),
        message={"role": "assistant", "content": _plain(blocks)},
    )


def _dumps_result(result: Any) -> str:
    try:
        return json.dumps(_plain(result), ensure_ascii=False, default=str)
    except (TypeError, ValueError) as exc:
        raise LlmError(f"a tool result could not be encoded as JSON: {exc}") from exc


def _apply_openai_fallbacks(body: str, tuning: _OpenAiTuning, *, has_schema: bool) -> bool:
    """Flip every fallback the 400 body asks for that has not been applied yet."""
    text = body.lower().replace("max_completion_tokens", "")
    changed = False
    if "max_tokens" in text and not tuning.max_completion_tokens:
        tuning.max_completion_tokens = True
        changed = True
    if "temperature" in text and not tuning.drop_temperature:
        tuning.drop_temperature = True
        changed = True
    if has_schema and "response_format" in text and not tuning.json_object:
        tuning.json_object = True
        changed = True
    return changed


def _openai_text(data: Mapping[str, Any], url: str) -> str:
    try:
        content = data["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError) as exc:
        raise LlmError(
            f"the response from {url} has no choices[0].message.content ({exc}); "
            f"server said: {_snippet(json.dumps(data))}"
        ) from exc
    text = _content_text(content)
    if not text.strip():
        raise LlmError(
            f"the model returned an empty answer; server said: {_snippet(json.dumps(data))}"
        )
    return text


def _anthropic_blocks(data: Mapping[str, Any], url: str) -> list[Any]:
    blocks = data.get("content")
    if not isinstance(blocks, list):
        raise LlmError(
            f"the response from {url} has no content list; server said: "
            f"{_snippet(json.dumps(data))}"
        )
    return blocks


def _anthropic_text(data: Mapping[str, Any], url: str) -> str:
    blocks = _anthropic_blocks(data, url)
    text = "".join(
        block["text"]
        for block in blocks
        if isinstance(block, Mapping)
        and block.get("type") == "text"
        and isinstance(block.get("text"), str)
    )
    if not text.strip():
        raise LlmError(
            f"the model returned an empty answer; server said: {_snippet(json.dumps(data))}"
        )
    return text


def _anthropic_tool_input(data: Mapping[str, Any], url: str) -> Any:
    blocks = _anthropic_blocks(data, url)
    for block in blocks:
        if isinstance(block, Mapping) and block.get("type") == "tool_use" and "input" in block:
            return block["input"]
    raise LlmError(
        f"the response from {url} has no tool_use block; "
        f"server said: {_snippet(json.dumps(data))}"
    )


def _decode_and_validate(raw: str, schema: Mapping[str, Any]) -> tuple[Any, list[str]]:
    try:
        value = _parse_json_answer(raw)
    except ValueError as exc:
        return None, [f"the answer is not valid JSON ({exc})"]
    return value, validate(value, schema)


def _repair_instruction(problems: Sequence[str]) -> str:
    listed = "\n".join(f"- {problem}" for problem in problems)
    return (
        "Your previous answer was rejected because it does not satisfy the required JSON schema:\n"
        f"{listed}\n\n"
        "Send the corrected JSON object only, with every problem fixed. No prose, no code fences."
    )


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
