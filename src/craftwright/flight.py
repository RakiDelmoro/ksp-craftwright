"""The flight script: the LLM writes a kOS program for a designed craft, a checker vets it.

The LLM is given the verified Kerboscript reference, the mission's flight sequence and the
craft's stages, and is asked for one ``.ks`` file. The result is checked statically (syntax,
names, the safety lint). If it does not pass, the problems are quoted back once and the answer
is checked again; a second failure is an error. Nothing here simulates a flight.
"""

from __future__ import annotations

from dataclasses import dataclass

from . import kossyntax
from .designer import Design
from .llm import Client, LlmError

__all__ = ["ScriptError", "Script", "write_script"]

_REPAIR_TURNS = 1


class ScriptError(RuntimeError):
    """The flight script could not be produced, or did not pass the checker."""


@dataclass(frozen=True, slots=True)
class Script:
    source: str
    diagnostics: tuple[kossyntax.Diagnostic, ...]  # warnings that remain; errors mean it was rejected
    attempts: int
    model: str

    @property
    def warnings(self) -> list[str]:
        return [f"line {d.line}: {d.message}" for d in self.diagnostics if d.severity == "warning"]


_SYSTEM = """\
You write kOS (Kerboscript) flight programs for Kerbal Space Program 1.12.5 with kOS 1.6.0.1.

Reply with the program only: one ```kerboscript code block, no prose before or after.

Rules the program must follow:
- It runs as the boot file of the craft's kOS computer, so it starts at the moment the craft
  appears on the launch pad. Begin with `wait until ship:unpacked.` before steering or staging.
- Use only the stages the craft has, in the order the brief gives. Stage with `stage.` and wait
  for `stage:ready` before staging again.
- End the program with the throttle at zero, steering unlocked and SAS on, so the craft is left
  in a safe state.
- Use only names and suffixes from the reference below. Do not invent a suffix.
- Prefer simple, readable code: one function per flight phase, called in order from the bottom.

REFERENCE
---------
"""


def _prompt(design: Design) -> str:
    return (
        design.brief()
        + "\n\nWrite the boot program for this craft. It must fly the sequence above and stop "
        "when the last phase is done."
    )


def _errors(source: str) -> list[kossyntax.Diagnostic]:
    return [d for d in kossyntax.check(source) if d.severity == "error"]


def _extract(text: str) -> str:
    """The program inside the first fenced block, or the whole answer when there is no fence.

    The prompt asks for one block; if the model writes more than one, the first is the program
    and the rest is commentary.
    """
    fence = text.find("```")
    if fence < 0:
        return text.strip() + "\n"
    body = text[fence + 3:]
    newline = body.find("\n")
    if newline >= 0 and body[:newline].strip().lower() in ("kerboscript", "kos", "ks", ""):
        body = body[newline + 1:]
    end = body.find("```")
    return (body[:end] if end >= 0 else body).strip() + "\n"


def write_script(design: Design, client: Client, *, max_tokens: int = 6000) -> Script:
    """Have the LLM write the flight script for ``design`` and check it.

    Raises :class:`ScriptError` when the LLM fails, or when its answer still has errors after
    one repair attempt.
    """
    system = _SYSTEM + kossyntax.REFERENCE
    messages: list[dict[str, str]] = [{"role": "user", "content": _prompt(design)}]
    source = ""
    for attempt in range(_REPAIR_TURNS + 1):
        try:
            answer = client.complete(system, messages, max_tokens=max_tokens, temperature=0.1)
        except LlmError as exc:
            raise ScriptError(f"the LLM did not answer: {exc}") from exc
        source = _extract(answer)
        if not source.strip():
            raise ScriptError("the LLM returned an empty program")
        errors = _errors(source)
        if not errors:
            return Script(source, tuple(kossyntax.check(source)), attempt + 1, client.provider.model)
        if attempt == _REPAIR_TURNS:
            break
        listed = "\n".join(f"- line {d.line}, column {d.col}: {d.message}" for d in errors[:25])
        messages += [
            {"role": "assistant", "content": source},
            {"role": "user", "content": "The checker rejected that program:\n" + listed
             + "\n\nFix every one of them and reply with the corrected program only."},
        ]
    problems = "; ".join(f"line {d.line}: {d.message}" for d in errors[:10])
    raise ScriptError(f"the flight script still has errors after a repair attempt: {problems}")
