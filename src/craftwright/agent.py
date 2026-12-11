"""The agent loop: an LLM designs a spacecraft by calling the harness's tools.

The LLM is the designer. It is given the mission and a set of tools (see
:mod:`craftwright.designtools`), and works by calling them: look parts up, analyse a design, fix
what the analysis reports, build, write the flight script, finish. The harness runs each call and
feeds the result back. Nothing here decides anything about the rocket.

The loop stops when the LLM calls ``finish``, when it answers without a tool call, or when it has
used up its turns. A design that does not work out is not an error: the tools say what is wrong
and the LLM tries again, within the turn limit.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from . import designtools, missions
from .llm import Client, LlmError, ToolTurn
from .parts import Catalogue

__all__ = ["AgentError", "DesignSession", "check", "run"]

MAX_TURNS = 60  # LLM turns: one tool call per turn is usual, so this is room for ~50 design steps
MAX_TOOL_ERRORS = 8  # a tool call the LLM got wrong this many times ends the session
MAX_NUDGES = 2  # how often to ask a model that answered in plain text to carry on with tools
NO_KOS = ("kOS is not installed: the parts list has no kOS computer, so no craft could run a flight "
          "script; install kOS in the game, start it once, and rebuild the parts list")
_NUDGE = ("You did not call a tool. If the craft is built and the flight script is written, call finish "
          "with a short summary; otherwise make the next tool call.")


class AgentError(ValueError):
    """The LLM could not be reached, never finished the design, or the request cannot be run."""


@dataclass(slots=True)
class DesignSession:
    """One design run: the mission, the workbench, and the transcript."""

    mission: missions.Mission
    crew: int
    bench: designtools.Bench
    turns: int = 0
    transcript: list[dict[str, Any]] = field(default_factory=list)  # what the LLM said and did
    tool_errors: int = 0
    nudges: int = 0

    @property
    def finished(self) -> bool:
        """True once the LLM called ``finish``, or stopped after building the craft and its script."""
        return self.bench.done or (self.bench.built is not None and self.bench.script is not None)

    @property
    def built(self) -> dict[str, Any] | None:
        return self.bench.built

    @property
    def script(self) -> str | None:
        return self.bench.script

    @property
    def script_warnings(self) -> list[str]:
        return list(self.bench.script_warnings)

    def report(self) -> str:
        lines = [f"{self.mission.title}, crew {self.crew}: {self.turns} turns, {len(self.transcript)} tool calls"]
        if self.bench.built:
            b = self.bench.built
            lines.append(f"built {b['craft_name']}: {b['part_count']} parts, {b['wet_mass_t']} t, "
                         f"{b['total_delta_v']} m/s against {b['mission_delta_v']} m/s needed -> {b['craft_path']}")
        else:
            lines.append("no craft was built")
        lines.append("flight script: " + ("written" if self.bench.script else "not written"))
        if self.bench.summary:
            lines.append(self.bench.summary)
        return "\n".join(lines)


_SYSTEM = """\
You are the spacecraft designer for Kerbal Space Program 1.12.5, working through a set of tools.
You decide the whole design: which command part, how many stages, which engine and tanks in each
stage, which mission phase each stage flies, and what goes on the outside. The tools look parts
up, do the arithmetic and write the file; they never choose for you.

How to work:
1. Call mission_phases first. It lists the flight phases in order, the delta-v each needs, the
   thrust-to-weight ratio each must start with, and what the mission needs the craft to carry.
2. Call list_parts for the roles you need (engine, tank, pod or probe, parachute, heat_shield,
   leg, solar, antenna, kos, ...). Use part_info when you need a part's nodes and rules.
3. Put a design together and call analyse. Read the problems it reports and fix them. Iterate
   until analyse returns ok=true. A stage that is short of delta-v needs more or bigger tanks or a
   better engine; a stage with too little thrust-to-weight needs a stronger engine or less mass.
4. Call build. It writes the .craft file only if the design has no problems. Read the staging
   table it returns: that is the order the flight script must use.
5. Call kos_reference, then write_script with the kOS program that flies this craft through the
   phases, using the staging order from build. The checker will tell you what is wrong with it.
6. Call finish with a short summary. It is refused until the craft is built and the script is
   written.

Facts about the game's parts that are easy to get wrong:
- Every craft must carry exactly one kOS computer (role 'kos'), so the flight script has something
  to run on. Put it in 'inline' directly under the command part, or in 'surface' on the command
  part. Not on a lower stage: that stage is jettisoned and the flight ends there.
- A stage must be one diameter all the way down. Stack nodes come in 0.625, 1.25, 2.5 and 3.75 m.
  To go from one diameter to the next you need an adapter part, and the harness inserts the
  right one for you when a lower stage is wider. A stage can never get narrower going down.
- Tanks in a stage must all have the same diameter as the engine's top node. Only fuel tanks go
  in a stage's 'tanks'; everything else goes in 'inline', 'top' or 'surface'.
- Every mission phase belongs to exactly one stage, and the phases must run in mission order
  from the bottom stage up.
- A stage that lands on its engine needs an engine that throttles and gimbals.
- The delta-v a stage delivers is spent from its own tanks only; everything above it is payload.
- The arithmetic is in metric units: mass in tonnes, thrust in kilonewtons. A stage with a
  thrust-to-weight ratio of 1.3 carries 1.3 times its own weight in thrust.

Be decisive. Do not ask questions; the mission and crew are fixed. When a tool returns
ok=false, do not argue with it: change the design. Keep thinking short: one tool call per turn.
"""


def _task(mission: missions.Mission, crew: int) -> str:
    who = "an uncrewed probe" if crew == 0 else f"a crew of {crew}"
    return (
        f"Design a rocket for this mission and build it.\n\n"
        f"Mission: {mission.title}\n{mission.summary}\nCrew: {who}\n\n"
        "Start by calling mission_phases."
    )


def check(mission: str | missions.Mission, crew: int, catalogue: Catalogue) -> missions.Mission:
    """The mission a design run would fly, or an :class:`AgentError` saying why it cannot.

    Checked before the first LLM call, so a bad request costs nothing.
    """
    try:
        m = missions.preset(mission) if isinstance(mission, str) else mission
    except KeyError as exc:
        raise AgentError(str(exc)) from None
    if isinstance(crew, bool) or crew not in m.crew_options:
        raise AgentError(f"{m.title} takes {' or '.join(map(str, m.crew_options))} kerbals, not {crew!r}")
    if not any(p.is_kos for p in catalogue.parts.values()):
        raise AgentError(NO_KOS)
    return m


def run(
    mission: str | missions.Mission,
    crew: int,
    catalogue: Catalogue,
    client: Client,
    out: Path,
    *,
    max_turns: int = MAX_TURNS,
    name: str = "",
    seed: int = 0,
    on_event: Callable[[str], None] | None = None,
) -> DesignSession:
    """Let the LLM design a craft for ``mission`` and ``crew`` with the design tools.

    Raises :class:`AgentError` when the LLM cannot be reached or never finishes, and before any
    LLM call when the mission is unknown or the parts list has no kOS computer.
    """
    m = check(mission, crew, catalogue)
    bench = designtools.Bench(catalogue, m, crew, out, name=name, seed=seed)
    session = DesignSession(m, crew, bench)
    say = on_event or (lambda _text: None)
    messages: list[dict[str, Any]] = [{"role": "user", "content": _task(m, crew)}]

    for _ in range(max_turns):
        try:
            turn: ToolTurn = client.complete_tools(_SYSTEM, messages, bench.tools, max_tokens=4096, temperature=0.2)
        except LlmError as exc:
            raise AgentError(f"the LLM did not answer: {exc}") from exc
        session.turns += 1
        messages.append(turn.message)
        if turn.text:
            say(turn.text)
        if not turn.calls:  # the model answered in plain text
            if session.finished or session.nudges >= MAX_NUDGES:
                break
            session.nudges += 1
            messages.append({"role": "user", "content": _NUDGE})
            continue
        results: list[Any] = []
        for call in turn.calls:
            try:
                result = bench.call(call.name, call.arguments)
            except designtools.DesignToolError as exc:
                session.tool_errors += 1
                result = {"error": str(exc)}
                say(f"{call.name}: {exc}")
            else:
                say(_describe(call.name, result))
            session.transcript.append({"tool": call.name, "arguments": call.arguments, "result": result})
            results.append(result)
        messages.extend(client.tool_results(turn, results))
        if bench.done:
            break
        if session.tool_errors >= MAX_TOOL_ERRORS:
            raise AgentError(f"the LLM called tools wrongly {session.tool_errors} times; giving up")
    if not session.finished:
        raise AgentError(f"the LLM did not finish the design in {session.turns} turns")
    return session


def _describe(tool: str, result: Any) -> str:
    """One line for the GUI about what a tool call did."""
    if not isinstance(result, dict):
        return tool
    if tool in ("analyse", "build"):
        if result.get("ok"):
            return (f"{tool}: {result.get('total_delta_v')} m/s against {result.get('mission_delta_v')} m/s needed, "
                    f"{result.get('part_count')} parts, {result.get('wet_mass_t')} t")
        return f"{tool} refused: " + "; ".join(result.get("problems", []))[:240]
    if tool == "write_script":
        if result.get("ok"):
            return f"flight script accepted ({result.get('bytes')} bytes)"
        return "flight script rejected: " + "; ".join(result.get("errors", []))[:240]
    if tool == "list_parts":
        return f"listed {result.get('count')} {result.get('role')} parts"
    if tool == "finish":
        return "finished"
    return tool
