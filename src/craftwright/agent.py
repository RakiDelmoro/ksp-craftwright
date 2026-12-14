"""The agent loops: an LLM designs a spacecraft, and an LLM flies one, by calling tools.

Designing (:func:`run`): the LLM is given the mission and the design tools (see
:mod:`craftwright.designtools`) and works by calling them: look parts up, analyse a design, fix
what the analysis reports, build, finish. The harness runs each call and feeds the result back.
Nothing here decides anything about the rocket.

Flying (:func:`fly`): the LLM is given the mission, the craft's staging and the flight tools (see
:mod:`craftwright.flighttools`) and flies the vessel that is in the game: read the state, set the
throttle, stage, let the game run, read again. The game is paused while the LLM thinks and runs
only inside a ``wait``. Whatever ends the flight, the vessel is left with its engine off and SAS
holding.
"""

from __future__ import annotations

import json
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from . import designtools, flighttools, missions
from .llm import Client, LlmError, ToolTurn
from .parts import Catalogue

__all__ = ["AgentError", "DesignSession", "FlightSession", "check", "run", "fly"]

MAX_TURNS = 60  # design: LLM turns; one tool call per turn is usual, so ~50 design steps
MAX_FLIGHT_TURNS = 200  # flight: LLM turns; a launch to orbit takes a few dozen
MAX_TOOL_ERRORS = 8  # a tool call the LLM got wrong this many times ends the session
MAX_NUDGES = 6  # how many prose answers in a row are re-asked before giving up
FLIGHT_CONTEXT_TURNS = 16  # flight: the latest turns the LLM is shown; the brief is always shown
DESIGN_CONTEXT_TURNS = 10  # design: the latest tool exchanges shown; the task is always shown
_NUDGE = ("You did not call a tool. The craft is not finished: call the next tool now (analyse, "
          "build, or finish). Do not answer in prose.")


class AgentError(ValueError):
    """The LLM could not be reached, never finished the design, or the request cannot be run."""


# ---- Designing --------------------------------------------------------------------------------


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
        """True once the LLM called ``finish``, or stopped after building the craft."""
        return self.bench.done or self.bench.built is not None

    @property
    def built(self) -> dict[str, Any] | None:
        return self.bench.built

    def report(self) -> str:
        lines = [f"{self.mission.title}, crew {self.crew}: {self.turns} turns, {len(self.transcript)} tool calls"]
        if self.bench.built:
            b = self.bench.built
            lines.append(f"built {b['craft_name']}: {b['part_count']} parts, {b['wet_mass_t']} t, "
                         f"{b['total_delta_v']} m/s against {b['mission_delta_v']} m/s needed -> {b['craft_path']}")
        else:
            lines.append("no craft was built")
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
   leg, solar, antenna, ...). Use part_info when you need a part's nodes and rules.
3. Put a design together and call analyse. Read the problems it reports and fix them. Iterate
   until analyse returns ok=true. A stage that is short of delta-v needs more or bigger tanks or a
   better engine; a stage with too little thrust-to-weight needs a stronger engine or less mass.
4. Call build. It writes the .craft file only if the design has no problems. Read the staging
   table it returns: that is the order the flight will stage in.
5. Call finish with a short summary. It is refused until the craft is built.

Facts about the game's parts that are easy to get wrong:
- KSP joins any stack node to any other, whatever their diameters: a stage does not have to be one
  diameter, and a 0.625 m part can sit under a 1.25 m one. The harness adds an adapter where one
  exists to make the step look right.
- Only fuel tanks go in a stage's 'tanks' (they hold liquid fuel and oxidiser); everything else goes
  in 'inline', 'top' or 'surface'.
- Every mission phase belongs to exactly one stage, and the phases must run in mission order
  from the bottom stage up.
- A stage that lands on its engine needs an engine that throttles and gimbals.
- The delta-v a stage delivers is spent from its own tanks only; everything above it is payload.
- The arithmetic is in metric units: mass in tonnes, thrust in kilonewtons. A stage with a
  thrust-to-weight ratio of 1.3 carries 1.3 times its own weight in thrust.
- The launch pad has a height limit and a mass limit. mission_phases gives both and analyse
  reports how tall the craft would stand and what it would weigh; a craft over either limit is
  refused. Keep it short and light from the start: fewer or shorter tanks, parts on the surface
  mounted low rather than on top of the command part, and only the stages the mission needs.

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


def check(mission: str | missions.Mission, crew: int, name: str = "") -> missions.Mission:
    """The mission a run would fly, or an :class:`AgentError` saying why it cannot.

    ``name``, when given, is what the craft is called and what its file is named. Checked before
    the first LLM call, so a bad request costs nothing.
    """
    try:
        m = missions.preset(mission) if isinstance(mission, str) else mission
    except KeyError as exc:
        raise AgentError(str(exc)) from None
    if isinstance(crew, bool) or crew not in m.crew_options:
        raise AgentError(f"{m.title} takes {' or '.join(map(str, m.crew_options))} kerbals, not {crew!r}")
    if name.strip():
        problem = designtools.name_problem(name.strip())
        if problem:
            raise AgentError(problem)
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
    LLM call when the mission or the crew count is not one the program knows, or ``name`` cannot
    be a file name. ``name`` is the craft's name and its file's name; empty lets the LLM name it.
    """
    m = check(mission, crew, name)
    bench = designtools.Bench(catalogue, m, crew, out, fixed_name=name.strip(), seed=seed)
    session = DesignSession(m, crew, bench)
    say = on_event or (lambda _text: None)
    task = _task(m, crew)
    messages: list[dict[str, Any]] = [{"role": "user", "content": task}]

    silent = 0  # how many answers in a row held no tool call
    gave_up = False  # whether the run ended because the model would not call a tool
    for _ in range(max_turns):
        try:
            turn: ToolTurn = client.complete_tools(_SYSTEM, messages, bench.tools, max_tokens=4096,
                                                   temperature=0.0 if silent else 0.2,
                                                   require_tool_call=True)
        except LlmError as exc:
            raise AgentError(f"the LLM did not answer: {exc}") from exc
        session.turns += 1
        if turn.text:
            say(turn.text)
        if not turn.calls:  # the model answered in plain text
            silent += 1
            if session.finished or silent > MAX_NUDGES:
                gave_up = not session.finished
                break
            session.nudges += 1
            # The prose is not kept in the conversation: fed back as the model's own turn, it
            # carries on writing prose instead of picking a tool. After a second prose answer the
            # earlier chat is dropped as well, so a model that has lost the thread starts again
            # from the task, its last tool call and that call's result.
            if silent >= 2:
                messages[:] = _resume(messages, task, silent)
            else:
                messages.append({"role": "user", "content": _NUDGE})
            continue
        messages.append(turn.message)
        results: list[Any] = []
        for call in turn.calls:
            if call.problem:  # the model cut its JSON short: tell it, and let it try again
                session.tool_errors += 1
                result = {"error": call.problem}
                say(f"{call.name}: {call.problem}")
            else:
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
        silent = 0
        messages.extend(client.tool_results(turn, results))
        messages[:] = _trim_design(messages)
        if bench.done:
            break
        if session.tool_errors >= MAX_TOOL_ERRORS:
            raise AgentError(f"the LLM called tools wrongly {session.tool_errors} times; giving up")
    if not session.finished:
        if gave_up:
            raise AgentError(
                f"the LLM stopped calling tools after {session.turns} turns: its last {silent} "
                f"answer{'' if silent == 1 else 's'} held no tool call; try another model in the "
                "settings, or a mission the pad can take")
        raise AgentError(
            f"the LLM did not finish the design in {session.turns} turns: it kept changing it "
            "without reaching a design that passes")
    return session


def _trim_design(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The task, then only the latest tool exchanges.

    A design can run for dozens of turns, and `list_parts` results are large. Left whole, the
    chat grows until the model loses the thread and repeats calls it has already made.
    """
    starts = [i for i, message in enumerate(messages) if message.get("role") == "assistant"]
    if len(starts) <= DESIGN_CONTEXT_TURNS:
        return messages
    return [messages[0], *messages[starts[-DESIGN_CONTEXT_TURNS]:]]


def _resume(messages: list[dict[str, Any]], task: str, silent: int) -> list[dict[str, Any]]:
    """The conversation cut back to the task, the last tool call and its results, plus one order.

    A model that has answered in prose twice in a row is not going to be argued out of it by a
    short nudge, and the long chat is what it has lost the thread of. This keeps the design it
    last sent (the call's arguments) and what the tools said about it, and nothing else.
    """
    kept: list[dict[str, Any]] = [{"role": "user", "content": task}]
    for i in range(len(messages) - 1, -1, -1):
        message = messages[i]
        if message.get("role") == "assistant" and message.get("tool_calls"):
            kept.append(message)
            kept.extend(m for m in messages[i + 1:] if m.get("role") == "tool")
            break
    kept.append({"role": "user", "content": (
        f"You have answered {silent} times in a row without calling a tool, so the earlier chat has "
        "been dropped. The craft is not finished. Call the next tool now: part_info to check a part's "
        "sizes, analyse to test the design, build when it passes, finish when it is built. Do not "
        "answer in prose.")})
    return kept


def _describe(tool: str, result: Any) -> str:
    """One line for the GUI about what a tool call did."""
    if not isinstance(result, dict):
        return tool
    if tool in ("analyse", "build"):
        if result.get("ok"):
            return (f"{tool}: {result.get('total_delta_v')} m/s against {result.get('mission_delta_v')} m/s needed, "
                    f"{result.get('part_count')} parts, {result.get('wet_mass_t')} t, "
                    f"about {result.get('height_m')} m tall")
        return f"{tool} refused: " + "; ".join(result.get("problems", []))[:240]
    if tool == "list_parts":
        return f"listed {result.get('count')} {result.get('role')} parts"
    if tool == "finish":
        return "finished"
    return tool


# ---- Flying -----------------------------------------------------------------------------------


_FLIGHT_SYSTEM_PAUSED = """\
How the game behaves:
- The game is paused while you think. It runs only inside a `wait` call, for as long as you ask,
  and for a moment inside `stage`. Nothing you set takes effect on the vessel until the game runs.
- Make a change, then `wait` a few seconds, then read the state the wait returns. While the engine
  is burning, never wait more than 5 seconds; the vessel moves hundreds of metres in that time.
"""

_FLIGHT_SYSTEM_REALTIME = """\
How the game behaves:
- The game runs in real time, including while you think: the vessel keeps moving between your
  calls. Act promptly. A `wait` lets a known number of seconds pass, and returns the state; it
  does not pause anything. While the engine is burning, never wait more than 5 seconds.
- Nothing you set takes effect until the game has run; a `wait` of a second or two is usually
  enough to see it. Until then `status` reports what the game last applied.
"""

_FLIGHT_SYSTEM = """\
You are flying a spacecraft in Kerbal Space Program 1.12.5 through a set of tools. You do not
write a script; you fly the vessel now, one tool call at a time, reading what the game reports.

{mode}
- Set the throttle to 0 before each `stage` call: the game runs for a moment while the stage
  fires, and the engine would burn at whatever throttle is set. After staging, set the throttle
  you want.
- Stage in the order of the staging table you were given. One `stage` call per press.
- Point the vessel with set_autopilot (pitch above the horizon, compass heading) or set_sas.
- Throttle is 0 to 1. Engines only burn once their stage has fired.
- The tools cannot save, revert or recover. If the flight cannot go on, call end_flight and say why.

How to work:
1. Call status first and look at where the vessel is.
2. Fly the mission phases in order. Call end_flight when the last phase is done, when the vessel
   is destroyed, or when you cannot continue. Before ending, set the throttle to 0 and turn SAS on.

Be careful and literal: do what the tools report, not what you expect. Keep thinking short.
"""


def _flight_system(pause: bool) -> str:
    return _FLIGHT_SYSTEM.format(mode=_FLIGHT_SYSTEM_PAUSED if pause else _FLIGHT_SYSTEM_REALTIME)


@dataclass(slots=True)
class FlightSession:
    """One flight: what the LLM did, why it ended, and how the vessel was left.

    ``unsecured`` is None when there was nothing to make safe (the flight changed nothing, or the
    vessel is no longer in the game), an empty list when the vessel was made safe, and otherwise
    what could not be done.
    """

    mission: missions.Mission
    vessel: str = ""
    turns: int = 0
    transcript: list[dict[str, Any]] = field(default_factory=list)
    tool_errors: int = 0
    nudges: int = 0
    ended: str = ""  # why the flight ended
    unsecured: list[str] | None = None

    def report(self) -> str:
        lines = [f"{self.mission.title}: flew {self.vessel or 'no vessel'} for {self.turns} turns, "
                 f"{len(self.transcript)} tool calls"]
        lines.append(f"ended: {self.ended or 'the flight is still running'}")
        if self.unsecured:
            lines.append("NOT secured: " + "; ".join(self.unsecured))
        elif self.unsecured == []:
            lines.append("the vessel is safe: engine off, SAS on, no time warp")
        return "\n".join(lines)


def _flight_task(mission: missions.Mission, crew: int, craft: str, staging: list[dict[str, Any]],
                 state: dict[str, Any]) -> str:
    who = "an uncrewed probe" if crew == 0 else f"a crew of {crew}"
    lines = ["Fly this mission.", f"Mission: {mission.title}", mission.summary, f"Crew: {who}", "",
             "Flight phases, in order:"]
    for p in mission.phases:
        lines.append(f"  {p.name:<10} on {p.body:<7} needs {p.delta_v:.0f} m/s: {p.note}")
    lines += ["", f"The vessel is {craft!r}. Each staging press does, in order:"]
    for row in staging:
        what = [*(f"ignites {e}" for e in row["ignites_engines"]), *(f"decouples {e}" for e in row["decouples"]),
                *(f"deploys {e}" for e in row["deploys_parachutes"])]
        lines.append(f"  {row['press']}. {', '.join(what) or 'nothing'}")
    lines += ["", "The vessel's state right now:", json.dumps(state, sort_keys=True), "",
              "Start by calling status."]
    return "\n".join(lines)


def _trim(messages: list[dict[str, Any]], turns: int) -> list[dict[str, Any]]:
    """The brief and the latest ``turns`` turns of the conversation.

    A turn is an assistant message and whatever answered it (tool results, a nudge), so the
    pairs a provider requires stay together. Older turns go: the state the LLM needs is in the
    latest tool result, and a flight of a few hundred steps would otherwise outgrow any context
    window.
    """
    starts = [i for i, m in enumerate(messages) if m.get("role") == "assistant"]
    return messages if len(starts) <= turns else [messages[0], *messages[starts[-turns]:]]


def _ask(client: Client, messages: list[dict[str, Any]], tools: Any, cancel: Any,
         system: str = _FLIGHT_SYSTEM) -> ToolTurn | None:
    """One LLM turn, abandoned as soon as ``cancel`` is set (None when it was)."""
    def request(system: str, messages: list[dict[str, Any]]) -> ToolTurn:
        return client.complete_tools(system, messages, tools, max_tokens=2048, temperature=0.1)

    if cancel is None:
        return request(system, messages)
    outcome: list[Any] = []

    def run() -> None:
        try:
            outcome.append(request(system, messages))
        except Exception as exc:  # re-raised in the flight's own thread below
            outcome.append(exc)

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    while thread.is_alive():
        if cancel.is_set():
            return None
        thread.join(0.2)
    if isinstance(outcome[0], Exception):
        raise outcome[0]
    return outcome[0]


def fly(
    mission: str | missions.Mission,
    crew: int,
    craft: str,
    staging: list[dict[str, Any]],
    client: Client,
    session: flighttools.Session,
    *,
    max_turns: int = MAX_FLIGHT_TURNS,
    on_event: Callable[[str], None] | None = None,
    cancel: Any | None = None,
    pause: bool = True,
) -> FlightSession:
    """Let the LLM fly the vessel that is active in the game, which must be called ``craft``.

    ``staging`` is what each press of the staging key does. ``cancel`` is a
    :class:`threading.Event` that ends the flight at once: a wait returns, an LLM request is
    abandoned, no further tool call is made.

    The session is closed before this returns, whatever happens: the vessel is left with its
    engine off and SAS holding, and the game as the flight left it (paused). That cannot happen
    when the process is killed outright or the connection drops; the README says what to do then.
    """
    say = on_event or (lambda _text: None)
    messages: list[dict[str, Any]] = []
    try:
        m = check(mission, crew)
    except AgentError:
        session.close()
        raise
    result = FlightSession(m)
    try:
        try:
            result.vessel = session.expect(craft)
            state = session.call("status", {})
        except flighttools.FlightError as exc:
            result.ended = str(exc)  # no vessel to fly: nothing was done, and nothing to make safe
            return result
        messages.append({"role": "user", "content": _flight_task(m, crew, craft, staging, state)})
        try:
            session.set_paused(pause)  # real time: the game never stops for the model
        except flighttools.FlightError as exc:
            result.ended = (f"the game could not be paused: {exc}" if pause
                            else f"the game could not be put in real time: {exc}")
            return result
        for _ in range(max_turns):
            if cancel is not None and cancel.is_set():
                result.ended = "the flight was stopped"
                break
            try:
                turn = _ask(client, _trim(messages, FLIGHT_CONTEXT_TURNS), session.tools, cancel,
                            _flight_system(pause))
            except LlmError as exc:
                result.ended = f"the LLM did not answer: {exc}"
                break
            if turn is None or (cancel is not None and cancel.is_set()):
                result.ended = "the flight was stopped"  # the answer is not used
                break
            result.turns += 1
            messages.append(turn.message)
            if turn.text:
                say(turn.text)
            if not turn.calls:  # the model answered in plain text
                if session.ended is not None or result.nudges >= MAX_NUDGES:
                    break
                result.nudges += 1
                messages.append({"role": "user", "content": (
                    "You did not call a tool. If the flight is over, call end_flight with the reason; "
                    "otherwise make the next tool call.")})
                continue
            results: list[Any] = []
            lost = ""
            stopped = False
            for call in turn.calls:
                if cancel is not None and cancel.is_set():
                    stopped = True
                    break
                if call.problem:  # the model cut its JSON short: tell it, and let it try again
                    result.tool_errors += 1
                    answer = {"error": call.problem}
                    say(f"{call.name}: {call.problem}")
                else:
                    try:
                        answer = session.call(call.name, call.arguments)
                    except flighttools.VesselLost as exc:
                        lost = str(exc)
                        break
                    except flighttools.FlightError as exc:
                        result.tool_errors += 1
                        answer = {"error": str(exc)}
                        say(f"{call.name}: {exc}")
                    else:
                        say(_describe_flight(call.name, answer))
                result.transcript.append({"tool": call.name, "arguments": call.arguments, "result": answer})
                results.append(answer)
            if lost or stopped:
                result.ended = lost or "the flight was stopped"
                break
            messages.extend(client.tool_results(turn, results))
            if session.ended is not None:
                break
            if result.tool_errors >= MAX_TOOL_ERRORS:
                result.ended = f"the LLM called tools wrongly {result.tool_errors} times; giving up"
                break
        else:
            result.ended = f"the flight reached its {max_turns}-turn limit"
        if not result.ended:
            result.ended = session.ended or "the LLM stopped without ending the flight"
    finally:
        result.unsecured = session.close()
    return result


def _describe_flight(tool: str, result: Any) -> str:
    """One line for the GUI about what a flight tool call did."""
    if not isinstance(result, dict):
        return tool
    if tool in ("status", "wait"):
        line = (f"{tool}: altitude {result.get('altitude')} m, vertical speed {result.get('vertical_speed')} m/s, "
                f"stage {result.get('stage')}, throttle {result.get('throttle')}, "
                f"fuel {result.get('fuel')}, situation {result.get('situation')}")
        return line if "warning" not in result else f"{line} ({result['warning']})"
    if tool == "end_flight":
        return f"ended: {result.get('reason')}"
    return f"{tool}: " + json.dumps(result, sort_keys=True)[:160]
