"""The agent loops: the LLM designs by calling tools, and flies by calling tools.

Both loops run against a scripted LLM (see ``conftest``), so no network is involved; the tools,
the loops and the file writing are the real ones.
"""

from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any, Callable

import pytest

from craftwright import agent, craft as craftmod, flighttools, parts
from craftwright.llm import ToolCall, ToolTurn
from conftest import CHUTE, Broken, FakeGame, FakeVessel, Scripted, plan_for

Install = Callable[[], Path]

STAGING = [{"press": 1, "stage_number": 1, "activates": ["engine1"], "ignites_engines": ["engine1"],
            "decouples": [], "deploys_parachutes": []},
           {"press": 2, "stage_number": 0, "activates": ["chute"], "ignites_engines": [],
            "decouples": [], "deploys_parachutes": ["chute"]}]
FLIGHT = [("status", {}), ("set_throttle", {"value": 1}), ("stage", {}), ("wait", {"seconds": 3}),
          ("set_throttle", {"value": 0}), ("end_flight", {"reason": "orbit reached"})]


@pytest.fixture()
def catalogue(install: Install) -> parts.Catalogue:
    return parts.load(install())


# ---- Designing --------------------------------------------------------------------------------


def test_a_run_designs_and_writes_the_craft(catalogue: parts.Catalogue, tmp_path: Path) -> None:
    client = Scripted(plan_for(CHUTE, "Orbiter"))
    lines: list[str] = []
    session = agent.run("lko_chute", 1, catalogue, client, tmp_path / "out", on_event=lines.append)

    assert session.finished and session.bench.done
    assert client.requirements and all(client.requirements)  # a text-only answer cannot stall the design
    assert session.turns == 5
    assert [entry["tool"] for entry in session.transcript] == [
        "mission_phases", "list_parts", "analyse", "build", "finish"]
    assert session.built is not None
    craft_path = tmp_path / "out" / "Orbiter.craft"
    assert Path(session.built["craft_path"]) == craft_path and craft_path.is_file()
    assert sorted(p.name for p in (tmp_path / "out").iterdir()) == ["Orbiter.craft"]
    assert session.bench.summary == "One stage and a chute."

    back = craftmod.read(craft_path.read_text(encoding="utf-8"))
    assert craftmod.check(back, catalogue) == []
    assert [row["press"] for row in session.built["staging"]] == [1, 2]

    assert lines[0] == "mission_phases"
    assert "listed 4 engine parts" in lines
    assert any(line.startswith("analyse: ") and "against 3870 m/s needed, 12 parts" in line for line in lines)
    assert any(line.startswith("build: ") and "against 3870 m/s needed, 12 parts" in line for line in lines)
    assert lines[-1] == "finished"
    assert "built Orbiter: 12 parts" in session.report()


def test_a_tool_call_with_broken_arguments_is_answered_and_the_run_goes_on(
        catalogue: parts.Catalogue, tmp_path: Path) -> None:
    client = Scripted([("analyse", '{"design":'), *plan_for(CHUTE, "Orbiter")[1:]])
    session = agent.run("lko_chute", 1, catalogue, client, tmp_path / "out")

    assert session.finished and session.tool_errors == 1
    result = client.requests[1][-1]
    assert result["role"] == "tool" and "not valid JSON" in result["content"]


def test_prose_answers_are_re_asked_without_being_kept(catalogue: parts.Catalogue, tmp_path: Path) -> None:
    client = Scripted(plan_for(CHUTE, "Orbiter"), silent_turns=1)
    session = agent.run("lko_chute", 1, catalogue, client, tmp_path / "out")

    assert session.finished and session.nudges == 1
    # A prose answer is not fed back as the model's own turn; the nudge replaces it.
    assert "I will answer in prose." not in json.dumps(client.requests)
    assert client.requests[1][-1] == {"role": "user", "content": agent._NUDGE}


def test_a_prose_loop_is_broken_by_dropping_the_chat(catalogue: parts.Catalogue, tmp_path: Path) -> None:
    client = Scripted(plan_for(CHUTE, "Orbiter"), silent_at={2, 3})
    session = agent.run("lko_chute", 1, catalogue, client, tmp_path / "out")

    assert session.finished
    # Turn 4 is sent the task, the last tool call and its result, and one order — nothing else.
    fourth = client.requests[3]
    assert [m["role"] for m in fourth] == ["user", "assistant", "tool", "user"]
    assert "earlier chat has been dropped" in fourth[-1]["content"]
    assert "Thinking in prose." not in json.dumps(client.requests)


def test_the_llm_is_given_the_mission_the_tools_and_every_result(catalogue: parts.Catalogue, tmp_path: Path) -> None:
    client = Scripted(plan_for(CHUTE))
    session = agent.run("lko_chute", 1, catalogue, client, tmp_path / "out")

    assert "spacecraft designer" in client.systems[0] and "kOS" not in client.systems[0]
    offered = [tool["name"] for tool in client.tool_lists[0]]
    assert offered == ["list_parts", "part_info", "mission_phases", "analyse", "build", "finish"]
    assert {entry["tool"] for entry in session.transcript} <= set(offered)
    assert client.tool_lists == [client.tool_lists[0]] * len(client.tool_lists)  # the same tools every turn

    first = client.requests[0]
    assert [m["role"] for m in first] == ["user"]
    assert "Orbit and return (parachute)" in first[0]["content"] and "a crew of 1" in first[0]["content"]

    second = client.requests[1]
    assert [m["role"] for m in second] == ["user", "assistant", "tool"]
    assert second[1]["tool_calls"][0]["function"]["name"] == "mission_phases"
    assert json.loads(second[2]["content"])["mission"] == "Orbit and return (parachute)"

    # The loop ends on finish, so the finish result is the one answer never sent back.
    assert len(client.requests) == 5
    assert json.loads(client.requests[-1][-1]["content"])["craft_name"] == "Test Rocket"
    assert session.transcript[-1] == {"tool": "finish", "arguments": {"summary": "One stage and a chute."},
                                      "result": {"ok": True, "finished": True, "summary": "One stage and a chute."}}


def test_several_tool_calls_in_one_turn_are_answered_in_order(catalogue: parts.Catalogue, tmp_path: Path) -> None:
    class Pair(Scripted):
        """Calls two tools in the first turn, then behaves like any other scripted client."""

        def __init__(self, pair: list[tuple[str, dict[str, Any]]], rest: list[tuple[str, dict[str, Any]]]) -> None:
            super().__init__(rest)
            self.pair = pair

        def complete_tools(self, system, messages, tools, **kwargs):  # type: ignore[no-untyped-def]
            if self.requests:
                return super().complete_tools(system, messages, tools, **kwargs)
            self.systems.append(system)
            self.requests.append([dict(m) for m in messages])
            self.tool_lists.append(list(tools))
            calls = tuple(ToolCall(f"pair_{i}", name, args) for i, (name, args) in enumerate(self.pair))
            message = {"role": "assistant", "content": None, "tool_calls": [
                {"id": c.id, "type": "function", "function": {"name": c.name, "arguments": json.dumps(c.arguments)}}
                for c in calls]}
            return ToolTurn("", calls, message)

    client = Pair([("mission_phases", {}), ("list_parts", {"role": "tank"})], plan_for(CHUTE)[2:])
    session = agent.run("lko_chute", 1, catalogue, client, tmp_path / "out")

    assert [entry["tool"] for entry in session.transcript][:2] == ["mission_phases", "list_parts"]
    answers = client.requests[1][-2:]
    assert [m["tool_call_id"] for m in answers] == ["pair_0", "pair_1"]
    assert json.loads(answers[0]["content"])["mission"] == "Orbit and return (parachute)"
    assert json.loads(answers[1]["content"])["count"] == 2
    assert session.finished


def test_a_refused_design_is_corrected_and_the_run_goes_on(catalogue: parts.Catalogue, tmp_path: Path) -> None:
    plan = [
        ("analyse", {"design": {**CHUTE, "stages": [{**CHUTE["stages"][0], "tanks": ["tank1"]}]}}),
        ("analyse", {"design": CHUTE}),
        ("build", {"design": CHUTE, "name": "Orbiter"}),
        ("finish", {"summary": "Three tanks were needed."}),
    ]
    session = agent.run("lko_chute", 1, catalogue, Scripted(plan), tmp_path / "out")

    first, second = session.transcript[:2]
    assert first["result"]["ok"] is False and "stage1 delivers" in first["result"]["problems"][0]
    assert second["result"]["ok"] is True
    assert session.finished and (tmp_path / "out" / "Orbiter.craft").is_file()


def test_a_wrongly_called_tool_is_answered_with_the_error(catalogue: parts.Catalogue, tmp_path: Path) -> None:
    client = Scripted([("list_parts", {"role": "laser"}), *plan_for(CHUTE)])
    session = agent.run("lko_chute", 1, catalogue, client, tmp_path / "out")

    wrong = session.transcript[0]["result"]
    assert wrong["error"].startswith("list_parts: $.role: ")
    assert session.tool_errors == 1 and session.finished
    assert json.loads(client.requests[1][-1]["content"]) == wrong


def test_a_model_that_stops_after_the_build_is_taken_at_its_word(catalogue: parts.Catalogue, tmp_path: Path) -> None:
    client = Scripted(plan_for(CHUTE)[:-1], text="The rocket is ready.")
    session = agent.run("lko_chute", 1, catalogue, client, tmp_path / "out")

    assert session.finished and not session.bench.done
    assert session.built is not None and session.bench.summary == ""
    assert session.turns == 5 and client.plan == []  # it answered in text instead of calling finish
    assert session.nudges == 0 and len(client.requests) == 5  # so it was never asked to carry on


def test_a_model_that_stops_early_is_nudged_then_given_up_on(catalogue: parts.Catalogue, tmp_path: Path) -> None:
    client = Scripted([("mission_phases", {})])
    turns = 1 + agent.MAX_NUDGES + 1  # the tool call, the nudged answers, and the one that gives up
    with pytest.raises(agent.AgentError, match=f"the LLM stopped calling tools after {turns} turns: "
                                              f"its last {agent.MAX_NUDGES + 1} answers held no tool call"):
        agent.run("lko_chute", 1, catalogue, client, tmp_path / "out")

    assert len(client.requests) == turns
    assert client.requests[2][-1] == {"role": "user", "content": agent._NUDGE}
    assert "earlier chat has been dropped" in client.requests[-1][-1]["content"]
    assert not (tmp_path / "out").exists()


def test_the_design_chat_is_trimmed_to_the_latest_exchanges(catalogue: parts.Catalogue, tmp_path: Path) -> None:
    client = Scripted([("mission_phases", {})] * (agent.DESIGN_CONTEXT_TURNS + 2) + plan_for(CHUTE, "Orbiter"))
    session = agent.run("lko_chute", 1, catalogue, client, tmp_path / "out")

    assert session.finished
    last = client.requests[-1]
    assert last[0]["role"] == "user" and "Orbit and return" in last[0]["content"]
    assert len(last) <= 1 + 2 * agent.DESIGN_CONTEXT_TURNS


def test_running_out_of_turns_is_an_error(catalogue: parts.Catalogue, tmp_path: Path) -> None:
    client = Scripted([("mission_phases", {})] * 5)
    with pytest.raises(agent.AgentError, match="did not finish the design in 3 turns"):
        agent.run("lko_chute", 1, catalogue, client, tmp_path / "out", max_turns=3)
    assert len(client.requests) == 3


def test_too_many_wrong_tool_calls_end_the_run(catalogue: parts.Catalogue, tmp_path: Path) -> None:
    client = Scripted([("nope", {})] * agent.MAX_TOOL_ERRORS)
    with pytest.raises(agent.AgentError, match=f"called tools wrongly {agent.MAX_TOOL_ERRORS} times"):
        agent.run("lko_chute", 1, catalogue, client, tmp_path / "out")
    assert len(client.requests) == agent.MAX_TOOL_ERRORS


def test_an_llm_that_cannot_be_reached_is_an_error(catalogue: parts.Catalogue, tmp_path: Path) -> None:
    with pytest.raises(agent.AgentError, match="the LLM did not answer: connection refused"):
        agent.run("lko_chute", 1, catalogue, Broken(), tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_a_bad_request_costs_no_llm_call(catalogue: parts.Catalogue, tmp_path: Path) -> None:
    client = Scripted(plan_for(CHUTE))
    with pytest.raises(agent.AgentError, match="unknown mission"):
        agent.run("pluto", 1, catalogue, client, tmp_path / "out")
    with pytest.raises(agent.AgentError, match="takes 0 or 1 or 3 kerbals, not 2"):
        agent.run("lko_chute", 2, catalogue, client, tmp_path / "out")
    with pytest.raises(agent.AgentError, match="not True"):
        agent.run("lko_chute", True, catalogue, client, tmp_path / "out")
    with pytest.raises(agent.AgentError, match="cannot be used"):
        agent.run("lko_chute", 1, catalogue, client, tmp_path / "out", name="out/../escape")
    assert client.requests == []
    assert not (tmp_path / "out").exists()


def test_the_name_given_is_the_crafts_name_and_its_files(catalogue: parts.Catalogue, tmp_path: Path) -> None:
    client = Scripted(plan_for(CHUTE, "Whatever The Model Asked"))
    session = agent.run("lko_chute", 1, catalogue, client, tmp_path / "out", name="  My Orbiter  ")

    assert session.finished and session.built is not None
    assert session.built["craft_name"] == "My Orbiter"
    craft_path = tmp_path / "out" / "My Orbiter.craft"
    assert Path(session.built["craft_path"]) == craft_path and craft_path.is_file()
    assert sorted(p.name for p in (tmp_path / "out").iterdir()) == ["My Orbiter.craft"]
    assert craftmod.read(craft_path.read_text(encoding="utf-8")).name == "My Orbiter"


def test_a_design_needs_nothing_but_a_mission_a_crew_and_parts(install: Install, tmp_path: Path) -> None:
    # No mod is required any more: the craft is flown over kRPC, not by a script on the craft.
    client = Scripted(plan_for(CHUTE))
    session = agent.run("lko_chute", 1, parts.load(install()), client, tmp_path / "out")
    assert session.finished and session.built is not None


# ---- Flying -----------------------------------------------------------------------------------


def test_a_flight_runs_the_tools_and_ends_with_the_vessel_safe() -> None:
    game = FakeGame()
    lines: list[str] = []
    flown = agent.fly("lko_chute", 1, "Test Craft", STAGING, Scripted(FLIGHT), game.session, on_event=lines.append)

    assert flown.vessel == "Test Craft" and flown.turns == 6
    assert [entry["tool"] for entry in flown.transcript] == [name for name, _ in FLIGHT]
    assert flown.ended == "orbit reached" and flown.unsecured == []
    assert flown.transcript[-1]["result"] == {"ended": True, "reason": "orbit reached"}
    assert game.slept == [3.0] and game.rec.staged == 1
    # The game was paused for the LLM and ran only inside the wait and the stage.
    assert game.rec.writes[:6] == [
        ("paused", True), ("throttle", 1.0), ("paused", False), ("paused", True), ("paused", False), ("paused", True)]
    assert lines[0].startswith("status: altitude 12345.6 m")
    assert lines[-1] == "ended: orbit reached"
    assert "the vessel is safe: engine off, SAS on, no time warp" in flown.report()
    assert game.conn.closed


def test_a_real_time_flight_never_pauses_the_game() -> None:
    game = FakeGame()
    client = Scripted(FLIGHT)
    flown = agent.fly("lko_chute", 1, "Test Craft", STAGING, client, game.session, pause=False)

    assert flown.ended == "orbit reached" and flown.unsecured == []
    assert game.rec.writes[0] == ("paused", False)
    assert ("paused", True) not in game.rec.writes
    assert "real time" in client.systems[0] and "runs only inside" not in client.systems[0]


def test_the_flying_llm_is_briefed_with_the_mission_the_staging_and_the_state() -> None:
    game = FakeGame()
    client = Scripted(FLIGHT)
    agent.fly("lko_chute", 1, "Test Craft", STAGING, client, game.session)

    assert "you fly the vessel now" in client.systems[0]
    assert [tool["name"] for tool in client.tool_lists[0]] == [t["name"] for t in game.session.tools]
    brief = client.requests[0][0]["content"]
    assert "Orbit and return (parachute)" in brief and "a crew of 1" in brief
    assert [p.name for p in __import__("craftwright.missions", fromlist=["preset"]).preset("lko_chute").phases] == [
        "launch", "landing", "parachute"]
    assert "  launch " in brief and "  parachute " in brief
    assert "  1. ignites engine1\n  2. deploys chute" in brief
    assert '"vessel": "Test Craft"' in brief and "Start by calling status." in brief
    # The first tool result answers the LLM's own status call.
    assert json.loads(client.requests[1][-1]["content"])["vessel"] == "Test Craft"


def test_a_flight_only_flies_the_vessel_it_was_given() -> None:
    game = FakeGame()
    client = Scripted(FLIGHT)
    flown = agent.fly("lko_chute", 1, "Some Other Craft", STAGING, client, game.session)

    assert flown.ended == "the active vessel is 'Test Craft', not 'Some Other Craft'"
    assert flown.turns == 0 and flown.transcript == [] and flown.unsecured is None
    assert client.requests == [] and game.rec.writes == [] and game.conn.closed  # nothing was touched


def test_a_flight_with_a_bad_request_touches_nothing() -> None:
    game = FakeGame()
    with pytest.raises(agent.AgentError, match="unknown mission"):
        agent.fly("pluto", 1, "Test Craft", STAGING, Scripted(FLIGHT), game.session)
    assert game.rec.writes == [] and game.session.connected is False  # nothing was connected to


def test_a_vessel_lost_mid_flight_ends_it() -> None:
    game = FakeGame()

    class Switch(Scripted):
        """Switches to another vessel between the first and second tool calls."""

        def complete_tools(self, system, messages, tools, **kwargs):  # type: ignore[no-untyped-def]
            if len(self.requests) == 1:
                game.conn.space_center.active_vessel = FakeVessel(game.rec, "Other")
            return super().complete_tools(system, messages, tools, **kwargs)

    flown = agent.fly("lko_chute", 1, "Test Craft", STAGING, Switch(FLIGHT), game.session)
    assert flown.ended == "the active vessel changed from 'Test Craft' to 'Other'; a flight only flies the vessel " \
                          "it started with, 'Test Craft'"
    assert flown.turns == 2 and flown.unsecured == ["'Test Craft' is no longer the active vessel, so its engine could "
                                                    "not be switched off; whatever is active now was not touched"]


def test_an_llm_that_cannot_be_reached_ends_the_flight_safely() -> None:
    game = FakeGame()
    flown = agent.fly("lko_chute", 1, "Test Craft", STAGING, Broken(), game.session)
    assert flown.ended == "the LLM did not answer: connection refused" and flown.turns == 0
    assert flown.unsecured is None  # the flight changed nothing, so there is nothing to undo
    assert game.conn.closed
    assert game.rec.writes == [("paused", True)]  # the game is left paused, as the flight left it


def test_a_wrongly_called_tool_is_answered_with_the_error_and_the_flight_goes_on() -> None:
    game = FakeGame()
    client = Scripted([("set_throttle", {"value": 7}), *FLIGHT])
    flown = agent.fly("lko_chute", 1, "Test Craft", STAGING, client, game.session)

    assert flown.tool_errors == 1 and flown.ended == "orbit reached"
    assert flown.transcript[0]["result"]["error"].startswith("set_throttle: $.value: 7 is above the maximum 1")
    assert json.loads(client.requests[1][-1]["content"])["error"] == flown.transcript[0]["result"]["error"]


def test_too_many_wrong_tool_calls_end_the_flight() -> None:
    game = FakeGame()
    flown = agent.fly("lko_chute", 1, "Test Craft", STAGING, Scripted([("nope", {})] * agent.MAX_TOOL_ERRORS),
                      game.session)
    assert flown.ended == f"the LLM called tools wrongly {agent.MAX_TOOL_ERRORS} times; giving up"
    assert flown.unsecured is None and game.rec.writes == [("paused", True)]  # no tool ever ran


def test_the_turn_limit_ends_the_flight() -> None:
    game = FakeGame()
    flown = agent.fly("lko_chute", 1, "Test Craft", STAGING, Scripted([("status", {})] * 4), game.session, max_turns=3)
    assert flown.ended == "the flight reached its 3-turn limit" and flown.turns == 3
    assert flown.unsecured is None  # it only read the vessel


def test_a_model_that_stops_talking_is_nudged_then_the_flight_ends() -> None:
    game = FakeGame()
    client = Scripted([("status", {})], text="All done.")
    flown = agent.fly("lko_chute", 1, "Test Craft", STAGING, client, game.session)
    assert flown.ended == "the LLM stopped without ending the flight"
    assert flown.turns == 1 + 1 + agent.MAX_NUDGES and flown.nudges == agent.MAX_NUDGES  # asked twice, then let go
    assert flown.unsecured is None


def test_stopping_a_flight_ends_it_at_once() -> None:
    game = FakeGame()
    cancel = threading.Event()

    class Stopping(Scripted):
        """The player stops the flight while the LLM is thinking."""

        def complete_tools(self, system, messages, tools, **kwargs):  # type: ignore[no-untyped-def]
            cancel.set()
            return super().complete_tools(system, messages, tools, **kwargs)

    flown = agent.fly("lko_chute", 1, "Test Craft", STAGING, Stopping(FLIGHT), game.session, cancel=cancel)
    assert flown.ended == "the flight was stopped" and flown.turns == 0 and flown.transcript == []
    assert flown.unsecured is None and game.rec.staged == 0  # no tool call was carried out


def test_stopping_during_a_wait_ends_the_flight_without_waiting_it_out() -> None:
    game = FakeGame()
    cancel = threading.Event()

    class Stopping(Scripted):
        """The player stops the flight while the game is running."""

        def complete_tools(self, system, messages, tools, **kwargs):  # type: ignore[no-untyped-def]
            turn = super().complete_tools(system, messages, tools, **kwargs)
            if len(self.requests) == 2:
                game.cancel.set()  # the wait that follows returns at once
                cancel.set()
            return turn

    flown = agent.fly("lko_chute", 1, "Test Craft", STAGING, Stopping(FLIGHT), game.session, cancel=cancel)
    assert flown.ended == "the flight was stopped"
    assert game.slept == [] and flown.unsecured is None  # it had only read the vessel


def test_only_the_latest_turns_are_sent_back_to_the_llm() -> None:
    game = FakeGame()
    client = Scripted([("status", {})] * (agent.FLIGHT_CONTEXT_TURNS + 5))
    agent.fly("lko_chute", 1, "Test Craft", STAGING, client, game.session,
              max_turns=agent.FLIGHT_CONTEXT_TURNS + 5)

    last = client.requests[-1]
    assert len(last) == 1 + 2 * agent.FLIGHT_CONTEXT_TURNS  # the brief and the latest turns
    assert last[0]["role"] == "user" and "Fly this mission." in last[0]["content"]
    assert [m["role"] for m in last[1:]] == ["assistant", "tool"] * agent.FLIGHT_CONTEXT_TURNS
    assert json.loads(last[2]["content"])["vessel"] == "Test Craft"  # every turn still carries the state


def test_a_game_that_cannot_be_paused_ends_the_flight() -> None:
    game = FakeGame()
    game.rec.refuse = "the pause menu is not available here"
    flown = agent.fly("lko_chute", 1, "Test Craft", STAGING, Scripted(FLIGHT), game.session)
    assert flown.ended == "the game could not be paused: the game refused to change the game's pause state: " \
                          "the pause menu is not available here"
    assert flown.turns == 0 and flown.unsecured is None  # nothing was changed
    assert game.rec.writes == []  # the game refused the pause, so the game is left running


def test_the_session_is_closed_even_when_something_unexpected_breaks_the_loop() -> None:
    game = FakeGame()

    class Exploding(Scripted):
        """A harness bug that raises right after the engine has been throttled up."""

        def tool_results(self, turn, results):  # type: ignore[no-untyped-def]
            raise RuntimeError("bug in the harness")

    with pytest.raises(RuntimeError, match="bug in the harness"):
        agent.fly("lko_chute", 1, "Test Craft", STAGING,
                  Exploding([("set_throttle", {"value": 1}), ("status", {})]), game.session)
    assert game.conn.closed and game.rec.writes[-4:] == [
        ("engaged", False), ("throttle", 0.0), ("sas_mode", "stability_assist"), ("sas", True)]
    assert flighttools.Session().connected is False
