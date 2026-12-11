"""The agent loop: the LLM designs by calling tools, and the harness runs them and answers back."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable

import pytest

from craftwright import agent, craft as craftmod, parts
from craftwright.llm import ToolCall, ToolTurn
from conftest import CHUTE, PROGRAM, Broken, Scripted, plan_for

Install = Callable[..., Path]


@pytest.fixture()
def catalogue(install: Install) -> parts.Catalogue:
    return parts.load(install())


def test_a_run_designs_builds_and_writes_both_files(catalogue: parts.Catalogue, tmp_path: Path) -> None:
    client = Scripted(plan_for(CHUTE, "Orbiter"))
    lines: list[str] = []
    session = agent.run("lko_chute", 1, catalogue, client, tmp_path / "out", on_event=lines.append)

    assert session.finished and session.bench.done
    assert session.turns == 7
    assert [entry["tool"] for entry in session.transcript] == [
        "mission_phases", "list_parts", "analyse", "build", "kos_reference", "write_script", "finish"]
    assert session.built is not None
    craft_path = tmp_path / "out" / "Orbiter.craft"
    assert Path(session.built["craft_path"]) == craft_path and craft_path.is_file()
    assert (tmp_path / "out" / "Orbiter.ks").read_text(encoding="utf-8") == PROGRAM
    assert session.script == PROGRAM and session.script_warnings == []
    assert session.bench.summary == "One stage and a chute."

    back = craftmod.read(craft_path.read_text(encoding="utf-8"))
    assert craftmod.check(back, catalogue) == []
    assert [p.boot_file for p in back.parts if p.name == "kos"] == ["/boot/Orbiter.ks"]

    assert lines[0] == "mission_phases"
    assert "listed 1 kos parts" in lines
    assert any(line.startswith("analyse: ") and "against 3870 m/s needed, 13 parts" in line for line in lines)
    assert any(line.startswith("build: ") and "against 3870 m/s needed, 13 parts" in line for line in lines)
    assert f"flight script accepted ({len(PROGRAM)} bytes)" in lines
    assert lines[-1] == "finished"
    assert "built Orbiter: 13 parts" in session.report()


def test_the_llm_is_given_the_mission_the_tools_and_every_result(catalogue: parts.Catalogue, tmp_path: Path) -> None:
    client = Scripted(plan_for(CHUTE))
    session = agent.run("lko_chute", 1, catalogue, client, tmp_path / "out")

    assert "exactly one kOS computer" in client.systems[0]
    offered = [tool["name"] for tool in client.tool_lists[0]]
    assert offered == ["list_parts", "part_info", "mission_phases", "analyse", "build", "kos_reference",
                       "write_script", "finish"]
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
    assert len(client.requests) == 7
    assert json.loads(client.requests[-1][-1]["content"])["script_path"].endswith("Test Rocket.ks")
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

    client = Pair([("mission_phases", {}), ("list_parts", {"role": "kos"})], plan_for(CHUTE)[2:])
    session = agent.run("lko_chute", 1, catalogue, client, tmp_path / "out")

    assert [entry["tool"] for entry in session.transcript][:2] == ["mission_phases", "list_parts"]
    answers = client.requests[1][-2:]
    assert [m["tool_call_id"] for m in answers] == ["pair_0", "pair_1"]
    assert json.loads(answers[0]["content"])["mission"] == "Orbit and return (parachute)"
    assert json.loads(answers[1]["content"])["count"] == 1
    assert session.finished


def test_a_refused_design_is_corrected_and_the_run_goes_on(catalogue: parts.Catalogue, tmp_path: Path) -> None:
    plan = [
        ("analyse", {"design": {**CHUTE, "inline": ["shield"]}}),
        ("analyse", {"design": CHUTE}),
        ("build", {"design": CHUTE, "name": "Orbiter"}),
        ("write_script", {"program": PROGRAM}),
        ("finish", {"summary": "Added the kOS computer."}),
    ]
    session = agent.run("lko_chute", 1, catalogue, Scripted(plan), tmp_path / "out")

    first, second = session.transcript[:2]
    assert first["result"]["ok"] is False and "carries no kOS computer" in first["result"]["problems"][0]
    assert second["result"]["ok"] is True
    assert session.finished and (tmp_path / "out" / "Orbiter.craft").is_file()


def test_a_wrongly_called_tool_is_answered_with_the_error(catalogue: parts.Catalogue, tmp_path: Path) -> None:
    client = Scripted([("list_parts", {"role": "laser"}), *plan_for(CHUTE)])
    session = agent.run("lko_chute", 1, catalogue, client, tmp_path / "out")

    wrong = session.transcript[0]["result"]
    assert wrong["error"].startswith("list_parts: $.role: ")
    assert session.tool_errors == 1 and session.finished
    assert json.loads(client.requests[1][-1]["content"]) == wrong


def test_a_model_that_stops_after_the_script_is_taken_at_its_word(catalogue: parts.Catalogue, tmp_path: Path) -> None:
    client = Scripted(plan_for(CHUTE)[:-1], text="The rocket is ready.")
    session = agent.run("lko_chute", 1, catalogue, client, tmp_path / "out")

    assert session.finished and not session.bench.done
    assert session.built is not None and session.script == PROGRAM
    assert session.turns == 7 and client.plan == []  # it answered in text instead of calling finish
    assert session.nudges == 0 and len(client.requests) == 7  # so it was never asked to carry on


def test_a_model_that_stops_early_is_nudged_twice_then_given_up_on(catalogue: parts.Catalogue, tmp_path: Path) -> None:
    client = Scripted([("mission_phases", {})])
    with pytest.raises(agent.AgentError, match="did not finish the design in 4 turns"):
        agent.run("lko_chute", 1, catalogue, client, tmp_path / "out")

    assert len(client.requests) == 4
    assert client.requests[2][-1] == {"role": "user", "content": agent._NUDGE}
    assert client.requests[3][-1] == {"role": "user", "content": agent._NUDGE}
    assert not (tmp_path / "out").exists()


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
    assert client.requests == []
    assert not (tmp_path / "out").exists()


def test_without_kos_installed_no_llm_is_called(install: Install, tmp_path: Path) -> None:
    client = Scripted(plan_for(CHUTE))
    with pytest.raises(agent.AgentError, match="kOS is not installed"):
        agent.run("lko_chute", 1, parts.load(install(kos=False)), client, tmp_path / "out")
    assert client.requests == []
