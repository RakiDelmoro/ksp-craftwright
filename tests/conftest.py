"""Shared fixtures: a tiny synthetic KSP install, and an LLM that replays a script.

The synthetic install is written as real part configs and read with the real catalogue loader, so
the tests exercise the same path as a copied game folder without needing one.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

import pytest

from craftwright.llm import Client, LlmError, Provider, ToolCall, ToolTurn

STUB = Provider("openai", "http://stub.invalid/v1", "scripted-model")


class Scripted(Client):
    """An LLM that replays a list of tool calls, one per turn, then answers in plain text.

    It stands in for the network only: the tools, the loop and the file writing are the real ones.
    """

    def __init__(self, plan: Iterable[tuple[str, dict[str, Any]]] = (), *, text: str = "I am done.") -> None:
        super().__init__(STUB)
        self.plan = list(plan)
        self.text = text
        self.requests: list[list[dict[str, Any]]] = []  # the messages sent on each turn
        self.systems: list[str] = []
        self.tool_lists: list[list[dict[str, Any]]] = []  # the tools offered on each turn

    def complete_tools(  # type: ignore[no-untyped-def]
        self, system, messages, tools, *, max_tokens=4096, temperature=0.2
    ) -> ToolTurn:
        self.systems.append(system)
        self.requests.append([dict(m) for m in messages])
        self.tool_lists.append(list(tools))
        if not self.plan:
            return ToolTurn(self.text, (), {"role": "assistant", "content": self.text})
        name, arguments = self.plan.pop(0)
        call = ToolCall(f"call_{len(self.requests)}", name, arguments)
        message = {
            "role": "assistant",
            "content": None,
            "tool_calls": [{"id": call.id, "type": "function",
                            "function": {"name": name, "arguments": json.dumps(arguments)}}],
        }
        return ToolTurn("", (call,), message)

    def tool_results(self, turn: ToolTurn, results: Sequence[Any]) -> list[dict[str, Any]]:
        return [{"role": "tool", "tool_call_id": c.id, "content": json.dumps(r)}
                for c, r in zip(turn.calls, results)]


class Broken(Scripted):
    """An LLM that cannot be reached."""

    def complete_tools(self, system, messages, tools, **kwargs):  # type: ignore[no-untyped-def]
        raise LlmError("connection refused")


# ---- The synthetic install --------------------------------------------------------------------

RESOURCES = """\
RESOURCE_DEFINITION
{
\tname = LiquidFuel
\tdensity = 0.005
}
RESOURCE_DEFINITION
{
\tname = Oxidizer
\tdensity = 0.005
}
RESOURCE_DEFINITION
{
\tname = ElectricCharge
\tdensity = 0
}
RESOURCE_DEFINITION
{
\tname = Ablator
\tdensity = 0.001
}
"""


def _module(name: str, **fields: Any) -> str:
    lines = "\tMODULE\n\t{\n\t\tname = " + name + "\n"
    for key, value in fields.items():
        lines += f"\t\t{key} = {value}\n"
    return lines + "\t}\n"


def _resource(name: str, amount: float) -> str:
    return f"\tRESOURCE\n\t{{\n\t\tname = {name}\n\t\tamount = {amount}\n\t\tmaxAmount = {amount}\n\t}}\n"


def _engine(thrust: float, isp_vac: float, isp_sl: float, gimbal: float | None = None) -> str:
    body = ("\tMODULE\n\t{\n\t\tname = ModuleEnginesFX\n"
            f"\t\tmaxThrust = {thrust}\n\t\tEngineType = LiquidFuel\n"
            "\t\tPROPELLANT\n\t\t{\n\t\t\tname = LiquidFuel\n\t\t\tratio = 0.9\n\t\t}\n"
            "\t\tPROPELLANT\n\t\t{\n\t\t\tname = Oxidizer\n\t\t\tratio = 1.1\n\t\t}\n"
            f"\t\tatmosphereCurve\n\t\t{{\n\t\t\tkey = 0 {isp_vac}\n\t\t\tkey = 1 {isp_sl}\n\t\t}}\n\t}}\n")
    if gimbal is not None:
        body += _module("ModuleGimbal", gimbalRange=gimbal)
    return body


def _stack(name: str, *, mass: float, top: float | None = None, bottom: float | None = None,
           top_size: int = 1, bottom_size: int = 1, rules: str = "1,0,1,1,0",
           bulkhead: str = "size1", body: str = "") -> str:
    """A part config with stack nodes ``top`` and ``bottom`` metres along its axis."""
    nodes = ""
    if top is not None:
        nodes += f"\tnode_stack_top = 0, {top}, 0, 0, 1, 0, {top_size}\n"
    if bottom is not None:
        nodes += f"\tnode_stack_bottom = 0, {bottom}, 0, 0, -1, 0, {bottom_size}\n"
    return (f"PART\n{{\n\tname = {name}\n\ttitle = {name}\n\tmass = {mass}\n\tcost = 100\n"
            f"\trescaleFactor = 1\n\tattachRules = {rules}\n\tbulkheadProfiles = {bulkhead}\n{nodes}{body}}}\n")


def _surface(name: str, *, mass: float, body: str = "") -> str:
    return (f"PART\n{{\n\tname = {name}\n\ttitle = {name}\n\tmass = {mass}\n\tcost = 100\n\trescaleFactor = 1\n"
            f"\tattachRules = 0,1,0,0,0\n\tbulkheadProfiles = srf\n\tnode_attach = 0, 0, 0, 1, 0, 0\n{body}}}\n")


_PARTS: dict[str, str] = {
    "pod": _stack("pod", mass=0.8, top=0.6, bottom=-0.4, body="\tCrewCapacity = 1\n" + _module("ModuleCommand")),
    "chute": _stack("chute", mass=0.1, bottom=-0.1, rules="1,0,0,1,0",
                    body=_module("ModuleParachute", fullyDeployedDrag=500, semiDeployedDrag=1,
                                 minAirPressureToOpen=0.04, deployAltitude=1000, semiDeploymentSpeed=6,
                                 chuteMaxTemp=2500)),
    "kos": _stack("kos", mass=0.12, top=0.17, bottom=-0.17,
                  body=_module("kOSProcessor", diskSpace=500) + _resource("ElectricCharge", 5)),
    "shield": _stack("shield", mass=0.1, top=0.02, bottom=-0.17, body=_resource("Ablator", 200)),
    "tank1": _stack("tank1", mass=0.5, top=1.0, bottom=-1.0,
                    body=_resource("LiquidFuel", 360) + _resource("Oxidizer", 440)),
    "tank2": _stack("tank2", mass=2.0, top=2.0, bottom=-2.0, top_size=2, bottom_size=2, bulkhead="size2",
                    body=_resource("LiquidFuel", 1440) + _resource("Oxidizer", 1760)),
    "engine1": _stack("engine1", mass=0.5, top=0.0, bottom=-1.0, body=_engine(300, 345, 250, gimbal=4)),
    "engine2": _stack("engine2", mass=6.0, top=0.0, bottom=-1.5, top_size=2, bottom_size=2, bulkhead="size2",
                      body=_engine(1500, 310, 285, gimbal=2)),
    "puff": _stack("puff", mass=0.3, top=0.0, bottom=-0.8, body=_engine(30, 300, 260, gimbal=3)),
    "nogimbal": _stack("nogimbal", mass=0.5, top=0.0, bottom=-1.0, body=_engine(300, 345, 250)),
    "adapter": _stack("adapter", mass=0.2, top=0.2, bottom=-0.2, top_size=1, bottom_size=2,
                      bulkhead="size1,size2"),
    "decoupler1": _stack("decoupler1", mass=0.05, top=0.05, bottom=-0.05,
                         body=_module("ModuleDecouple", explosiveNodeID="top", ejectionForce=50,
                                      stageOffset=1, childStageOffset=1)),
    "decoupler2": _stack("decoupler2", mass=0.1, top=0.05, bottom=-0.05, top_size=2, bottom_size=2,
                         bulkhead="size2",
                         body=_module("ModuleDecouple", explosiveNodeID="top", ejectionForce=50,
                                      stageOffset=1, childStageOffset=1)),
    "panel": _surface("panel", mass=0.005, body=_module("ModuleDeployableSolarPanel", chargeRate=1.5)),
    "antenna": _surface("antenna", mass=0.005, body=_module("ModuleDataTransmitter", antennaPower=1000000000)),
    "leg": _surface("leg", mass=0.05, body=_module("ModuleLandingLeg")),
}


@pytest.fixture()
def install(tmp_path: Path) -> Callable[..., Path]:
    """Writes a synthetic ``ksp-data`` folder and returns its path; ``install(kos=False)`` leaves kOS out."""

    def build(*, kos: bool = True) -> Path:
        base = tmp_path / "ksp-data"
        parts_dir = base / "GameData" / "Squad" / "Parts"
        parts_dir.mkdir(parents=True, exist_ok=True)
        for name, text in _PARTS.items():
            if name == "kos" and not kos:
                continue
            (parts_dir / f"{name}.cfg").write_text(text, encoding="utf-8")
        (base / "GameData" / "Squad" / "Resources.cfg").write_text(RESOURCES, encoding="utf-8")
        return base

    return build


# ---- Designs that use the synthetic parts ------------------------------------------------------

LKO = {  # the "lko" mission: one stage to orbit
    "command": "pod",
    "inline": ["kos"],
    "surface": [{"part": "panel", "count": 4}, {"part": "antenna"}],
    "stages": [{"engine": "engine1", "tanks": ["tank1"] * 3, "phases": ["launch"]}],
}

CHUTE = {  # the "lko_chute" mission: orbit, re-enter behind a shield, land under a parachute
    "command": "pod",
    "top": ["chute"],
    "inline": ["kos", "shield"],
    "surface": [{"part": "panel", "count": 4}, {"part": "antenna"}],
    "stages": [{"engine": "engine1", "tanks": ["tank1"] * 3, "phases": ["launch", "landing", "parachute"]}],
}

LANDER = {  # the "lko_propulsive" mission: a booster and an upper stage that lands on its engine
    "command": "pod",
    "inline": ["kos", "shield"],
    "surface": [{"part": "panel", "count": 2}, {"part": "antenna"}, {"part": "leg", "count": 4, "on": "stage1"}],
    "stages": [
        {"engine": "engine1", "tanks": ["tank1"], "phases": ["landing"]},
        {"engine": "engine2", "tanks": ["tank2"] * 4, "phases": ["launch"]},
    ],
}

PROGRAM = """\
wait until ship:unpacked.
lock throttle to 1.
stage.
until ship:altitude > 1000 { print ship:altitude. }
lock throttle to 0.
unlock throttle.
unlock steering.
"""


def plan_for(design: Mapping[str, Any], name: str = "Test Rocket") -> list[tuple[str, dict[str, Any]]]:
    """A script that designs, builds and flies ``design`` without arguing with the tools."""
    return [
        ("mission_phases", {}),
        ("list_parts", {"role": "kos"}),
        ("analyse", {"design": dict(design)}),
        ("build", {"design": dict(design), "name": name}),
        ("kos_reference", {}),
        ("write_script", {"program": PROGRAM}),
        ("finish", {"summary": "One stage and a chute."}),
    ]
