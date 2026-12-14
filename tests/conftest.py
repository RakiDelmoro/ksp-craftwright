"""Shared test doubles: a tiny synthetic KSP install, an LLM that replays a script, a fake game.

The synthetic install is written as real part configs and read with the real catalogue loader, so
the tests exercise the same path as a copied game folder without needing one. The fake game stands
in for kRPC only: the tools, the loops and the file writing are the real ones.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

import pytest

from craftwright import designtools, flighttools, settings
from craftwright.llm import Client, LlmError, Provider, ToolCall, ToolTurn

STUB = Provider("http://stub.invalid/v1", "scripted-model")


@pytest.fixture(autouse=True)
def own_settings_folder(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Every test gets its own settings folder, so no test can read or spend the real API key."""
    monkeypatch.setattr(settings, "default_home", lambda: tmp_path / "home")


@pytest.fixture(autouse=True)
def upgraded_launch_pad(monkeypatch: pytest.MonkeyPatch) -> None:
    """The synthetic parts are heavy (one tank holds 16 t), so the designs fit an upgraded pad's
    mass limit. The limit at its first level is tested in test_designtools."""
    monkeypatch.setattr(designtools, "PAD_MASS_LIMIT", 500.0)


class Scripted(Client):
    """An LLM that replays a list of tool calls, one per turn, then answers in plain text.

    ``plan`` is consumed as the turns go by; append to it between runs to script a second run
    (a flight after a design, say).
    """

    def __init__(self, plan: Iterable[tuple[str, dict[str, Any]]] = (), *, text: str = "I am done.",
                 silent_turns: int = 0, silent_at: Iterable[int] = ()) -> None:
        super().__init__(STUB)
        self.plan: list[tuple[str, dict[str, Any]]] = list(plan)
        self.text = text
        self.silent_turns = silent_turns  # plain-text answers to give before replaying the plan
        self.silent_at = set(silent_at)  # turn numbers that answer in prose regardless
        self.requests: list[list[dict[str, Any]]] = []  # the messages sent on each turn
        self.systems: list[str] = []
        self.tool_lists: list[list[dict[str, Any]]] = []  # the tools offered on each turn
        self.requirements: list[bool] = []  # whether each turn required a tool call

    def complete_tools(  # type: ignore[no-untyped-def]
        self, system, messages, tools, *, max_tokens=4096, temperature=0.2, require_tool_call=False
    ) -> ToolTurn:
        self.systems.append(system)
        self.requests.append([dict(m) for m in messages])
        self.tool_lists.append(list(tools))
        self.requirements.append(require_tool_call)
        if self.silent_turns:
            self.silent_turns -= 1
            message = {"role": "assistant", "content": "I will answer in prose."}
            return ToolTurn("I will answer in prose.", (), message)
        if len(self.requests) in self.silent_at:
            message = {"role": "assistant", "content": "Thinking in prose."}
            return ToolTurn("Thinking in prose.", (), message)
        if not self.plan:
            return ToolTurn(self.text, (), {"role": "assistant", "content": self.text})
        name, arguments = self.plan.pop(0)
        call_id = f"call_{len(self.requests)}"
        if isinstance(arguments, str):  # a tool call whose arguments were not valid JSON
            call = ToolCall(call_id, name, {},
                            problem=f"the arguments for tool {name!r} are not valid JSON; "
                                    "send one complete JSON object this time")
            raw = arguments
        else:
            call = ToolCall(call_id, name, arguments)
            raw = json.dumps(arguments)
        message = {
            "role": "assistant",
            "content": None,
            "tool_calls": [{"id": call.id, "type": "function",
                            "function": {"name": call.name, "arguments": raw}}],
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
    "battery": _stack("battery", mass=0.05, top=0.05, bottom=-0.05, body=_resource("ElectricCharge", 50)),
    "shield": _stack("shield", mass=0.1, top=0.02, bottom=-0.17, body=_resource("Ablator", 200)),
    "tank1": _stack("tank1", mass=0.5, top=1.0, bottom=-1.0,
                    body=_resource("LiquidFuel", 360) + _resource("Oxidizer", 440)),
    "tank2": _stack("tank2", mass=2.0, top=1.5, bottom=-1.5, top_size=2, bottom_size=2, bulkhead="size2",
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
def install(tmp_path: Path) -> Callable[[], Path]:
    """Writes a synthetic ``ksp-data`` folder and returns its path."""

    def build() -> Path:
        base = tmp_path / "ksp-data"
        parts_dir = base / "GameData" / "Squad" / "Parts"
        parts_dir.mkdir(parents=True, exist_ok=True)
        for name, text in _PARTS.items():
            (parts_dir / f"{name}.cfg").write_text(text, encoding="utf-8")
        (base / "GameData" / "Squad" / "Resources.cfg").write_text(RESOURCES, encoding="utf-8")
        return base

    return build


# ---- Designs that use the synthetic parts ------------------------------------------------------

LKO = {  # the "lko" mission: one stage to orbit
    "command": "pod",
    "inline": ["battery"],
    "surface": [{"part": "panel", "count": 4}, {"part": "antenna"}],
    "stages": [{"engine": "engine1", "tanks": ["tank1"] * 3, "phases": ["launch"]}],
}

CHUTE = {  # the "lko_chute" mission: orbit, re-enter behind a shield, land under a parachute
    "command": "pod",
    "top": ["chute"],
    "inline": ["shield"],
    "surface": [{"part": "panel", "count": 4}, {"part": "antenna"}],
    "stages": [{"engine": "engine1", "tanks": ["tank1"] * 3, "phases": ["launch", "landing", "parachute"]}],
}

LANDER = {  # the "lko_propulsive" mission: a booster and an upper stage that lands on its engine
    "command": "pod",
    "inline": ["shield"],
    "surface": [{"part": "panel", "count": 2}, {"part": "antenna"}, {"part": "leg", "count": 4, "on": "stage1"}],
    "stages": [
        {"engine": "engine1", "tanks": ["tank1"], "phases": ["landing"]},
        {"engine": "engine2", "tanks": ["tank2"] * 4, "phases": ["launch"]},
    ],
}


def plan_for(design: Mapping[str, Any], name: str = "Test Rocket") -> list[tuple[str, dict[str, Any]]]:
    """A script that designs and builds ``design`` without arguing with the tools."""
    return [
        ("mission_phases", {}),
        ("list_parts", {"role": "engine"}),
        ("analyse", {"design": dict(design)}),
        ("build", {"design": dict(design), "name": name}),
        ("finish", {"summary": "One stage and a chute."}),
    ]


# ---- A fake game (kRPC) -----------------------------------------------------------------------


class Enum:
    def __init__(self, name: str) -> None:
        self.name = name


_NO_VESSEL = object()  # tell the fakes apart from "no vessel at all"


class FakeNode:
    def __init__(self, ut: float, prograde: float, normal: float, radial: float, nodes: list["FakeNode"]) -> None:
        self.ut, self.prograde, self.normal, self.radial = ut, prograde, normal, radial
        self._nodes = nodes
        self.removed = False

    @property
    def delta_v(self) -> float:
        return (self.prograde**2 + self.normal**2 + self.radial**2) ** 0.5

    @property
    def remaining_delta_v(self) -> float:
        return self.delta_v

    @property
    def time_to(self) -> float:
        return self.ut - 1000.0

    def remove(self) -> None:
        self.removed = True
        self._nodes.remove(self)  # kRPC no longer lists a node that was removed


class Recorder:
    """What the game was asked to change, and what it refuses."""

    def __init__(self) -> None:
        self.writes: list[tuple[str, Any]] = []
        self.staged = 0
        self.refuse: str | None = None  # a message the game answers with, to test refusals

    def set(self, what: str, value: Any) -> None:
        if self.refuse:
            raise RuntimeError(self.refuse)
        self.writes.append((what, value))


class FakeControl:
    """kRPC's Control: the attributes the tools write are recorded, the rest are plain."""

    def __init__(self, rec: Recorder) -> None:
        self._rec = rec
        self._values: dict[str, tuple[str, Any]] = {
            "throttle": ("throttle", 0.0), "sas": ("sas", False), "sas_mode": ("sas_mode", Enum("stability_assist")),
            "legs": ("legs", False), "gear": ("gear", False), "parachutes": ("parachutes", False),
            "rcs": ("rcs", False), "brakes": ("brakes", False),
        }
        self.current_stage = 3
        self.nodes: list[FakeNode] = []

    def __getattr__(self, name: str) -> Any:
        values = self.__dict__["_values"]
        if name not in values:
            raise AttributeError(name)
        return values[name][1]

    def __setattr__(self, name: str, value: Any) -> None:
        if name not in self.__dict__.get("_values", {}):
            object.__setattr__(self, name, value)
            return
        what, _ = self._values[name]
        if what == "sas_mode":
            # The client sends kRPC's own enum when it is installed and the name when it is not;
            # the game holds a mode by name either way.
            value = Enum(getattr(value, "name", value))
        self._rec.set(what, value.name if what == "sas_mode" else value)
        self._values[name] = (what, value)

    def activate_next_stage(self) -> list[Any]:
        if self._rec.refuse:
            raise RuntimeError(self._rec.refuse)
        self._rec.staged += 1
        self.current_stage -= 1
        return []

    def add_node(self, ut: float, prograde: float, normal: float, radial: float) -> FakeNode:
        self._rec.set("node", (ut, prograde, normal, radial))
        node = FakeNode(ut, prograde, normal, radial, self.nodes)
        self.nodes.append(node)
        return node


class FakeAutoPilot:
    """kRPC's AutoPilot: plain attributes whose writes are recorded."""

    def __init__(self, rec: Recorder) -> None:
        self._rec = rec
        self._values = {"target_pitch": ("pitch", 0.0), "target_heading": ("heading", 0.0),
                        "target_roll": ("roll", 0.0), "engaged": ("engaged", False)}

    def __getattr__(self, name: str) -> Any:
        values = self.__dict__["_values"]
        if name not in values:
            raise AttributeError(name)
        return values[name][1]

    def __setattr__(self, name: str, value: Any) -> None:
        if name not in self.__dict__.get("_values", {}):
            object.__setattr__(self, name, value)
            return
        what, _ = self._values[name]
        self._rec.set(what, value)
        self._values[name] = (what, value)


class FakeFlight:
    mean_altitude = 12_345.6
    vertical_speed = 55.5
    horizontal_speed = 120.25
    speed = 132.5
    dynamic_pressure = 12.345
    g_force = 1.75
    atmosphere_density = 0.4
    pitch = 45.0
    heading = 90.0
    roll = 0.0


class FakeApproach:
    distance = 12_000_000.0
    time_to = 3_600.0
    relative_speed = 800.0


class FakeOrbit:
    body = type("B", (), {"name": "Kerbin"})()
    apoapsis_altitude = 80_000.0
    periapsis_altitude = 75_000.0
    eccentricity = 0.0123456
    inclination = 1.234
    time_to_apoapsis = 600.5
    time_to_periapsis = 1_200.25
    orbital_speed = 2_278.9

    def __init__(self, approach: FakeApproach | None = None) -> None:
        self.approach = approach if approach is not None else FakeApproach()
        self.asked: list[Any] = []  # the target orbits closest approach was asked for

    def next_closest_approach(self, target: Any) -> FakeApproach | None:
        self.asked.append(target)
        return self.approach


class FakeResources:
    names = ["LiquidFuel", "Oxidizer", "ElectricCharge"]

    def amount(self, name: str) -> float:
        return {"LiquidFuel": 180.0, "Oxidizer": 110.0, "ElectricCharge": 50.0}[name]

    def max(self, name: str) -> float:
        return {"LiquidFuel": 360.0, "Oxidizer": 440.0, "ElectricCharge": 0.0}[name]


class FakeVessel:
    met = 65.4321
    mass = 12.3456
    thrust = 240.0
    max_thrust = 480.0
    situation = Enum("pre_launch")

    def __init__(self, rec: Recorder, name: str = "Test Craft") -> None:
        self.name = name
        self.control = FakeControl(rec)
        self.auto_pilot = FakeAutoPilot(rec)
        self.orbit = FakeOrbit()
        self.resources = FakeResources()

    def flight(self, frame: Any = None) -> FakeFlight:
        return FakeFlight()


class FakeBody:
    def __init__(self, name: str) -> None:
        self.name = name
        self.orbit = object()  # kRPC's next_closest_approach takes the target's orbit


class FakeKrpc:
    def __init__(self, rec: Recorder) -> None:
        self._rec = rec
        self._paused = False

    @property
    def paused(self) -> bool:
        return self._paused

    @paused.setter
    def paused(self, value: bool) -> None:
        self._rec.set("paused", value)
        self._paused = value


class FakeSpaceCenter:
    ut = 1_000.0
    rails_warp_factor = 0
    physics_warp_factor = 0

    def __init__(self, rec: Recorder, vessel: Any) -> None:
        self._rec = rec
        self.active_vessel = vessel
        self.target_body: FakeBody | None = None
        self.target_vessel: Any = None
        self.bodies = {"Kerbin": FakeBody("Kerbin"), "Mun": FakeBody("Mun")}
        self.launched: list[tuple[str, bool]] = []

    def launch_vessel_from_vab(self, name: str, recover: bool = True) -> None:
        if self._rec.refuse:
            raise RuntimeError(self._rec.refuse)
        self.launched.append((name, recover))
        self.active_vessel = FakeVessel(self._rec, name)


class FakeConnection:
    def __init__(self, rec: Recorder | None = None, vessel: Any = _NO_VESSEL) -> None:
        self.rec = rec or Recorder()
        self.space_center = FakeSpaceCenter(self.rec, FakeVessel(self.rec) if vessel is _NO_VESSEL else vessel)
        self.krpc = FakeKrpc(self.rec)
        self.closed = False

    def close(self) -> None:
        self.closed = True


class FakeCancel:
    """What a fake ``Session.cancel`` is: a ``threading.Event`` whose wait moves the fake clock.

    ``watch`` adds an event that someone else owns (the web app gives a session its own, so that
    Stop ends a wait). A watched event that is set ends a wait as it begins.
    """

    def __init__(self, sleep: Callable[[float], None]) -> None:
        self._sleep = sleep
        self._set = False
        self._watched: list[Any] = []
        self.waits: list[float] = []
        self.on_wait: Callable[[], None] | None = None  # called as a wait begins

    def watch(self, stop: Any) -> None:
        self._watched.append(stop)

    def wait(self, seconds: float) -> bool:
        self.waits.append(seconds)
        if self.on_wait is not None:
            self.on_wait()
        if not self.is_set():
            self._sleep(seconds)
        return self.is_set()

    def is_set(self) -> bool:
        return self._set or any(stop.is_set() for stop in self._watched)

    def set(self) -> None:
        self._set = True


class FakeSession(flighttools.Session):
    """The real Session, whose ``cancel`` may be replaced without losing the fake game's clock.

    The web app gives a session its own ``threading.Event`` so that Stop ends a wait. The fake
    game measures a wait by what it is asked to sleep, so it has to keep using its own clock
    while also honouring the event it was given.
    """

    def __init__(self, connect: Callable[[], Any], clock: FakeCancel) -> None:
        self._clock = clock
        super().__init__(connect, cancel=clock)

    @property
    def cancel(self) -> FakeCancel:
        return self._clock

    @cancel.setter
    def cancel(self, value: Any) -> None:
        if value is not None and value is not self._clock:
            self._clock.watch(value)


class FakeGame:
    """A stand-in for kRPC: the connection, and a clock that only moves while a wait sleeps."""

    def __init__(self, vessel: Any = _NO_VESSEL) -> None:
        self.rec = Recorder()
        self.conn = FakeConnection(self.rec, vessel)
        self.slept: list[float] = []
        self.frozen = False  # True: the game does not simulate, so its clock stands still
        self.cancel = FakeCancel(self._sleep)
        self.session = FakeSession(lambda: self.conn, self.cancel)

    def _sleep(self, seconds: float) -> None:
        self.slept.append(seconds)
        if not self.frozen:
            self.conn.space_center.ut += seconds  # the game ran
