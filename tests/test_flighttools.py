"""Flight tools: the LLM's controls for the running game, against a fake kRPC connection."""

from __future__ import annotations

import json
import subprocess
import sys
import textwrap
from typing import Any

import pytest

from craftwright import flighttools
from craftwright.flighttools import FlightError, Session


# ---- A fake game ------------------------------------------------------------------------------


class Enum:
    def __init__(self, name: str) -> None:
        self.name = name


_NO_VESSEL = object()  # tell FakeConnection apart from "no vessel at all"


class FakeNode:
    def __init__(self, ut: float, prograde: float, normal: float, radial: float) -> None:
        self.ut, self.prograde, self.normal, self.radial = ut, prograde, normal, radial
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


class Recorder:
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
        self._rec.set(what, value)
        self._values[name] = (what, Enum(value) if what == "sas_mode" else value)

    def activate_next_stage(self) -> list[Any]:
        if self._rec.refuse:
            raise RuntimeError(self._rec.refuse)
        self._rec.staged += 1
        self.current_stage -= 1
        return []

    def add_node(self, ut: float, prograde: float, normal: float, radial: float) -> FakeNode:
        self._rec.set("node", (ut, prograde, normal, radial))
        node = FakeNode(ut, prograde, normal, radial)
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


class FakeOrbit:
    body = type("B", (), {"name": "Kerbin"})()
    apoapsis_altitude = 80_000.0
    periapsis_altitude = 75_000.0
    eccentricity = 0.0123456
    inclination = 1.234
    time_to_apoapsis = 600.5
    time_to_periapsis = 1_200.25
    orbital_speed = 2_278.9


class FakeResources:
    names = ["LiquidFuel", "Oxidizer", "ElectricCharge"]

    def amount(self, name: str) -> float:
        return {"LiquidFuel": 180.0, "Oxidizer": 110.0, "ElectricCharge": 50.0}[name]

    def max(self, name: str) -> float:
        return {"LiquidFuel": 360.0, "Oxidizer": 440.0, "ElectricCharge": 0.0}[name]


class FakeVessel:
    name = "Test Craft"
    met = 65.4321
    mass = 12.3456
    thrust = 240.0
    max_thrust = 480.0
    situation = Enum("pre_launch")

    def __init__(self, rec: Recorder) -> None:
        self.control = FakeControl(rec)
        self.auto_pilot = FakeAutoPilot(rec)
        self.orbit = FakeOrbit()
        self.resources = FakeResources()

    def flight(self, frame: Any = None) -> FakeFlight:
        return FakeFlight()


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
        self.target_body = None
        self.target_vessel = None
        self.bodies = {"Kerbin": type("B", (), {"name": "Kerbin"})(), "Mun": type("B", (), {"name": "Mun"})()}


class FakeConnection:
    def __init__(self, rec: Recorder | None = None, vessel: Any = _NO_VESSEL) -> None:
        self.rec = rec or Recorder()
        self.space_center = FakeSpaceCenter(self.rec, FakeVessel(self.rec) if vessel is _NO_VESSEL else vessel)
        self.krpc = FakeKrpc(self.rec)
        self.closed = False

    def close(self) -> None:
        self.closed = True


@pytest.fixture()
def game() -> tuple[Session, FakeConnection, list[float]]:
    conn = FakeConnection()
    slept: list[float] = []
    session = Session(lambda: conn, sleep=slept.append)
    return session, conn, slept


# ---- The tool list ----------------------------------------------------------------------------


def test_tool_definitions_are_well_formed() -> None:
    names = [t["name"] for t in flighttools.Session().tools]
    assert names == ["status", "set_throttle", "stage", "set_sas", "set_autopilot", "set_parts", "add_maneuver_node",
                     "remove_maneuver_node", "wait", "set_time_warp", "set_target", "end_flight"]
    for tool in flighttools.Session().tools:
        schema = tool["parameters"]
        assert schema["type"] == "object" and schema["additionalProperties"] is False
        assert isinstance(tool["description"], str) and tool["description"]
        assert set(schema["required"]) <= set(schema["properties"])
        json.dumps(tool)  # the whole definition must be JSON


def test_no_tool_can_damage_the_save() -> None:
    forbidden = ("save", "load", "revert", "quickload", "recover", "active_vessel", "game_scene", "launch_vessel")
    for tool in flighttools.Session().tools:
        assert not any(word in tool["name"] for word in forbidden)
    source = open(flighttools.__file__, encoding="utf-8").read()
    for word in ("launch_vessel", "set_active_vessel", "game_scene", "quickload", ".load(", "recover_vessel"):
        assert word not in source, word


def test_module_works_without_krpc_installed() -> None:
    code = textwrap.dedent("""
        import sys
        sys.modules["krpc"] = None  # from here on, importing krpc fails
        from craftwright import flighttools
        assert flighttools.Session().connected is False
        try:
            flighttools.Session().call("status", {})
        except flighttools.FlightError as exc:
            assert "krpc" in str(exc)
        else:
            raise AssertionError("a missing krpc must be reported as a FlightError")
    """)
    subprocess.run([sys.executable, "-c", code], check=True)


# ---- status -----------------------------------------------------------------------------------


def test_status_reads_the_vessel_and_writes_nothing(game: tuple[Session, FakeConnection, list[float]]) -> None:
    session, conn, _ = game
    state = session.call("status", {})
    assert conn.rec.writes == [] and conn.rec.staged == 0
    assert state["vessel"] == "Test Craft" and state["situation"] == "pre_launch" and state["body"] == "Kerbin"
    assert state["altitude"] == 12_345.6 and state["vertical_speed"] == 55.5 and state["orbital_speed"] == 2_278.9
    assert state["apoapsis"] == 80_000.0 and state["stage"] == 3 and state["sas_mode"] == "stability_assist"
    assert state["fuel"] == {"LiquidFuel": 0.5, "Oxidizer": 0.25}  # a resource with no capacity is left out
    for key, value in state.items():
        if key != "fuel":
            assert isinstance(value, (str, bool, int, float)), key
    json.dumps(state)


def test_connect_happens_on_first_use_only() -> None:
    calls = []

    def connect() -> FakeConnection:
        calls.append(1)
        return FakeConnection()

    session = Session(connect)
    assert session.connected is False and calls == []
    session.call("status", {})
    assert session.connected is True and calls == [1]
    session.call("status", {})
    assert calls == [1]
    session.close()
    assert session.connected is False


def test_a_game_that_is_not_running_is_reported() -> None:
    def connect() -> Any:
        raise ConnectionRefusedError("nothing on port 50000")

    with pytest.raises(FlightError, match="kRPC"):
        Session(connect).call("status", {})


def test_no_active_vessel_is_reported() -> None:
    conn = FakeConnection(vessel=None)
    with pytest.raises(FlightError, match="no active vessel"):
        Session(lambda: conn).call("status", {})


# ---- controls ---------------------------------------------------------------------------------


def test_set_throttle(game: tuple[Session, FakeConnection, list[float]]) -> None:
    session, conn, _ = game
    assert session.call("set_throttle", {"value": 0.75}) == {"throttle": 0.75}
    assert ("throttle", 0.75) in conn.rec.writes
    for bad in ({"value": 1.5}, {"value": -0.1}, {"value": "full"}, {"value": True}, {}):
        with pytest.raises(FlightError):
            session.call("set_throttle", bad)


def test_stage(game: tuple[Session, FakeConnection, list[float]]) -> None:
    session, conn, _ = game
    assert session.call("stage", {}) == {"stage": 2}
    assert conn.rec.staged == 1


def test_set_sas(game: tuple[Session, FakeConnection, list[float]]) -> None:
    session, conn, _ = game
    assert session.call("set_sas", {"enabled": True, "mode": "prograde"}) == {"sas": True, "sas_mode": "prograde"}
    assert ("sas_mode", "prograde") in conn.rec.writes and ("sas", True) in conn.rec.writes
    assert session.call("set_sas", {"enabled": False})["sas"] is False
    with pytest.raises(FlightError, match="required"):
        session.call("set_sas", {"enabled": True})
    with pytest.raises(FlightError, match="unknown mode"):
        session.call("set_sas", {"enabled": True, "mode": "sideways"})
    with pytest.raises(FlightError):
        session.call("set_sas", {"enabled": "yes"})


def test_set_autopilot(game: tuple[Session, FakeConnection, list[float]]) -> None:
    session, conn, _ = game
    assert session.call("set_autopilot", {"pitch": 45, "heading": 90}) == {"autopilot": True, "pitch": 45.0, "heading": 90.0, "roll": 0.0}
    assert ("pitch", 45.0) in conn.rec.writes and ("heading", 90.0) in conn.rec.writes and ("engaged", True) in conn.rec.writes
    assert session.call("set_autopilot", {"pitch": 0, "heading": 0, "engage": False}) == {"autopilot": False}
    with pytest.raises(FlightError):
        session.call("set_autopilot", {"pitch": 120, "heading": 0})
    with pytest.raises(FlightError):
        session.call("set_autopilot", {"pitch": 0})


def test_set_parts(game: tuple[Session, FakeConnection, list[float]]) -> None:
    session, conn, _ = game
    assert session.call("set_parts", {"legs": True, "parachutes": False}) == {"legs": True, "parachutes": False}
    assert ("legs", True) in conn.rec.writes and ("parachutes", False) in conn.rec.writes
    assert session.call("set_parts", {"gear": True}) == {"gear": True}
    with pytest.raises(FlightError, match="at least one"):
        session.call("set_parts", {})
    with pytest.raises(FlightError):
        session.call("set_parts", {"legs": 1})


def test_maneuver_nodes(game: tuple[Session, FakeConnection, list[float]]) -> None:
    session, conn, _ = game
    with pytest.raises(FlightError, match="no maneuver node"):
        session.call("remove_maneuver_node", {})
    result = session.call("add_maneuver_node", {"ut": 1_500.0, "prograde": 300.0, "normal": 40.0})
    assert result["delta_v"] == pytest.approx(302.65, abs=0.01)
    assert result["time_to"] == 500.0
    assert ("node", (1_500.0, 300.0, 40.0, 0.0)) in conn.rec.writes
    assert session.call("remove_maneuver_node", {}) == {"removed": 1}
    assert conn.space_center.active_vessel.control.nodes[0].removed is True
    with pytest.raises(FlightError):
        session.call("add_maneuver_node", {"prograde": 10.0})


def test_wait_sleeps_then_reports(game: tuple[Session, FakeConnection, list[float]]) -> None:
    session, _, slept = game
    state = session.call("wait", {"seconds": 5})
    assert slept == [5.0] and state["vessel"] == "Test Craft"
    for bad in ({"seconds": 0}, {"seconds": 500}, {"seconds": "soon"}):
        with pytest.raises(FlightError):
            session.call("wait", bad)


def test_set_time_warp(game: tuple[Session, FakeConnection, list[float]]) -> None:
    session, conn, _ = game
    assert session.call("set_time_warp", {"rails": 3}) == {"rails": 3, "physics": 0}
    assert ("rails", 3) not in conn.rec.writes  # the fake's plain attribute, not a recorder write
    assert conn.space_center.rails_warp_factor == 3
    session.call("set_time_warp", {"rails": 0, "physics": 0})
    assert conn.space_center.rails_warp_factor == 3  # a zero leaves the factor alone
    with pytest.raises(FlightError):
        session.call("set_time_warp", {"rails": 9})


def test_set_target(game: tuple[Session, FakeConnection, list[float]]) -> None:
    session, conn, _ = game
    assert session.call("set_target", {"body": "mun"}) == {"target": "Mun"}
    assert conn.space_center.target_body.name == "Mun"
    assert session.call("set_target", {}) == {"target": None}
    assert conn.space_center.target_body is None
    with pytest.raises(FlightError, match="no body"):
        session.call("set_target", {"body": "Pluto"})


def test_end_flight_stops_everything_else(game: tuple[Session, FakeConnection, list[float]]) -> None:
    session, _, _ = game
    assert session.call("end_flight", {"reason": "landed"}) == {"ended": True, "reason": "landed"}
    for name, args in (("status", {}), ("stage", {}), ("set_throttle", {"value": 0})):
        with pytest.raises(FlightError, match="the flight has ended"):
            session.call(name, args)
    with pytest.raises(FlightError):
        session.call("end_flight", {"reason": ""})


def test_unknown_tools_and_arguments(game: tuple[Session, FakeConnection, list[float]]) -> None:
    session, _, _ = game
    with pytest.raises(FlightError, match="unknown tool"):
        session.call("save_game", {})
    with pytest.raises(FlightError, match="unknown tool"):
        session.call("_status", {})
    with pytest.raises(FlightError, match="no argument named"):
        session.call("set_throttle", {"value": 1, "fast": True})
    with pytest.raises(FlightError, match="missing required"):
        session.call("set_throttle", {})


def test_a_game_refusal_becomes_a_flight_error(game: tuple[Session, FakeConnection, list[float]]) -> None:
    session, conn, _ = game
    conn.rec.refuse = "stage is locked"
    with pytest.raises(FlightError, match="stage is locked"):
        session.call("stage", {})
    with pytest.raises(FlightError, match="stage is locked"):
        session.call("set_throttle", {"value": 1})


# ---- pause (not a tool) -----------------------------------------------------------------------


def test_pause_is_a_method_not_a_tool(game: tuple[Session, FakeConnection, list[float]]) -> None:
    session, conn, _ = game
    assert "set_paused" not in [t["name"] for t in session.tools]
    assert "pause" not in [t["name"] for t in session.tools]
    assert session.paused is False
    session.set_paused(True)
    assert ("paused", True) in conn.rec.writes and session.paused is True
    session.set_paused(False)
    assert session.paused is False
    conn.rec.refuse = "cannot pause while under acceleration"
    with pytest.raises(FlightError, match="cannot pause"):
        session.set_paused(True)
