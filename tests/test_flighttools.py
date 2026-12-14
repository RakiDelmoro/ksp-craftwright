"""Flight tools: the LLM's controls for the running game, against a fake kRPC connection."""

from __future__ import annotations

import json
import subprocess
import sys
import textwrap
from typing import Any

import pytest

from craftwright import flighttools
from craftwright.flighttools import FlightError, Session, VesselLost
from conftest import FakeGame, FakeVessel, Recorder


@pytest.fixture()
def game() -> FakeGame:
    return FakeGame()


# ---- The tool list ----------------------------------------------------------------------------


def test_tool_definitions_are_well_formed() -> None:
    names = [t["name"] for t in Session().tools]
    assert names == ["status", "set_throttle", "stage", "set_sas", "set_autopilot", "set_parts", "add_maneuver_node",
                     "remove_maneuver_node", "wait", "set_time_warp", "set_target", "end_flight"]
    for tool in Session().tools:
        schema = tool["parameters"]
        assert schema["type"] == "object" and schema["additionalProperties"] is False
        assert isinstance(tool["description"], str) and tool["description"]
        assert set(schema["required"]) <= set(schema["properties"])
        json.dumps(tool)  # the whole definition must be JSON


def test_no_tool_can_damage_the_save_or_fly_another_craft(game: FakeGame) -> None:
    forbidden = ("save", "load", "revert", "quickload", "recover", "active_vessel", "game_scene", "launch", "close",
                 "secure", "expect", "set_paused")
    for tool in game.session.tools:
        assert not any(word in tool["name"] for word in forbidden), tool["name"]
    # Launching and making the vessel safe are methods for the player and the flight loop, not tools.
    for name in ("launch", "close", "secure", "expect", "set_paused"):
        with pytest.raises(FlightError, match="unknown tool"):
            game.session.call(name, {})
    source = open(flighttools.__file__, encoding="utf-8").read()
    for word in ("set_active_vessel", "game_scene", "quickload", "quicksave", "revert_to_launch", "recover_vessel",
                 "krpc.save", "space_center.save"):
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


def test_status_reads_the_vessel_and_writes_nothing(game: FakeGame) -> None:
    state = game.session.call("status", {})
    assert game.rec.writes == [] and game.rec.staged == 0
    assert state["vessel"] == "Test Craft" and state["situation"] == "pre_launch" and state["body"] == "Kerbin"
    assert state["altitude"] == 12_345.6 and state["vertical_speed"] == 55.5 and state["orbital_speed"] == 2_278.9
    assert state["apoapsis"] == 80_000.0 and state["stage"] == 3 and state["sas_mode"] == "stability_assist"
    assert state["fuel"] == {"LiquidFuel": 0.5, "Oxidizer": 0.25}  # a resource with no capacity is left out
    assert state["target"] is None and state["node"] is None and state["closest_approach"] is None
    for key, value in state.items():
        if key != "fuel":
            assert isinstance(value, (str, bool, int, float)) or value is None, key
    json.dumps(state)


def test_status_reports_the_target_node_and_closest_approach(game: FakeGame) -> None:
    sc = game.conn.space_center
    assert game.session.call("set_target", {"body": "mun"}) == {"target": "Mun"}
    state = game.session.call("status", {})
    assert state["target"] == "Mun"
    # kRPC computes the approach against the target's orbit, not against the target itself.
    assert sc.active_vessel.orbit.asked == [sc.bodies["Mun"].orbit]
    assert state["closest_approach"] == {"distance": 12_000_000.0, "time_to": 3_600.0, "relative_speed": 800.0}

    game.session.call("add_maneuver_node", {"ut": 1_500.0, "prograde": 300.0})
    assert game.session.call("status", {})["node"] == {"eta": 500.0, "remaining_delta_v": 300.0}
    assert game.session.call("remove_maneuver_node", {}) == {"removed": 1}
    assert game.session.call("status", {})["node"] is None


def test_a_closest_approach_that_never_happens_is_reported_as_none(game: FakeGame) -> None:
    sc = game.conn.space_center
    game.session.call("set_target", {"body": "Mun"})
    orbit = sc.active_vessel.orbit
    orbit.approach = None  # the orbits do not come within range
    assert game.session.call("status", {})["closest_approach"] is None
    orbit.approach = type("A", (), {"distance": float("nan"), "time_to": 0.0, "relative_speed": 0.0})()
    assert game.session.call("status", {})["closest_approach"] is None


def test_connect_happens_on_first_use_only() -> None:
    calls = []

    def connect() -> Any:
        calls.append(1)
        return FakeGame().conn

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

    with pytest.raises(FlightError, match="could not connect to KSP over kRPC"):
        Session(connect).call("status", {})


def test_no_active_vessel_is_reported() -> None:
    with pytest.raises(FlightError, match="no active vessel"):
        FakeGame(vessel=None).session.call("status", {})


# ---- controls ---------------------------------------------------------------------------------


def test_set_throttle(game: FakeGame) -> None:
    assert game.session.call("set_throttle", {"value": 0.75}) == {"throttle": 0.75}
    assert ("throttle", 0.75) in game.rec.writes
    for bad in ({"value": 1.5}, {"value": -0.1}, {"value": "full"}, {"value": True}, {"value": float("nan")},
                {"value": float("inf")}, {}):
        with pytest.raises(FlightError):
            game.session.call("set_throttle", bad)


def test_stage(game: FakeGame) -> None:
    assert game.session.call("stage", {}) == {"stage": 2}
    assert game.rec.staged == 1


def test_set_sas(game: FakeGame) -> None:
    assert game.session.call("set_sas", {"enabled": True, "mode": "prograde"}) == {"sas": True, "sas_mode": "prograde"}
    assert ("sas_mode", "prograde") in game.rec.writes and ("sas", True) in game.rec.writes
    assert game.session.call("set_sas", {"enabled": False})["sas"] is False
    with pytest.raises(FlightError, match="required"):
        game.session.call("set_sas", {"enabled": True})
    with pytest.raises(FlightError, match="is not one of"):
        game.session.call("set_sas", {"enabled": True, "mode": "sideways"})
    with pytest.raises(FlightError):
        game.session.call("set_sas", {"enabled": "yes"})


def test_the_sas_modes_are_the_ones_krpc_has() -> None:
    # kRPC's SASMode: stability_assist, maneuver, prograde, retrograde, normal, anti_normal, radial,
    # anti_radial, target, anti_target. "antinormal" and "radial_in" are kOS names and do not exist.
    assert set(flighttools.SAS_MODES) == {
        "stability_assist", "maneuver", "prograde", "retrograde", "normal", "anti_normal", "radial", "anti_radial",
        "target", "anti_target"}
    sas = next(t for t in Session().tools if t["name"] == "set_sas")
    assert list(flighttools.SAS_MODES) == sas["parameters"]["properties"]["mode"]["enum"]


def test_set_autopilot(game: FakeGame) -> None:
    assert game.session.call("set_autopilot", {"pitch": 45, "heading": 90}) == {
        "autopilot": True, "pitch": 45.0, "heading": 90.0, "roll": 0.0}
    assert ("pitch", 45.0) in game.rec.writes and ("heading", 90.0) in game.rec.writes
    assert ("engaged", True) in game.rec.writes
    assert game.session.call("set_autopilot", {"pitch": 0, "heading": 0, "engage": False}) == {"autopilot": False}
    with pytest.raises(FlightError):
        game.session.call("set_autopilot", {"pitch": 120, "heading": 0})
    with pytest.raises(FlightError):
        game.session.call("set_autopilot", {"pitch": 0})


def test_set_parts(game: FakeGame) -> None:
    assert game.session.call("set_parts", {"legs": True, "parachutes": False}) == {"legs": True, "parachutes": False}
    assert ("legs", True) in game.rec.writes and ("parachutes", False) in game.rec.writes
    assert game.session.call("set_parts", {"gear": True}) == {"gear": True}
    with pytest.raises(FlightError, match="at least one"):
        game.session.call("set_parts", {})
    with pytest.raises(FlightError):
        game.session.call("set_parts", {"legs": 1})


def test_maneuver_nodes(game: FakeGame) -> None:
    with pytest.raises(FlightError, match="no maneuver node"):
        game.session.call("remove_maneuver_node", {})
    result = game.session.call("add_maneuver_node", {"ut": 1_500.0, "prograde": 300.0, "normal": 40.0})
    assert result["delta_v"] == pytest.approx(302.65, abs=0.01)
    assert result["time_to"] == 500.0
    assert ("node", (1_500.0, 300.0, 40.0, 0.0)) in game.rec.writes
    with pytest.raises(FlightError):
        game.session.call("add_maneuver_node", {"prograde": 10.0})


def test_status_survives_maneuver_nodes_being_unavailable(game: FakeGame) -> None:
    class Exploding(list):
        def __iter__(self):  # what kRPC raises before the tracking station is upgraded
            raise RuntimeError("Maneuver node editing is not available")

    game.conn.space_center.active_vessel.control.nodes = Exploding()
    state = game.session.call("status", {})
    assert state["node"] is None
    assert "maneuver nodes are unavailable" in state["warning"]
    assert state["altitude"] == 12_345.6  # the rest of the state still comes back


def test_set_time_warp(game: FakeGame) -> None:
    assert game.session.call("set_time_warp", {"rails": 3}) == {"rails": 3, "physics": 0}
    assert game.conn.space_center.rails_warp_factor == 3
    game.session.call("set_time_warp", {"rails": 0, "physics": 0})
    assert game.conn.space_center.rails_warp_factor == 3  # a zero leaves the factor alone
    assert game.session.call("set_time_warp", {"physics": 2}) == {"rails": 3, "physics": 2}
    for bad in ({"rails": 8}, {"physics": 4}, {"rails": 2.5}):
        with pytest.raises(FlightError):
            game.session.call("set_time_warp", bad)


def test_set_target(game: FakeGame) -> None:
    sc = game.conn.space_center
    assert game.session.call("set_target", {"body": "mun"}) == {"target": "Mun"}
    assert sc.target_body.name == "Mun"
    assert game.session.call("set_target", {}) == {"target": None}
    assert sc.target_body is None and sc.target_vessel is None
    with pytest.raises(FlightError, match="no body"):
        game.session.call("set_target", {"body": "Pluto"})


def test_end_flight_stops_everything_else(game: FakeGame) -> None:
    assert game.session.call("end_flight", {"reason": "landed"}) == {"ended": True, "reason": "landed"}
    assert game.session.ended == "landed"
    for name, args in (("status", {}), ("stage", {}), ("set_throttle", {"value": 0}), ("wait", {"seconds": 1})):
        with pytest.raises(FlightError, match="the flight has ended"):
            game.session.call(name, args)
    with pytest.raises(FlightError):
        game.session.call("end_flight", {"reason": ""})


def test_unknown_tools_and_arguments(game: FakeGame) -> None:
    with pytest.raises(FlightError, match="unknown tool"):
        game.session.call("save_game", {})
    with pytest.raises(FlightError, match="unknown tool"):
        game.session.call("_status", {})
    with pytest.raises(FlightError, match=r"set_throttle: \$.fast: unexpected property"):
        game.session.call("set_throttle", {"value": 1, "fast": True})
    with pytest.raises(FlightError, match=r"set_throttle: \$.value: missing required property"):
        game.session.call("set_throttle", {})
    with pytest.raises(FlightError, match="below the minimum"):
        game.session.call("set_throttle", {"value": -0.1})


def test_a_game_refusal_becomes_a_flight_error(game: FakeGame) -> None:
    game.rec.refuse = "stage is locked"
    with pytest.raises(FlightError, match="stage is locked"):
        game.session.call("stage", {})
    with pytest.raises(FlightError, match="stage is locked"):
        game.session.call("set_throttle", {"value": 1})


def test_a_server_that_stopped_answering_says_why(game: FakeGame) -> None:
    game.rec.refuse = "A message from the server stalled for more than 30 seconds"
    with pytest.raises(FlightError, match="Pause the server when the game pauses"):
        game.session.call("set_throttle", {"value": 1})


# ---- Pause, wait and the game clock -----------------------------------------------------------


def test_pause_is_a_method_not_a_tool(game: FakeGame) -> None:
    assert "set_paused" not in [t["name"] for t in game.session.tools]
    assert game.session.paused is False
    game.session.set_paused(True)
    assert ("paused", True) in game.rec.writes and game.session.paused is True
    game.session.set_paused(False)
    assert game.session.paused is False
    game.rec.refuse = "cannot pause while under acceleration"
    with pytest.raises(FlightError, match="cannot pause"):
        game.session.set_paused(True)


def test_wait_lets_the_game_run_then_reports(game: FakeGame) -> None:
    state = game.session.call("wait", {"seconds": 5})
    assert game.slept == [5.0] and state["vessel"] == "Test Craft" and state["ut"] == 1_005.0
    assert "warning" not in state
    for bad in ({"seconds": 0}, {"seconds": 500}, {"seconds": "soon"}):
        with pytest.raises(FlightError):
            game.session.call("wait", bad)


def test_a_wait_while_paused_runs_the_game_and_pauses_it_again(game: FakeGame) -> None:
    game.session.set_paused(True)
    game.rec.writes.clear()
    game.session.call("wait", {"seconds": 2})
    assert game.rec.writes == [("paused", False), ("paused", True)]
    assert game.session.paused is True


def test_staging_while_paused_runs_the_game_for_a_moment(game: FakeGame) -> None:
    # kRPC returns from staging only once the game has processed the separation, which a paused
    # game never does; without this the engine would sit at the throttle that was set.
    game.session.set_paused(True)
    game.rec.writes.clear()
    assert game.session.call("stage", {}) == {"stage": 2}
    assert game.rec.writes == [("paused", False), ("paused", True)]


def test_a_wait_in_which_nothing_moved_says_so(game: FakeGame) -> None:
    game.frozen = True  # the game is not simulating
    state = game.session.call("wait", {"seconds": 3})
    assert state["ut"] == 1_000.0
    assert "Simulate in Background" in state["warning"]


def test_a_cancelled_wait_returns_at_once(game: FakeGame) -> None:
    game.cancel.set()
    state = game.session.call("wait", {"seconds": 60})
    assert game.slept == [] and "warning" not in state  # a wait that Stop cut short proves nothing


# ---- Which vessel is flown --------------------------------------------------------------------


def test_a_flight_is_fixed_to_one_vessel(game: FakeGame) -> None:
    assert game.session.expect("Test Craft") == "Test Craft"
    assert game.session.vessel_name == "Test Craft"
    with pytest.raises(VesselLost, match="the active vessel is 'Test Craft', not 'Other'"):
        game.session.expect("Other")
    assert game.session.vessel_name == "Test Craft"  # a wrong vessel is never adopted


def test_switching_vessel_ends_the_flight(game: FakeGame) -> None:
    game.session.expect("Test Craft")
    game.conn.space_center.active_vessel = FakeVessel(game.rec, "Other")
    with pytest.raises(VesselLost, match="the active vessel changed from 'Test Craft' to 'Other'"):
        game.session.call("status", {})
    with pytest.raises(VesselLost):
        game.session.call("set_throttle", {"value": 1})


def test_a_vessel_that_is_gone_ends_the_flight(game: FakeGame) -> None:
    game.session.expect("Test Craft")
    game.conn.space_center.active_vessel = None
    with pytest.raises(VesselLost, match="'Test Craft' is no longer in the game"):
        game.session.call("stage", {})


# ---- Launch -----------------------------------------------------------------------------------


def test_launch_puts_the_craft_on_the_pad_without_recovering_anything(game: FakeGame) -> None:
    assert game.session.launch("Test Rocket") == "Test Rocket"
    assert game.conn.space_center.launched == [("Test Rocket", False)]
    assert game.session.vessel_name == "Test Rocket"


def test_launch_onto_an_occupied_pad_says_what_to_do(game: FakeGame) -> None:
    game.rec.refuse = "Launch site not clear"
    with pytest.raises(FlightError, match="the launch pad already holds a vessel"):
        game.session.launch("Test Rocket")
    assert game.session.vessel_name is None


def test_launch_without_a_vessel_afterwards_is_an_error(game: FakeGame) -> None:
    # The game accepts the launch and then has nothing active (it was left in the space centre).
    def launch(name: str, recover: bool = True) -> None:
        game.conn.space_center.launched.append((name, recover))

    game.conn.space_center.launch_vessel_from_vab = launch  # type: ignore[method-assign]
    game.conn.space_center.active_vessel = None
    with pytest.raises(FlightError, match="the game reports no active vessel"):
        game.session.launch("Test Rocket")
    assert game.session.vessel_name is None


# ---- Making the vessel safe -------------------------------------------------------------------


def test_close_leaves_the_vessel_safe(game: FakeGame) -> None:
    game.session.expect("Test Craft")
    game.session.call("set_throttle", {"value": 1})
    game.session.call("set_autopilot", {"pitch": 80, "heading": 90})
    game.session.call("set_time_warp", {"rails": 4, "physics": 2})
    game.rec.writes.clear()

    assert game.session.close() == []
    # The autopilot is disengaged before SAS is turned on: the game refuses SAS while it is engaged.
    assert game.rec.writes == [
        ("engaged", False), ("throttle", 0.0), ("sas_mode", "stability_assist"), ("sas", True)]
    assert game.conn.space_center.rails_warp_factor == 0
    assert game.conn.space_center.physics_warp_factor == 0
    assert game.conn.closed and game.session.connected is False and game.session.vessel_name is None


def test_close_reports_what_it_could_not_do_and_still_tries_the_rest(game: FakeGame) -> None:
    game.session.expect("Test Craft")
    game.session.call("set_throttle", {"value": 1})
    game.rec.refuse = "the game is busy"
    failed = game.session.close()
    assert failed and all("the game is busy" in f for f in failed)
    assert any(f.startswith("set the throttle to 0") for f in failed)
    assert any(f.startswith("turn SAS on") for f in failed)


def test_a_flight_that_changed_nothing_leaves_the_game_alone(game: FakeGame) -> None:
    # Reading the vessel is not a change: there is nothing to undo, so nothing is written.
    game.session.expect("Test Craft")
    game.session.call("status", {})
    game.session.call("wait", {"seconds": 1})
    game.rec.writes.clear()
    assert game.session.close() is None
    assert game.rec.writes == [] and game.conn.closed


def test_nothing_to_make_safe_is_not_a_failure(game: FakeGame) -> None:
    assert game.session.close() is None  # no vessel was ever flown
    game.session.expect("Test Craft")
    game.conn.space_center.active_vessel = None  # destroyed, or the flight scene was left
    assert game.session.close() is None


def test_another_vessel_is_never_touched(game: FakeGame) -> None:
    game.session.expect("Test Craft")
    game.session.call("set_throttle", {"value": 1})
    other = FakeVessel(game.rec, "Other")
    game.conn.space_center.active_vessel = other
    game.rec.writes.clear()
    failed = game.session.close()
    assert failed == ["'Test Craft' is no longer the active vessel, so its engine could not be switched off; "
                      "whatever is active now was not touched"]
    assert game.rec.writes == [] and other.control.throttle == 0.0


def test_a_replaced_vessel_is_reported_even_when_nothing_was_changed(game: FakeGame) -> None:
    game.session.expect("Test Craft")
    game.conn.space_center.active_vessel = FakeVessel(game.rec, "Other")
    failed = game.session.close()
    assert failed == ["'Test Craft' is no longer the active vessel, so its engine could not be switched off; "
                      "whatever is active now was not touched"]
    assert game.rec.writes == []


def test_a_session_can_be_used_again_after_close(game: FakeGame) -> None:
    game.session.expect("Test Craft")
    game.session.close()
    game.conn.space_center.active_vessel = FakeVessel(game.rec, "Second")
    assert game.session.expect("Second") == "Second"
    assert game.session.call("status", {})["vessel"] == "Second"


def test_the_fake_game_records_only_what_the_tools_write() -> None:
    # Guards the doubles themselves: a plain attribute is not a recorded write.
    rec = Recorder()
    assert rec.writes == []
    rec.set("throttle", 1.0)
    assert rec.writes == [("throttle", 1.0)]
    rec.refuse = "no"
    with pytest.raises(RuntimeError):
        rec.set("throttle", 0.0)
