"""Design tools: what the LLM calls, and what each call refuses.

The parts come from a synthetic install written as real part configs (see ``conftest``), so the
catalogue loader, the arithmetic, the placement and the craft writer are the production ones.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any, Callable

import pytest

from craftwright import craft as craftmod
from craftwright import missions, parts
from craftwright.designtools import Bench, DesignToolError
from conftest import CHUTE, LANDER, PROGRAM

Install = Callable[..., Path]


@pytest.fixture()
def bench(install: Install, tmp_path: Path) -> Bench:
    return Bench(parts.load(install()), missions.preset("lko_propulsive"), 1, tmp_path / "out")


def with_(design: dict[str, Any], **changes: Any) -> dict[str, Any]:
    return {**copy.deepcopy(design), **changes}


# ---- The tool list ----------------------------------------------------------------------------


def test_every_tool_is_a_well_formed_json_schema(bench: Bench) -> None:
    names = [t["name"] for t in bench.tools]
    assert names == ["list_parts", "part_info", "mission_phases", "analyse", "build", "kos_reference",
                     "write_script", "finish"]
    for tool in bench.tools:
        schema = tool["parameters"]
        assert schema["type"] == "object" and schema["additionalProperties"] is False
        assert tool["description"]
        assert set(schema.get("required", ())) <= set(schema["properties"])
        json.dumps(tool)


def test_a_tool_must_be_called_by_its_schema(bench: Bench) -> None:
    with pytest.raises(DesignToolError, match="unknown tool"):
        bench.call("design_rocket", {})
    with pytest.raises(DesignToolError, match="not one of"):
        bench.call("list_parts", {"role": "laser"})
    with pytest.raises(DesignToolError, match="part"):
        bench.call("part_info", {})
    with pytest.raises(DesignToolError, match="design"):
        bench.call("analyse", {})
    with pytest.raises(DesignToolError, match="unexpected property"):
        bench.call("mission_phases", {"mission": "lko"})  # the bench already knows the mission
    with pytest.raises(DesignToolError, match="no part named"):
        bench.call("part_info", {"part": "warpDrive"})


# ---- Looking parts up -------------------------------------------------------------------------


def test_list_parts_filters_by_role_and_diameter(bench: Bench) -> None:
    engines = bench.call("list_parts", {"role": "engine"})
    assert {p["name"] for p in engines["parts"]} == {"engine1", "engine2", "nogimbal", "puff"}
    assert engines["count"] == 4
    wide = bench.call("list_parts", {"role": "tank", "diameter_m": 2.5})
    assert [p["name"] for p in wide["parts"]] == ["tank2"]
    assert wide["parts"][0]["propellant_t"] == 16.0  # (1440 + 1760) x 0.005 t
    assert bench.call("list_parts", {"role": "tank", "diameter_m": 3.75}) == {"role": "tank", "count": 0, "parts": []}
    assert len(bench.call("list_parts", {"role": "engine", "limit": 1})["parts"]) == 1


def test_list_parts_engines_carry_the_numbers_a_design_needs(bench: Bench) -> None:
    engine = next(p for p in bench.call("list_parts", {"role": "engine"})["parts"] if p["name"] == "engine1")
    assert engine["thrust_vac_kN"] == 300.0
    assert engine["thrust_sl_kN"] == pytest.approx(217.4, abs=0.1)
    assert (engine["isp_vac_s"], engine["isp_sl_s"]) == (345, 250)
    assert engine["gimbal_deg"] == 4.0 and engine["throttleable"] is True
    assert (engine["top_diameter_m"], engine["bottom_diameter_m"]) == (1.25, 1.25)


def test_the_kos_computer_is_listed_with_its_disk_size(bench: Bench) -> None:
    (kos,) = bench.call("list_parts", {"role": "kos"})["parts"]
    assert kos["name"] == "kos" and kos["kos"] == {"disk_bytes": 500}


def test_part_info_gives_nodes_and_attach_rules(bench: Bench) -> None:
    info = bench.call("part_info", {"part": "engine2"})
    assert info["nodes"]["top"] == {"diameter_m": 2.5, "y_m": 0.0, "direction": [0.0, 1.0, 0.0]}
    assert info["nodes"]["bottom"]["diameter_m"] == 2.5 and info["nodes"]["bottom"]["y_m"] == -1.5
    assert info["attach_rules"]["can_stack_onto_another"] is True
    assert info["attach_rules"]["accepts_a_part_on_its_surface"] is True
    assert "ModuleEnginesFX" in info["modules"] and info["engine_modes"][0]["isp_vac"] == 310.0
    assert info["resources"] == {}


def test_mission_phases_lists_the_flight_in_order(bench: Bench) -> None:
    info = bench.call("mission_phases", {})
    assert info["mission"] == "Orbit and land (propulsive)"
    assert info["needs"] == ["antenna", "heat_shield", "legs", "solar"] and info["landing"] == "propulsive"
    assert [p["name"] for p in info["phases"]] == ["launch", "landing"]
    assert info["phases"][0]["min_twr"] == 1.3 and info["phases"][0]["isp"] == "avg"
    assert info["phases"][1]["min_twr"] == 2.0 and info["phases"][1]["twr_body"] == "Kerbin"
    assert info["total_delta_v"] == info["phases"][0]["delta_v"] + info["phases"][1]["delta_v"]


# ---- Analyse ----------------------------------------------------------------------------------


def test_a_good_design_analyses_clean(bench: Bench) -> None:
    report = bench.call("analyse", {"design": LANDER})
    assert report["ok"] is True and report["problems"] == [] and report["notes"] == []
    assert report["kos"] == {"part": "kos", "disk_bytes": 500}
    upper, booster = report["stages"]
    assert (upper["stage"], upper["engine"], upper["phases"][0]["name"]) == (1, "engine1", "landing")
    assert upper["delta_v"] >= upper["required"] and upper["phases"][0]["twr"] >= 2.0
    assert upper["adapters"] == ["adapter"] and upper["decoupler_below"] == "decoupler2"  # widened to the booster
    assert booster["delta_v"] >= booster["required"] and booster["phases"][0]["twr"] >= 1.3
    assert report["total_delta_v"] == upper["delta_v"] + booster["delta_v"]
    assert report["mission_delta_v"] == round(missions.preset("lko_propulsive").total_delta_v)
    assert report["part_count"] == 19
    assert booster["wet_mass_t"] > upper["wet_mass_t"]  # the upper stage is the booster's payload
    assert booster["payload_t"] == pytest.approx(upper["wet_mass_t"], abs=0.01)  # the decoupler stays below
    assert booster["dry_mass_t"] == pytest.approx(4 * 2.0 + 6.0 + bench.catalogue["decoupler2"].mass, abs=0.01)
    assert report["wet_mass_t"] == pytest.approx(booster["wet_mass_t"], abs=0.01)  # the whole craft, wet


def test_analyse_writes_nothing(bench: Bench, tmp_path: Path) -> None:
    bench.call("analyse", {"design": LANDER})
    assert not (tmp_path / "out").exists()


def test_a_stage_short_of_delta_v_is_refused(bench: Bench) -> None:
    thin = with_(LANDER, stages=[LANDER["stages"][0], {**LANDER["stages"][1], "tanks": ["tank2"] * 3}])
    report = bench.call("analyse", {"design": thin})
    assert report["ok"] is False
    assert any("stage2 delivers" in p and "need 3760" in p for p in report["problems"])


def test_a_stage_with_too_little_thrust_is_refused(bench: Bench) -> None:
    weak = with_(LANDER, stages=[{**LANDER["stages"][0], "engine": "puff"}, LANDER["stages"][1]])
    report = bench.call("analyse", {"design": weak})
    assert report["ok"] is False
    assert any("stage1: landing starts with thrust-to-weight" in p for p in report["problems"])


def test_a_landing_stage_needs_an_engine_that_throttles_and_gimbals(bench: Bench) -> None:
    stiff = with_(LANDER, stages=[{**LANDER["stages"][0], "engine": "nogimbal"}, LANDER["stages"][1]])
    report = bench.call("analyse", {"design": stiff})
    assert report["ok"] is False
    assert any("throttles and gimbals" in p for p in report["problems"])


def test_phases_must_cover_the_mission_once_and_in_order(bench: Bench) -> None:
    missing = with_(LANDER, stages=[{**LANDER["stages"][0], "phases": ["launch"]}, LANDER["stages"][1]])
    assert any("no stage flies landing" in p for p in bench.call("analyse", {"design": missing})["problems"])
    twice = with_(LANDER, stages=[LANDER["stages"][0], {**LANDER["stages"][1], "phases": ["launch", "landing"]}])
    assert any("landing is flown more than once" in p for p in bench.call("analyse", {"design": twice})["problems"])
    swapped = with_(LANDER, stages=[{**LANDER["stages"][0], "phases": ["launch"]},
                                    {**LANDER["stages"][1], "phases": ["landing"]}])
    assert any("mission order" in p for p in bench.call("analyse", {"design": swapped})["problems"])
    unknown = with_(LANDER, stages=[{**LANDER["stages"][0], "phases": ["landing", "barbecue"]}, LANDER["stages"][1]])
    assert any("no phase named 'barbecue'" in p for p in bench.call("analyse", {"design": unknown})["problems"])


def test_a_stage_cannot_get_narrower_going_down(bench: Bench) -> None:
    inverted = with_(LANDER, stages=[{**LANDER["stages"][1], "phases": ["landing"]},
                                     {**LANDER["stages"][0], "phases": ["launch"]}])
    report = bench.call("analyse", {"design": inverted})
    assert report["ok"] is False
    assert any("cannot get narrower going down" in p for p in report["problems"])


def test_only_fuel_tanks_go_in_a_stage(bench: Bench) -> None:
    odd = with_(LANDER, stages=[LANDER["stages"][0], {**LANDER["stages"][1], "tanks": ["tank2", "adapter", "tank2"]}])
    assert any("adapter is not a fuel tank" in p for p in bench.call("analyse", {"design": odd})["problems"])


def test_unknown_parts_and_a_wrong_command_part_are_named(bench: Bench) -> None:
    report = bench.call("analyse", {"design": with_(LANDER, command="teapot")})
    assert report == {"ok": False, "problems": ["no command part named 'teapot'"]}
    report = bench.call("analyse", {"design": with_(LANDER, stages=[{**LANDER["stages"][0], "engine": "warp"},
                                                                    {**LANDER["stages"][1], "tanks": ["tank2", "void"]}])})
    assert any("stage1 engine: no part named 'warp'" in p for p in report["problems"])
    assert any("stage2 tank: no part named 'void'" in p for p in report["problems"])
    report = bench.call("analyse", {"design": with_(LANDER, inline=["kos", "shield", "kos"])})
    assert any("carries 2 kOS computers" in p for p in report["problems"])


def test_a_command_part_must_carry_the_crew(bench: Bench) -> None:
    three = Bench(bench.catalogue, missions.preset("lko_propulsive"), 3, bench.out)
    report = three.call("analyse", {"design": LANDER})
    assert any("pod carries 1 kerbals, the mission needs 3" in p for p in report["problems"])


def test_a_stack_that_cannot_be_placed_is_reported_not_raised(bench: Bench) -> None:
    # A part that has no node where the stack needs one: the arithmetic adds up, the craft does not fit.
    loose = with_(LANDER, inline=["kos", "shield", "panel"])
    report = bench.call("analyse", {"design": loose})
    assert report["ok"] is False and report["problems"]


# ---- The kOS computer -------------------------------------------------------------------------


def test_a_craft_without_a_kos_computer_is_refused(bench: Bench) -> None:
    report = bench.call("analyse", {"design": with_(LANDER, inline=["shield"])})
    assert report["ok"] is False and report["kos"] is None
    assert any("carries no kOS computer" in p for p in report["problems"])


def test_a_kos_computer_on_a_jettisoned_stage_is_refused(bench: Bench) -> None:
    on_booster = with_(LANDER, inline=["shield"],
                       surface=[*LANDER["surface"], {"part": "kos", "on": "stage2"}])
    report = bench.call("analyse", {"design": on_booster})
    assert report["ok"] is False and report["kos"] is None
    assert any("is on the surface of stage2, which is jettisoned" in p for p in report["problems"])


def test_a_kos_computer_on_the_top_stage_is_kept(bench: Bench) -> None:
    on_lander = with_(LANDER, inline=["shield"], surface=[*LANDER["surface"], {"part": "kos", "on": "stage1"}])
    assert bench.call("analyse", {"design": on_lander})["kos"] == {"part": "kos", "disk_bytes": 500}


def test_without_kos_installed_every_design_is_refused(install: Install, tmp_path: Path) -> None:
    bench = Bench(parts.load(install(kos=False)), missions.preset("lko_propulsive"), 1, tmp_path / "out")
    assert bench.call("list_parts", {"role": "kos"}) == {"role": "kos", "count": 0, "parts": []}
    report = bench.call("analyse", {"design": with_(LANDER, inline=["shield"])})
    assert report["ok"] is False
    assert report["problems"] == [
        "kOS is not installed: the parts list has no kOS computer, so no craft could run a flight "
        "script; install kOS in the game and rebuild the parts list"
    ]


# ---- Notes, not problems ----------------------------------------------------------------------


def test_what_the_mission_needs_is_a_note_when_it_is_missing(bench: Bench) -> None:
    bare = with_(LANDER, surface=[])
    report = bench.call("analyse", {"design": bare})
    assert report["ok"] is True and report["problems"] == []
    assert report["notes"] == [
        "the mission needs legs and no part that stays with the craft provides it",
        "the mission needs solar and no part that stays with the craft provides it",
        "the mission needs antenna and no part that stays with the craft provides it",
    ]


# ---- Build ------------------------------------------------------------------------------------


def test_build_writes_a_craft_that_re_reads_and_checks(bench: Bench, tmp_path: Path) -> None:
    report = bench.call("build", {"design": LANDER, "name": "Test Rocket"})
    assert report["ok"] is True, report["problems"]
    path = Path(report["craft_path"])
    assert path == tmp_path / "out" / "Test Rocket.craft" and path.is_file()
    assert report["craft_name"] == "Test Rocket" and report["part_count"] == 19

    back = craftmod.read(path.read_text(encoding="utf-8"))
    assert back.name == "Test Rocket" and len(back.parts) == 19
    assert craftmod.check(back, bench.catalogue) == []
    assert sorted(p.name for p in back.parts) == sorted(report["parts"])

    # The one kOS computer boots the script named after the craft.
    assert [p.boot_file for p in back.parts if p.name == "kos"] == ["/boot/Test Rocket.ks"]
    assert sum(1 for p in back.parts if p.boot_file) == 1


def test_build_numbers_the_stages_in_flight_order(bench: Bench) -> None:
    report = bench.call("build", {"design": LANDER})
    assert [(row["press"], row["ignites_engines"], row["decouples"]) for row in report["staging"]] == [
        (1, ["engine2"], []),  # the booster lights first
        (2, ["engine1"], ["decoupler2"]),  # then the upper stage lights and the booster leaves
    ]
    assert report["staging"][0]["stage_number"] == 1 and report["staging"][1]["stage_number"] == 0


def test_build_puts_the_parachutes_in_the_last_stage(install: Install, tmp_path: Path) -> None:
    bench = Bench(parts.load(install()), missions.preset("lko_chute"), 1, tmp_path / "out")
    report = bench.call("build", {"design": CHUTE})
    assert report["ok"] is True, report["problems"]
    assert [(row["press"], row["ignites_engines"], row["deploys_parachutes"]) for row in report["staging"]] == [
        (1, ["engine1"], []), (2, [], ["chute"]),
    ]


def test_build_writes_nothing_when_the_design_has_problems(bench: Bench, tmp_path: Path) -> None:
    report = bench.call("build", {"design": with_(LANDER, inline=["shield"])})
    assert report["ok"] is False and report["kos"] is None
    assert not (tmp_path / "out").exists() and bench.built is None


@pytest.mark.parametrize("name", ["a/b", "a\\b", "trailing.", "  .", "-lead", "x" * 61, "no{brace", "no//comment"])
def test_a_craft_name_that_cannot_be_a_file_name_is_refused(bench: Bench, name: str, tmp_path: Path) -> None:
    report = bench.call("build", {"design": LANDER, "name": name})
    assert report["ok"] is False and "cannot be used" in report["problems"][0]
    assert not (tmp_path / "out").exists()


def test_a_craft_name_is_trimmed(bench: Bench, tmp_path: Path) -> None:
    assert bench.call("build", {"design": LANDER, "name": "  Test Rocket  "})["craft_name"] == "Test Rocket"
    assert (tmp_path / "out" / "Test Rocket.craft").is_file()


def test_a_craft_keeps_its_name_once_it_is_built(bench: Bench, tmp_path: Path) -> None:
    bench.call("build", {"design": LANDER, "name": "Test Rocket"})
    assert bench.call("build", {"design": LANDER})["craft_name"] == "Test Rocket"  # a blank name keeps the last one
    assert bench.call("write_script", {"program": PROGRAM})["script_path"] == str(tmp_path / "out" / "Test Rocket.ks")


def test_a_fresh_bench_is_named_after_the_mission_and_crew(bench: Bench, tmp_path: Path) -> None:
    report = bench.call("build", {"design": LANDER})
    assert report["craft_name"] == "lko_propulsive_crew1"
    assert (tmp_path / "out" / "lko_propulsive_crew1.craft").is_file()


# ---- The flight script ------------------------------------------------------------------------


def test_kos_reference_is_the_checker_s_reference(bench: Bench) -> None:
    from craftwright import kossyntax

    assert bench.call("kos_reference", {}) == {"reference": kossyntax.REFERENCE}
    assert "wait until ship:unpacked." in kossyntax.REFERENCE


def test_write_script_needs_a_built_craft(bench: Bench, tmp_path: Path) -> None:
    result = bench.call("write_script", {"program": PROGRAM})
    assert result == {"ok": False, "errors": ["build the craft first"], "warnings": []}
    assert not (tmp_path / "out").exists()


def test_write_script_writes_a_clean_program_next_to_the_craft(bench: Bench, tmp_path: Path) -> None:
    built = bench.call("build", {"design": LANDER, "name": "Test Rocket"})
    result = bench.call("write_script", {"program": PROGRAM})
    assert result["ok"] is True and result["errors"] == [] and result["warnings"] == []
    assert result["script_path"] == str(tmp_path / "out" / "Test Rocket.ks")
    assert result["bytes"] == len(PROGRAM)
    assert (tmp_path / "out" / "Test Rocket.ks").read_text(encoding="utf-8") == PROGRAM
    assert bench.script == PROGRAM and bench.script_warnings == []
    assert Path(built["craft_path"]).with_suffix(".ks").is_file()


def test_write_script_quotes_the_checker_s_errors_and_writes_nothing(bench: Bench, tmp_path: Path) -> None:
    bench.call("build", {"design": LANDER, "name": "Test Rocket"})
    result = bench.call("write_script", {"program": "wait until ship:unpacked\nprint ship:nonsense.\n"})
    assert result["ok"] is False and result["errors"]
    assert any("line 1" in e for e in result["errors"])
    assert bench.script is None and not (tmp_path / "out" / "Test Rocket.ks").exists()


def test_a_script_too_large_for_the_kos_disk_is_refused(bench: Bench, tmp_path: Path) -> None:
    bench.call("build", {"design": LANDER, "name": "Test Rocket"})
    big = PROGRAM + "// " + "x" * 600 + "\n"
    result = bench.call("write_script", {"program": big})
    assert result["ok"] is False
    assert result["errors"] == [
        f"the program is {len(big.encode())} bytes but the disk of kos holds 500; shorten the program or "
        "build the craft with a processor that has a bigger disk"
    ]
    assert bench.script is None and not (tmp_path / "out" / "Test Rocket.ks").exists()


# ---- Finish -----------------------------------------------------------------------------------


def test_finish_needs_the_craft_and_the_script(bench: Bench) -> None:
    assert bench.call("finish", {"summary": "x"}) == {
        "ok": False, "problems": ["before finishing, build the craft and write the flight script"]}
    bench.call("build", {"design": LANDER})
    assert bench.call("finish", {"summary": "x"}) == {
        "ok": False, "problems": ["before finishing, write the flight script"]}
    bench.call("write_script", {"program": PROGRAM})
    assert bench.call("finish", {"summary": "Two stages."}) == {"ok": True, "finished": True, "summary": "Two stages."}
    assert bench.done is True and bench.summary == "Two stages."
