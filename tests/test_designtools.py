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
from craftwright import designtools, missions, parts
from craftwright.designtools import Bench, DesignToolError
from conftest import CHUTE, LANDER, LKO

Install = Callable[[], Path]


@pytest.fixture()
def bench(install: Install, tmp_path: Path) -> Bench:
    return Bench(parts.load(install()), missions.preset("lko_propulsive"), 1, tmp_path / "out")


def with_(design: dict[str, Any], **changes: Any) -> dict[str, Any]:
    return {**copy.deepcopy(design), **changes}


def problem(report: dict[str, Any], fragment: str) -> bool:
    return any(fragment in p for p in report["problems"])


# ---- The tool list ----------------------------------------------------------------------------


def test_every_tool_is_a_well_formed_json_schema(bench: Bench) -> None:
    names = [t["name"] for t in bench.tools]
    assert names == ["list_parts", "part_info", "mission_phases", "analyse", "build", "finish"]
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
    with pytest.raises(DesignToolError, match="fewer than minItems 1"):
        bench.call("analyse", {"design": with_(LANDER, stages=[])})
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


def test_the_roles_are_the_ones_the_tools_can_fulfil(bench: Bench) -> None:
    # A role the catalogue has no part for still lists, with nothing in it.
    assert bench.call("list_parts", {"role": "probe"}) == {"role": "probe", "count": 0, "parts": []}
    assert [p["name"] for p in bench.call("list_parts", {"role": "battery"})["parts"]] == ["battery"]
    assert [p["name"] for p in bench.call("list_parts", {"role": "parachute"})["parts"]] == ["chute"]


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
    upper, booster = report["stages"]
    assert (upper["stage"], upper["engine"], upper["phases"][0]["name"]) == (1, "engine1", "landing")
    assert upper["delta_v"] >= upper["required"] and upper["phases"][0]["twr"] >= 2.0
    assert upper["adapters"] == ["adapter"] and upper["decoupler_below"] == "decoupler2"  # widened to the booster
    assert booster["delta_v"] >= booster["required"] and booster["phases"][0]["twr"] >= 1.3
    assert report["total_delta_v"] == pytest.approx(upper["delta_v"] + booster["delta_v"], abs=1)  # each is rounded
    assert report["mission_delta_v"] == round(missions.preset("lko_propulsive").total_delta_v)
    assert report["part_count"] == 18
    assert booster["wet_mass_t"] > upper["wet_mass_t"]  # the upper stage is the booster's payload
    assert booster["payload_t"] == pytest.approx(upper["wet_mass_t"], abs=0.01)  # the decoupler stays below
    assert booster["dry_mass_t"] == pytest.approx(4 * 2.0 + 6.0 + bench.catalogue["decoupler2"].mass, abs=0.01)
    assert report["wet_mass_t"] == pytest.approx(booster["wet_mass_t"], abs=0.02)  # the whole craft, wet


def test_analyse_writes_nothing(bench: Bench, tmp_path: Path) -> None:
    bench.call("analyse", {"design": LANDER})
    assert not (tmp_path / "out").exists()


def test_a_stage_short_of_delta_v_is_refused(bench: Bench) -> None:
    thin = with_(LANDER, stages=[LANDER["stages"][0], {**LANDER["stages"][1], "tanks": ["tank2"] * 3}])
    report = bench.call("analyse", {"design": thin})
    assert report["ok"] is False
    assert problem(report, "stage2 delivers") and problem(report, "need 3760")


def test_a_stage_with_too_little_thrust_is_refused(bench: Bench) -> None:
    weak = with_(LANDER, stages=[{**LANDER["stages"][0], "engine": "puff"}, LANDER["stages"][1]])
    report = bench.call("analyse", {"design": weak})
    assert report["ok"] is False
    assert problem(report, "stage1: landing starts with thrust-to-weight")


def test_a_landing_stage_needs_an_engine_that_throttles_and_gimbals(bench: Bench) -> None:
    stiff = with_(LANDER, stages=[{**LANDER["stages"][0], "engine": "nogimbal"}, LANDER["stages"][1]])
    report = bench.call("analyse", {"design": stiff})
    assert report["ok"] is False
    assert problem(report, "throttles and gimbals")


def test_a_stage_engine_must_be_a_liquid_engine(bench: Bench) -> None:
    wrong = with_(LANDER, stages=[{**LANDER["stages"][0], "engine": "tank1"}, LANDER["stages"][1]])
    report = bench.call("analyse", {"design": wrong})
    assert report["ok"] is False
    assert problem(report, "stage1: tank1 is not a liquid engine")


def test_phases_must_cover_the_mission_once_and_in_order(bench: Bench) -> None:
    missing = with_(LANDER, stages=[{**LANDER["stages"][0], "phases": ["launch"]}, LANDER["stages"][1]])
    report = bench.call("analyse", {"design": missing})
    assert problem(report, "no stage flies landing") and problem(report, "launch is flown more than once")
    twice = with_(LANDER, stages=[LANDER["stages"][0], {**LANDER["stages"][1], "phases": ["launch", "landing"]}])
    assert problem(bench.call("analyse", {"design": twice}), "landing is flown more than once")
    swapped = with_(LANDER, stages=[{**LANDER["stages"][0], "phases": ["launch"]},
                                    {**LANDER["stages"][1], "phases": ["landing"]}])
    assert problem(bench.call("analyse", {"design": swapped}), "must run in mission order")
    unknown = with_(LANDER, stages=[{**LANDER["stages"][0], "phases": ["landing", "barbecue"]}, LANDER["stages"][1]])
    assert problem(bench.call("analyse", {"design": unknown}), "no phase named 'barbecue'")


def test_a_stage_may_get_narrower_going_down(bench: Bench) -> None:
    # KSP joins any stack node to any other, so the joint needs no adapter and is not a problem.
    inverted = with_(LANDER, stages=[{**LANDER["stages"][1], "phases": ["landing"]},
                                     {**LANDER["stages"][0], "phases": ["launch"]}])
    report = bench.call("analyse", {"design": inverted})
    assert not problem(report, "narrower") and not problem(report, "adapter")


def test_only_fuel_tanks_go_in_a_stage(bench: Bench) -> None:
    odd = with_(LANDER, stages=[LANDER["stages"][0], {**LANDER["stages"][1], "tanks": ["tank2", "adapter", "tank2"]}])
    assert problem(bench.call("analyse", {"design": odd}), "adapter is not a fuel tank")


def test_unknown_parts_and_a_wrong_command_part_are_named(bench: Bench) -> None:
    assert bench.call("analyse", {"design": with_(LANDER, command="teapot")}) == {
        "ok": False, "problems": ["no command part named 'teapot'"]}
    report = bench.call("analyse", {"design": with_(LANDER, stages=[
        {**LANDER["stages"][0], "engine": "warp"}, {**LANDER["stages"][1], "tanks": ["tank2", "void"]}])})
    assert problem(report, "stage1 engine: no part named 'warp'")
    assert problem(report, "stage2 tank: no part named 'void'")


def test_a_command_part_must_carry_the_crew(bench: Bench) -> None:
    three = Bench(bench.catalogue, missions.preset("lko_propulsive"), 3, bench.out)
    report = three.call("analyse", {"design": LANDER})
    assert problem(report, "pod carries 1 kerbals, the mission needs 3")


def test_a_stack_that_cannot_be_placed_is_reported_not_raised(bench: Bench) -> None:
    # A part that has no node where the stack needs one: the arithmetic adds up, the craft does not fit.
    report = bench.call("analyse", {"design": with_(LANDER, inline=["shield", "panel"])})
    assert report["ok"] is False
    assert problem(report, "panel cannot sit under shield")


def test_a_part_can_be_named_by_its_title(install: Install) -> None:
    base = install()
    (base / "GameData" / "Squad" / "Parts" / "extra.cfg").write_text(
        "PART\n{\n\tname = realTank\n\ttitle = FL-T400 Fuel Tank\n\tmass = 0.5\n\tcost = 100\n"
        "\trescaleFactor = 1\n\tattachRules = 1,0,1,1,0\n\tbulkheadProfiles = size1\n"
        "\tnode_stack_top = 0, 1, 0, 0, 1, 0, 1\n\tnode_stack_bottom = 0, -1, 0, 0, -1, 0, 1\n"
        "\tRESOURCE\n\t{\n\t\tname = LiquidFuel\n\t\tamount = 360\n\t\tmaxAmount = 360\n\t}\n"
        "\tRESOURCE\n\t{\n\t\tname = Oxidizer\n\t\tamount = 440\n\t\tmaxAmount = 440\n\t}\n}\n",
        encoding="utf-8")
    cat = parts.load(base)

    assert designtools.resolve_part(cat, "FL-T400 Fuel Tank").name == "realTank"
    assert designtools.resolve_part(cat, "FL-T400").name == "realTank"  # the model drops the words after it
    assert designtools.resolve_part(cat, "warp") is None


def test_an_invented_phase_names_the_ones_the_mission_has(bench: Bench) -> None:
    report = bench.call("analyse", {"design": with_(LANDER, stages=[
        {**LANDER["stages"][0], "phases": ["launch"]}, {**LANDER["stages"][1], "phases": ["orbit"]}])})
    assert problem(report, "no phase named 'orbit'; its phases are launch, landing")


# ---- The launch pad's height limit -------------------------------------------------------------


def test_the_pad_limit_and_the_height_are_reported(bench: Bench) -> None:
    assert bench.call("mission_phases", {})["launch_pad_height_limit_m"] == designtools.PAD_HEIGHT_LIMIT
    report = bench.call("analyse", {"design": LANDER})
    assert report["ok"] is True and report["problems"] == []
    # The stack is 14.39 m from node to node; the estimate adds what the models reach beyond them.
    assert report["height_m"] == pytest.approx(designtools.height_estimate(
        craftmod.place("", bench._placements(LANDER), bench.catalogue), bench.catalogue), abs=0.01)
    assert report["height_m"] < designtools.PAD_HEIGHT_LIMIT
    assert bench.call("build", {"design": LANDER})["height_m"] == report["height_m"]


def test_a_craft_taller_than_the_pad_is_refused_and_nothing_is_written(bench: Bench, tmp_path: Path) -> None:
    # One more 3 m tank on the booster: the craft adds up, but it would not fit on the pad.
    tall = with_(LANDER, stages=[LANDER["stages"][0], {**LANDER["stages"][1], "tanks": ["tank2"] * 5}])
    report = bench.call("analyse", {"design": tall})
    assert report["ok"] is False
    assert problem(report, f"the craft would stand about {report['height_m']:.2f} m tall")
    assert problem(report, f"the launch pad takes at most {designtools.PAD_HEIGHT_LIMIT:g} m")
    assert report["height_m"] > designtools.PAD_HEIGHT_LIMIT
    # The extra tank still delivers the delta-v the phase needs: height alone is the problem.
    assert len(report["problems"]) == 1

    built = bench.call("build", {"design": tall})
    assert built["ok"] is False and "craft_path" not in built
    assert not (tmp_path / "out").exists() and bench.built is None


def test_the_height_estimate_counts_what_parts_on_the_surface_reach(bench: Bench) -> None:
    # An antenna on the side of the command part is counted as reaching above and below its mount.
    bare = designtools.height_estimate(craftmod.place("", bench._placements(with_(LANDER, surface=[])), bench.catalogue), bench.catalogue)
    with_antenna = designtools.height_estimate(craftmod.place("", bench._placements(LANDER), bench.catalogue), bench.catalogue)
    assert with_antenna > bare
    assert with_antenna <= designtools.PAD_HEIGHT_LIMIT


# ---- The launch pad's mass limit ---------------------------------------------------------------


def test_the_pad_mass_limit_and_the_mass_are_reported(bench: Bench, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(designtools, "PAD_MASS_LIMIT", 18.0)
    assert bench.call("mission_phases", {})["launch_pad_mass_limit_t"] == 18.0
    light = Bench(bench.catalogue, missions.preset("lko"), 1, bench.out)  # 14.88 t: one stage to orbit
    report = light.call("analyse", {"design": LKO})
    assert report["ok"] is True and report["problems"] == []
    assert report["pad_mass_limit_t"] == 18.0 and report["wet_mass_t"] == pytest.approx(14.88, abs=0.01)
    assert light.call("build", {"design": LKO, "name": "Light"})["wet_mass_t"] == report["wet_mass_t"]


def test_a_craft_heavier_than_the_pad_is_refused_and_nothing_is_written(
        bench: Bench, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(designtools, "PAD_MASS_LIMIT", 18.0)
    # Every stage delivers the delta-v its phases need; the craft is simply 84.61 t.
    report = bench.call("analyse", {"design": LANDER})
    assert report["ok"] is False
    assert problem(report, f"the craft would weigh {report['wet_mass_t']:.2f} t")
    assert problem(report, "the launch pad takes at most 18 t")
    assert len(report["problems"]) == 1

    built = bench.call("build", {"design": LANDER, "name": "Heavy"})
    assert built["ok"] is False and "craft_path" not in built
    assert not (tmp_path / "out").exists() and bench.built is None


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


def test_gear_on_a_jettisoned_stage_is_a_note_not_a_problem(bench: Bench) -> None:
    # Legs on the booster fall away with it, so the mission's need is not met; the design is still
    # valid, and the LLM is told what is missing rather than being refused.
    on_booster = with_(LANDER, surface=[{"part": "panel", "count": 2}, {"part": "antenna"},
                                        {"part": "leg", "count": 4, "on": "stage2"}])
    report = bench.call("analyse", {"design": on_booster})
    assert report["ok"] is True and report["problems"] == []
    assert report["notes"] == ["the mission needs legs and no part that stays with the craft provides it"]
    # The legs weigh on the booster they ride on, not on the upper stage: the upper stage is
    # lighter and the booster heavier than when the legs are on the upper stage.
    with_legs = bench.call("analyse", {"design": LANDER})["stages"]
    assert report["stages"][0]["wet_mass_t"] < with_legs[0]["wet_mass_t"]
    assert report["stages"][1]["dry_mass_t"] > with_legs[1]["dry_mass_t"]
    assert report["wet_mass_t"] == pytest.approx(with_legs[1]["wet_mass_t"], abs=0.02)  # the same craft, wet


# ---- Build ------------------------------------------------------------------------------------


def test_build_writes_a_craft_that_re_reads_and_checks(bench: Bench, tmp_path: Path) -> None:
    report = bench.call("build", {"design": LANDER, "name": "Test Rocket"})
    assert report["ok"] is True, report["problems"]
    path = Path(report["craft_path"])
    assert path == tmp_path / "out" / "Test Rocket.craft" and path.is_file()
    assert report["craft_name"] == "Test Rocket" and report["part_count"] == 18

    back = craftmod.read(path.read_text(encoding="utf-8"))
    assert back.name == "Test Rocket" and len(back.parts) == 18
    assert craftmod.check(back, bench.catalogue) == []
    assert sorted(p.name for p in back.parts) == sorted(report["parts"])
    assert sorted(Path(tmp_path / "out").iterdir()) == [path]  # only the craft file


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
    report = bench.call("build", {"design": with_(LANDER, stages=[LANDER["stages"][0], {**LANDER["stages"][1], "tanks": ["tank2"]}])})
    assert report["ok"] is False and "craft_path" not in report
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
    assert (tmp_path / "out" / "Test Rocket.craft").is_file()


def test_a_name_the_player_gave_is_the_one_used(install: Install, tmp_path: Path) -> None:
    bench = Bench(parts.load(install()), missions.preset("lko_propulsive"), 1, tmp_path / "out", fixed_name="My Lander")
    report = bench.call("build", {"design": LANDER, "name": "Whatever The Model Asked"})
    assert report["ok"] is True, report["problems"]
    assert report["craft_name"] == "My Lander"
    assert report["craft_path"] == str(tmp_path / "out" / "My Lander.craft")
    assert (tmp_path / "out" / "My Lander.craft").is_file()
    assert sorted(p.name for p in (tmp_path / "out").iterdir()) == ["My Lander.craft"]
    assert craftmod.read((tmp_path / "out" / "My Lander.craft").read_text(encoding="utf-8")).name == "My Lander"
    # A blank name from the model keeps it too.
    assert bench.call("build", {"design": LANDER})["craft_name"] == "My Lander"


def test_a_fresh_bench_is_named_after_the_mission_and_crew(bench: Bench, tmp_path: Path) -> None:
    report = bench.call("build", {"design": LANDER})
    assert report["craft_name"] == "lko_propulsive_crew1"
    assert (tmp_path / "out" / "lko_propulsive_crew1.craft").is_file()


# ---- Finish -----------------------------------------------------------------------------------


def test_finish_needs_the_craft(bench: Bench) -> None:
    assert bench.call("finish", {"summary": "x"}) == {"ok": False, "problems": ["before finishing, build the craft"]}
    bench.call("build", {"design": LANDER})
    assert bench.call("finish", {"summary": "Two stages."}) == {"ok": True, "finished": True, "summary": "Two stages."}
    assert bench.done is True and bench.summary == "Two stages."
