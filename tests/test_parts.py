"""Part catalogue: what is read from an install, and how it is classified."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from craftwright import parts
from craftwright.parts import AttachNode, Catalogue, Decoupler, EngineMode, Part

KSP_DATA = Path(__file__).resolve().parents[1] / "ksp-data"
needs_install = pytest.mark.skipif(not (KSP_DATA / "GameData").is_dir(), reason="ksp-data/ not copied")


def _part(name: str = "x", **over) -> Part:
    base = dict(
        name=name, title=name, category="", tech="", cost=0.0, mass=1.0, rescale=1.0,
        scale=(1.0, 1.0, 1.0), nodes={}, stack=True, surface=False, allow_stack=True,
        allow_surface=False, accepts_stack=True, accepts_surface=False, bulkheads=(), crew=0,
        crash_tolerance=10.0, resources={}, modules=(),
    )
    base.update(over)
    return Part(**base)  # type: ignore[arg-type]


# ---- AttachNode -----------------------------------------------------------------------------


def test_node_is_scaled_per_axis_and_keeps_its_direction() -> None:
    node = AttachNode("top", (0.0, 2.0, 0.0), (0.0, 1.0, 0.0), 2)
    assert node.scaled((0.5, 0.5, 0.5)).pos == (0.0, 1.0, 0.0)
    assert node.scaled((0.5, 0.5, 0.5)).dir == (0.0, 1.0, 0.0)  # a direction is not a position
    assert node.scaled((1.0, 1.0, 1.0)) is node


def test_part_node_applies_scale_and_rescale_factor() -> None:
    part = _part(rescale=0.5, scale=(1.0, 1.0, 1.0),
                 nodes={"top": AttachNode("top", (0.0, 2.0, 0.0), (0.0, 1.0, 0.0), 0)})
    assert part.node("top").pos == (0.0, 1.0, 0.0)  # type: ignore[union-attr]
    assert part.node("missing") is None
    legacy = _part(rescale=1.25, scale=(0.1, 0.1, 0.1),
                   nodes={"top": AttachNode("top", (0.0, 7.21461, 0.0), (0.0, 1.0, 0.0), 0)})
    assert legacy.node("top").pos[1] == pytest.approx(0.90182625)  # type: ignore[union-attr]


# ---- Engine curve ---------------------------------------------------------------------------


def _engine_module(keys: list[tuple[float, float]]):  # type: ignore[no-untyped-def]
    from craftwright.confignode import Node

    m = Node("MODULE")
    m.add("name", "ModuleEnginesFX")
    m.add("maxThrust", "100")
    m.add("EngineType", "LiquidFuel")
    c = Node("atmosphereCurve")
    for x, y in keys:
        c.add("key", f"{x} {y}")
    m.nodes.append(c)
    p = Node("PROPELLANT")
    p.add("name", "LiquidFuel")
    p.add("ratio", "0.9")
    m.nodes.append(p)
    return m


def test_isp_curve_is_interpolated_and_clamped() -> None:
    keys = [(0, 310), (1, 285), (9, 0.001)]
    assert parts._curve(keys, 0) == pytest.approx(310)
    assert parts._curve(keys, 1) == pytest.approx(285)
    assert parts._curve(keys, 0.5) == pytest.approx(297.5)
    assert parts._curve(keys, 20) == pytest.approx(0.001)  # clamped above the last key
    assert parts._curve([], 1) == 0.0


def test_sea_level_thrust_follows_the_isp_curve() -> None:
    from craftwright.confignode import Node

    mode = parts._engine(_engine_module([(0, 310), (1, 285)]), 0.0)
    assert mode is not None
    assert mode.thrust_vac == 100
    assert mode.thrust_sl == pytest.approx(100 * 285 / 310)


def test_engine_without_a_curve_or_thrust_is_not_an_engine() -> None:
    from craftwright.confignode import Node

    assert parts._engine(Node("MODULE"), 0.0) is None
    m = _engine_module([(0, 300)])
    m.set("maxThrust", "0")
    assert parts._engine(m, 0.0) is None


def test_intake_air_is_not_a_carried_propellant() -> None:
    from craftwright.confignode import Node

    m = _engine_module([(0, 9000)])
    air = Node("PROPELLANT")
    air.add("name", "IntakeAir")
    air.add("ratio", "40")
    air.add("ignoreForIsp", "True")
    m.nodes.append(air)
    mode = parts._engine(m, 0.0)
    assert mode is not None
    assert mode.propellants == (("LiquidFuel", 0.9),)


# ---- Roles ----------------------------------------------------------------------------------


def test_roles_come_from_modules_and_resources() -> None:
    engine = _part(modules=("ModuleEnginesFX",), engines=(
        EngineMode("default", "LiquidFuel", 100, 90, 300, 270, (("LiquidFuel", 1.0),), 0.0, True),))
    assert engine.is_engine and not engine.is_command
    pod = _part(modules=("ModuleCommand",), crew=1)
    assert pod.is_pod and not pod.is_probe
    probe = _part(modules=("ModuleCommand",), crew=0)
    assert probe.is_probe and not probe.is_pod
    chute = _part(modules=("ModuleParachute",), parachute=parts.Parachute(1000, 6, 0.01, 2500, 500.0, 1.0))
    assert chute.is_parachute
    dec = _part(modules=("ModuleDecouple",), decoupler=Decoupler("ModuleDecouple", "top", False, 50, 1, 1))
    assert dec.is_decoupler and not dec.decoupler.radial  # type: ignore[union-attr]
    radial = Decoupler("ModuleAnchoredDecoupler", "srf", False, 250, 1, 1)
    assert radial.radial
    solar = _part(modules=("ModuleDeployableSolarPanel",), solar_rate=1.0,
                  resources={"ElectricCharge": (0.0, 0.0)})
    assert solar.is_solar and not solar.is_battery
    battery = _part(resources={"ElectricCharge": (100.0, 100.0)})
    assert battery.is_battery
    shield = _part(resources={"Ablator": (200.0, 200.0)})
    assert shield.is_heat_shield
    kos = _part(modules=("kOSProcessor",))
    assert kos.is_kos


def test_fuel_sums_the_named_resources() -> None:
    tank = _part(resources={"LiquidFuel": (180.0, 180.0), "Oxidizer": (220.0, 220.0)})
    assert tank.fuel("LiquidFuel", "Oxidizer") == 400.0
    assert tank.fuel("SolidFuel") == 0.0


# ---- Serialisation --------------------------------------------------------------------------


def test_catalogue_round_trips_through_json(tmp_path: Path) -> None:
    engine = EngineMode("default", "LiquidFuel", 100, 90, 300, 270, (("LiquidFuel", 0.9),), 2.0, True)
    part = _part(
        name="liquidEngine_x", rescale=0.5, crew=1, mass=1.25, bulkheads=("size1", "srf"),
        nodes={"top": AttachNode("top", (0.0, 2.0, 0.0), (0.0, 1.0, 0.0), 1)},
        resources={"LiquidFuel": (180.0, 180.0)}, modules=("ModuleEnginesFX", "ModuleCommand"),
        engines=(engine,), decoupler=Decoupler("ModuleDecouple", "top", False, 50, 1, 1),
        parachute=parts.Parachute(1000, 6, 0.01, 2500, 500.0, 1.0), torque=(5.0, 5.0, 5.0), min_crew=1,
        solar_rate=1.5, antenna_range=1e9, rcs_power=2.0, accepts_surface=True,
    )
    cat = Catalogue(parts={"liquidEngine_x": part}, density={"LiquidFuel": 0.005},
                    ksp_version="1.12.5", sources={"liquidEngine_x": "Squad/Parts/x.cfg"},
                    warnings=["w"])
    path = tmp_path / "catalogue.json"
    cat.save(path)
    assert json.loads(path.read_text())["format"] == 1
    back = Catalogue.load(path)
    assert back == cat


def test_unknown_catalogue_format_is_rejected() -> None:
    with pytest.raises(ValueError, match="format"):
        Catalogue.from_dict({"format": 99, "parts": {}, "density": {}})


# ---- Reading a real install -----------------------------------------------------------------


@needs_install
def test_install_catalogue_matches_what_the_game_compiles() -> None:
    cat = parts.load(KSP_DATA)
    assert cat.verified
    assert cat.ksp_version.startswith("1.12.5")
    assert len(cat.parts) == 358
    assert cat.warnings == []
    # zDeprecated parts are never compiled, so they must not be here.
    assert "noseCone" not in cat.parts or cat.sources["noseCone"].startswith("Squad/Parts/")
    assert all("zDeprecated" not in s for s in cat.sources.values())


@needs_install
def test_known_parts_carry_the_expected_numbers() -> None:
    cat = parts.load(KSP_DATA)
    mainsail = cat["liquidEngineMainsail_v2"]
    assert mainsail.title == 'RE-M3 "Mainsail" Liquid Fuel Engine'
    assert mainsail.mass == 6.0
    assert (mainsail.engines[0].thrust_vac, mainsail.engines[0].isp_vac, mainsail.engines[0].isp_sl) == (1500.0, 310.0, 285.0)
    assert mainsail.engines[0].propellants == (("LiquidFuel", 0.9), ("Oxidizer", 1.1))
    assert mainsail.top.pos[1] == pytest.approx(1.01359, abs=1e-5)
    pod = cat["mk1pod_v2"]
    assert pod.is_pod and pod.crew == 1 and pod.torque == (5.0, 5.0, 5.0)
    dec = cat["Decoupler_1"]
    assert dec.decoupler is not None
    assert (dec.decoupler.explosive_node, dec.decoupler.stage_offset, dec.decoupler.child_stage_offset) == ("top", 1, 1)
    radial = cat["radialDecoupler"]
    assert radial.decoupler is not None and radial.decoupler.radial
    booster = cat["solidBooster_v2"]
    assert booster.engines[0].engine_type == "SolidBooster" and not booster.engines[0].throttleable
    assert booster.fuel("SolidFuel") == 375.0
    assert cat.density["LiquidFuel"] == 0.005 and cat.density["Oxidizer"] == 0.005


@needs_install
def test_attach_rules_follow_ksps_ordering() -> None:
    cat = parts.load(KSP_DATA)
    # A parachute stacks onto a pod (flag 0) and takes parts on its own surface (flag 3),
    # but cannot go on a surface (flag 1 off) and takes nothing on top (flag 2 off).
    chute = cat["parachuteSingle"]
    assert chute.allow_stack and not chute.allow_surface and chute.accepts_surface and not chute.accepts_stack
    # An engine stacks onto a tank and takes a part on its own nodes, but nothing goes on its side.
    engine = cat["liquidEngine_v2"]
    assert engine.allow_stack and not engine.allow_surface and engine.accepts_stack and not engine.accepts_surface
    # A tank takes both.
    tank = cat["fuelTank_long"]
    assert tank.allow_stack and tank.allow_surface and tank.accepts_stack and tank.accepts_surface
    # A solar panel only goes on surfaces.
    panel = cat["solarPanels5"]
    assert not panel.allow_stack and panel.allow_surface and not panel.accepts_stack
