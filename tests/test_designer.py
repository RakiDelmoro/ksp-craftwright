"""The designer: a preset and a crew count in, a staged craft that passes the static checker out."""

from __future__ import annotations

from pathlib import Path

import pytest

from craftwright import craft as craftmod
from craftwright import designer, missions, parts
from craftwright.confignode import parse

KSP_DATA = Path(__file__).resolve().parents[1] / "ksp-data"
needs_install = pytest.mark.skipif(not (KSP_DATA / "GameData").is_dir(), reason="ksp-data/ not copied")


@pytest.fixture(scope="module")
def catalogue() -> parts.Catalogue:
    return parts.load(KSP_DATA)


@pytest.mark.parametrize("mission", [m.id for m in missions.menu()])
@pytest.mark.parametrize("crew", [0, 1, 3])
@needs_install
def test_every_preset_and_crew_designs_and_checks_out(catalogue: parts.Catalogue, mission: str, crew: int) -> None:
    d = designer.design(mission, crew, catalogue)
    assert d.crew == crew and d.part_count == len(d.craft.parts)
    assert craftmod.check(d.craft, catalogue) == []
    assert d.total_mass > d.dry_mass > 0
    for s in d.stages:
        assert s.delta_v >= s.required - 1e-6, (mission, crew, s.name)
        assert s.twr >= s.min_twr - 1e-9, (mission, crew, s.name, s.twr_phase)


@needs_install
def test_stage_count_follows_the_mission(catalogue: parts.Catalogue) -> None:
    single = designer.design("lko", 1, catalogue)
    assert len(single.stages) == 1 and single.craft.stage_count() == 1  # the engine
    two = designer.design("mun_orbit", 1, catalogue)
    assert len(two.stages) == 2
    # the bottom engine fires first (the highest stage number), then the decoupler and upper engine
    assert two.craft.stage_count() == 2
    chutes = designer.design("lko_chute", 1, catalogue)
    assert chutes.craft.stage_count() == 2  # engine, then parachutes
    assert any(catalogue[p.name].is_parachute and p.ignite == 0 for p in chutes.craft.parts)


@needs_install
def test_staging_events_are_engine_then_decoupler_then_chutes(catalogue: parts.Catalogue) -> None:
    d = designer.design("mun_landing", 1, catalogue)
    order = sorted({p.ignite for p in d.craft.parts if p.ignite >= 0}, reverse=True)
    for stage in order:
        fired = [p for p in d.craft.parts if p.ignite == stage]
        kinds = {catalogue[p.name].is_engine for p in fired} | {catalogue[p.name].is_decoupler for p in fired}
        assert kinds <= {True, False}
        if any(catalogue[p.name].is_decoupler for p in fired):
            assert any(catalogue[p.name].is_engine for p in fired), "a decoupler stage also ignites the next engine"
    last = min(p.ignite for p in d.craft.parts if p.ignite >= 0)
    assert all(catalogue[p.name].is_parachute for p in d.craft.parts if p.ignite == last)


@needs_install
def test_the_craft_uses_the_parts_the_mission_needs(catalogue: parts.Catalogue) -> None:
    d = designer.design("mun_landing", 1, catalogue)
    names = [p.name for p in d.craft.parts]
    assert any(catalogue[n].is_heat_shield for n in names)
    assert any(catalogue[n].is_parachute for n in names)
    assert any(catalogue[n].is_leg for n in names)
    assert any(catalogue[n].is_solar for n in names)
    assert any(catalogue[n].is_antenna for n in names)
    assert any(catalogue[n].is_pod and catalogue[n].crew >= 1 for n in names)
    orbit = designer.design("lko", 1, catalogue)
    assert not any(catalogue[p.name].is_parachute or catalogue[p.name].is_heat_shield for p in orbit.craft.parts)


@needs_install
def test_a_probe_carries_no_crew_and_a_pod_does(catalogue: parts.Catalogue) -> None:
    probe = designer.design("lko", 0, catalogue)
    assert all(catalogue[p.name].crew == 0 for p in probe.craft.parts)
    assert any(catalogue[p.name].is_probe for p in probe.craft.parts)
    three = designer.design("lko", 3, catalogue)
    assert any(catalogue[p.name].crew >= 3 for p in three.craft.parts)
    assert three.total_mass > probe.total_mass


@needs_install
def test_design_is_deterministic(catalogue: parts.Catalogue) -> None:
    a = designer.design("mun_flyby", 1, catalogue, seed=7)
    b = designer.design("mun_flyby", 1, catalogue, seed=7)
    assert [p.name for p in a.craft.parts] == [p.name for p in b.craft.parts]
    assert a.craft.parts == b.craft.parts
    assert a.total_delta_v == b.total_delta_v


@needs_install
def test_written_file_re_reads_and_checks(catalogue: parts.Catalogue, tmp_path: Path) -> None:
    d = designer.design("lko_chute", 1, catalogue)
    text = craftmod.write(d.craft, tmp_path / "rocket.craft", catalogue).read_text()
    parse(text, strict=True)
    back = craftmod.read(text)
    assert back.notes == []
    assert back.name == d.name
    assert [p.name for p in back.parts] == [p.name for p in d.craft.parts]
    assert craftmod.check(back, catalogue) == []


@needs_install
def test_summary_and_brief_describe_the_design(catalogue: parts.Catalogue) -> None:
    d = designer.design("mun_orbit", 1, catalogue)
    summary, brief = d.summary(), d.brief()
    assert d.name in summary and "delta-v" in summary
    for s in d.stages:
        assert s.engine in summary and s.engine in brief
    assert "Mun" in brief and "stage" in brief.lower()
    assert brief.count("Stage ") == len(d.stages)


@needs_install
def test_unknown_mission_and_crew_are_rejected(catalogue: parts.Catalogue) -> None:
    with pytest.raises(KeyError, match="unknown mission"):
        designer.design("pluto", 1, catalogue)
    with pytest.raises(designer.DesignError, match="kerbals"):
        designer.design("lko", 2, catalogue)


@needs_install
def test_a_catalogue_without_an_engine_fails_cleanly(catalogue: parts.Catalogue) -> None:
    stripped = parts.Catalogue(
        parts={k: v for k, v in catalogue.parts.items() if not v.is_engine},
        density=catalogue.density, ksp_version=catalogue.ksp_version,
    )
    with pytest.raises(designer.DesignError):
        designer.design("lko", 1, stripped)
    no_command = parts.Catalogue(
        parts={k: v for k, v in catalogue.parts.items() if not v.is_command},
        density=catalogue.density, ksp_version=catalogue.ksp_version,
    )
    with pytest.raises(designer.DesignError, match="no command part"):
        designer.design("lko", 1, no_command)


def test_helpers_pick_sensibly() -> None:
    part = parts.Part(
        name="x", title="X", category="", tech="", cost=0.0, mass=1.0, rescale=1.0, scale=(1.0, 1.0, 1.0),
        nodes={"top": parts.AttachNode("top", (0.0, 1.0, 0.0), (0.0, 1.0, 0.0), 1),
               "bottom": parts.AttachNode("bottom", (0.0, -1.0, 0.0), (0.0, -1.0, 0.0))},
        stack=True, surface=False, allow_stack=True, allow_surface=False, accepts_stack=True,
        accepts_surface=False, bulkheads=("size1",), crew=0, crash_tolerance=6.0, resources={}, modules=(),
    )
    assert designer._node_size(part, "top") == 1
    assert designer._node_size(part, "bottom") == 1  # from the only bulkhead profile
    assert designer._is_tank(part) is False  # no propellant
    assert designer.DIAMETER[designer._node_size(part, "top")] == 1.25
