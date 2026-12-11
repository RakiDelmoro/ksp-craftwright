"""Mission presets: the delta-v budget is arithmetic, and it lands near the community map."""

from __future__ import annotations

import math

import pytest

from craftwright import missions as m


def test_body_table_has_the_stock_system() -> None:
    assert set(m.BODIES) == {"Sun", "Moho", "Eve", "Gilly", "Kerbin", "Mun", "Minmus", "Duna", "Ike", "Jool",
                             "Laythe", "Vall", "Tylo", "Bop", "Pol", "Eeloo", "Dres"}
    kerbin = m.BODIES["Kerbin"]
    assert (kerbin.radius, kerbin.mu, kerbin.atmosphere_height) == (600_000, 3_531_600_000_000, 70_000)
    assert kerbin.surface_gravity == pytest.approx(9.81, abs=0.01)
    assert m.BODIES["Mun"].parent == "Kerbin" and not m.BODIES["Mun"].has_atmosphere
    assert m.BODIES["Duna"].has_atmosphere and m.BODIES["Duna"].sea_level_pressure < 10


def test_circular_and_escape_speeds() -> None:
    kerbin = m.BODIES["Kerbin"]
    # sqrt(3.5316e12 / 680,000) = 2,278.9 m/s at 80 km, and sqrt(2) times that to escape.
    assert kerbin.circular_speed(80_000) == pytest.approx(2278.9, abs=0.5)
    assert kerbin.escape_speed(80_000) == pytest.approx(3222.9, abs=0.5)
    assert kerbin.circular_speed(0) == pytest.approx(2426.1, abs=0.5)


def test_ascent_budget_matches_the_map() -> None:
    kerbin = m.BODIES["Kerbin"]
    # 3,400 m/s to an 80 km orbit on the community map; the budget carries a 10% margin.
    assert m.ascent_delta_v(kerbin, 80_000) == pytest.approx(3421 * 1.10, rel=0.005)
    mun = m.BODIES["Mun"]
    assert m.ascent_delta_v(mun, 20_000) / m.MARGIN == pytest.approx(598, abs=8)  # map: 580


def test_transfer_and_capture_match_the_map() -> None:
    kerbin = m.BODIES["Kerbin"]
    for name, orbit, transfer, capture in (("Mun", 20_000, 860, 280), ("Minmus", 10_000, 930, 160)):
        body = m.BODIES[name]
        burn, v_inf = m.transfer_delta_v(kerbin, 80_000, body)
        assert burn * m.MARGIN == pytest.approx(transfer, rel=0.12), name
        assert m.capture_delta_v(body, orbit, v_inf) == pytest.approx(capture, rel=0.25), name


def test_interplanetary_transfer_is_a_sun_transfer() -> None:
    kerbin, duna = m.BODIES["Kerbin"], m.BODIES["Duna"]
    burn, v_inf = m.transfer_delta_v(kerbin, 80_000, duna)
    assert 1000 < burn * m.MARGIN < 1400  # map: about 1,100-1,300 from low Kerbin orbit
    assert 600 < v_inf < 1100
    assert m.transfer_delta_v(duna, 60_000, kerbin)[0] * m.MARGIN > 500  # the trip home costs more


def test_landing_budget() -> None:
    mun, kerbin = m.BODIES["Mun"], m.BODIES["Kerbin"]
    assert m.landing_delta_v(mun, 20_000, True) == pytest.approx(600, rel=0.25)  # map: 600
    assert m.landing_delta_v(kerbin, 80_000, False) < 200  # parachutes do the work
    assert m.landing_delta_v(kerbin, 80_000, True) > m.landing_delta_v(kerbin, 80_000, False)


def test_return_budget() -> None:
    kerbin = m.BODIES["Kerbin"]
    mun, minmus = m.BODIES["Mun"], m.BODIES["Minmus"]
    assert m.return_delta_v(mun, 20_000, kerbin, 35_000) == pytest.approx(300, rel=0.3)
    assert m.return_delta_v(minmus, 10_000, kerbin, 35_000) == pytest.approx(170, rel=0.3)


def test_every_preset_is_well_formed() -> None:
    seen = set()
    for mission in m.menu():
        assert mission.id not in seen
        seen.add(mission.id)
        assert mission.phases, mission.id
        names = [p.name for p in mission.phases]
        assert len(names) == len(set(names)), mission.id
        assert mission.needs <= {"heat_shield", "parachute", "legs", "solar", "antenna"}
        assert mission.landing in ("none", "parachute", "propulsive")
        assert (mission.target is None) == ("Mun" not in mission.title and "Minmus" not in mission.title)
        for p in mission.phases:
            assert p.body in m.BODIES, (mission.id, p.name)
            assert p.kind in ("launch", "hop", "burn", "landing", "ascent", "aerobrake", "parachute")
            assert p.delta_v >= 0 and p.isp in ("sl", "vac", "avg")
            assert p.twr_body in m.BODIES
        assert mission.total_delta_v == pytest.approx(sum(p.delta_v for p in mission.phases))
        assert mission.crew_options and all(isinstance(c, int) for c in mission.crew_options)


def test_preset_order_and_lookup() -> None:
    ids = [x.id for x in m.menu()]
    assert ids[:4] == ["hop", "lko", "lko_chute", "lko_propulsive"]
    assert m.preset("mun_landing").target == "Mun"
    with pytest.raises(KeyError, match="unknown mission"):
        m.preset("mars")


def test_propulsive_landing_demands_an_engine_that_can_throttle() -> None:
    mission = m.preset("lko_propulsive")
    assert [p.name for p in mission.phases] == ["launch", "landing"]
    assert "legs" in mission.needs
    landing = mission.phase("landing")
    assert landing.min_twr >= 2 and landing.isp == "sl" and landing.body == "Kerbin"


def test_a_mission_with_a_target_names_it_in_its_phases() -> None:
    mission = m.preset("mun_landing")
    assert mission.target == "Mun"
    assert [p.body for p in mission.phases] == ["Kerbin", "Kerbin", "Mun", "Mun", "Mun", "Mun", "Kerbin"]
    assert mission.phase("landing").twr_body == "Mun"
    with pytest.raises(KeyError):
        mission.phase("nonsense")


def test_hohmann_is_cheaper_from_the_high_orbit() -> None:
    mu = m.BODIES["Kerbin"].mu
    out, _ = m._hohmann(mu, 680_000, 12_000_000)
    back, _ = m._hohmann(mu, 12_000_000, 680_000)
    assert out == pytest.approx(856.4, abs=0.5)
    assert back == pytest.approx(-364.8, abs=0.5)
    assert math.isclose(m._hohmann(mu, 1e6, 1e6)[0], 0.0, abs_tol=1e-9)
