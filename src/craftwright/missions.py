"""Mission presets and the delta-v budget each one needs.

The budget is design arithmetic, not a simulation: Hohmann transfers, the rocket equation for
ascent and landing, and the stock system's own constants. It never decides whether a mission
succeeds; it only sizes a rocket. Every phase carries a 10% margin.

Body constants are KSP's stock values, as dumped by Kopernicus' kittopia-dumps (WTFPL). A launcher
connected to a running game can replace them with the live values.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

__all__ = ["Body", "BODIES", "Phase", "Mission", "PRESETS", "preset", "G0"]

G0 = 9.80665  # m/s^2, the gravity the rocket equation is written with
MARGIN = 1.10  # applied to every phase


@dataclass(frozen=True, slots=True)
class Body:
    name: str
    radius: float  # m
    mu: float  # m^3/s^2
    soi: float  # m; 0 for the Sun
    parent: str | None
    orbit_radius: float  # m, semi-major axis around the parent
    atmosphere_height: float = 0.0  # m, 0 = airless
    sea_level_pressure: float = 0.0  # kPa
    rotation_period: float = 0.0  # s

    @property
    def surface_gravity(self) -> float:
        return self.mu / (self.radius * self.radius)

    @property
    def has_atmosphere(self) -> bool:
        return self.atmosphere_height > 0

    def circular_speed(self, altitude: float) -> float:
        return math.sqrt(self.mu / (self.radius + altitude))

    def escape_speed(self, altitude: float) -> float:
        return math.sqrt(2 * self.mu / (self.radius + altitude))


BODIES: dict[str, Body] = {
    b.name: b
    for b in (
        Body("Sun", 261_600_000, 1.17233279483249e18, 0, None, 0, 600_000, 16.0, 432_000),
        Body("Moho", 250_000, 168_609_378_654.509, 9_646_663.02, "Sun", 5_263_138_304, 0, 0, 1_210_000),
        Body("Eve", 700_000, 8_171_730_229_210.87, 85_109_364.74, "Sun", 9_832_684_544, 90_000, 506.625, 80_500),
        Body("Gilly", 13_000, 8_289_449.81, 126_123.27, "Eve", 31_500_000, 0, 0, 28_255),
        Body("Kerbin", 600_000, 3_531_600_000_000, 84_159_286.48, "Sun", 13_599_840_256, 70_000, 101.325, 21_549.425),
        Body("Mun", 200_000, 65_138_397_520.7807, 2_429_559.12, "Kerbin", 12_000_000, 0, 0, 138_984.377),
        Body("Minmus", 60_000, 1_765_800_026.31247, 2_247_428.39, "Kerbin", 47_000_000, 0, 0, 40_400),
        Body("Duna", 320_000, 301_363_211_975.098, 47_921_949.37, "Sun", 20_726_155_264, 50_000, 6.755, 65_517.859),
        Body("Ike", 130_000, 18_568_368_573.144, 1_049_598.94, "Duna", 3_200_000, 0, 0, 65_517.862),
        Body("Jool", 6_000_000, 282_528_004_209_995, 2_455_985_185.42, "Sun", 68_773_560_320, 200_000, 1519.875, 36_000),
        Body("Laythe", 500_000, 1_962_000_029_236.08, 3_723_645.81, "Jool", 27_184_000, 50_000, 60.795, 52_980.879),
        Body("Vall", 300_000, 207_481_499_473.751, 2_406_401.44, "Jool", 43_152_000, 0, 0, 105_962.089),
        Body("Tylo", 600_000, 2_825_280_042_099.95, 10_856_518.37, "Jool", 68_500_000, 0, 0, 211_926.358),
        Body("Bop", 65_000, 2_486_834_944.41491, 1_221_060.86, "Jool", 128_500_000, 0, 0, 544_507.429),
        Body("Pol", 44_000, 721_702_080, 1_042_138.89, "Jool", 179_890_000, 0, 0, 901_902.624),
        Body("Eeloo", 210_000, 74_410_814_527.0496, 119_082_941.65, "Sun", 90_118_820_000, 0, 0, 19_460),
        Body("Dres", 138_000, 21_484_488_600, 32_832_839.58, "Sun", 40_839_348_203, 0, 0, 34_800),
    )
}


@dataclass(frozen=True, slots=True)
class Phase:
    """One leg of a mission, with what it costs and what it demands of the stage that flies it."""

    name: str
    kind: str  # launch | hop | burn | landing | ascent | aerobrake | parachute
    body: str  # where it happens
    delta_v: float  # m/s, margin included
    isp: str  # "sl" | "vac" | "avg": which engine Isp the rocket equation uses
    min_twr: float  # 0 = no requirement
    twr_body: str  # whose surface gravity that thrust-to-weight ratio is measured against
    note: str  # what the flight script does here

    @property
    def in_atmosphere(self) -> bool:
        return self.isp == "sl"


@dataclass(frozen=True, slots=True)
class Mission:
    id: str
    title: str
    summary: str
    home: str
    phases: tuple[Phase, ...]  # flight order
    groups: tuple[tuple[str, ...], ...]  # which phases share a stage, top stage first
    needs: frozenset[str]  # heat_shield | parachute | legs | solar | antenna
    landing: str  # none | parachute | propulsive
    parking_orbit: float  # m, altitude of the home orbit
    target: str | None  # body visited, if any
    target_orbit: float  # m, altitude of the orbit around it
    crew_options: tuple[int, ...]

    @property
    def total_delta_v(self) -> float:
        return sum(p.delta_v for p in self.phases)

    def phase(self, name: str) -> Phase:
        for p in self.phases:
            if p.name == name:
                return p
        raise KeyError(name)

    def brief(self) -> str:
        """The mission as text for whoever writes the flight script."""
        lines = [f"Mission: {self.title}", self.summary, "", "Flight sequence, in order:"]
        for p in self.phases:
            need = f", needs TWR >= {p.min_twr:g} on {p.twr_body}" if p.min_twr else ""
            lines.append(f"  {p.name:<12} on {p.body:<7} delta-v {p.delta_v:>6.0f} m/s{need}: {p.note}")
        return "\n".join(lines)


# ---- The arithmetic ---------------------------------------------------------------------------


def _pressure_factor(body: Body) -> float:
    """How much of a body's ascent is lost to drag and gravity, over the ideal burn.

    Calibrated on the community delta-v map: 1.50 for a one-atmosphere world (Kerbin to an 80 km
    orbit is 3,421 m/s before the margin, against the map's 3,400) and 1.10 for an airless one
    (Mun ascent to a 20 km orbit: 598 against 580).
    """
    return 1.10 + 0.40 * min(1.0, body.sea_level_pressure / 101.325)


def ascent_delta_v(body: Body, orbit_altitude: float) -> float:
    return body.circular_speed(orbit_altitude) * _pressure_factor(body) * MARGIN


def hop_delta_v(body: Body, apogee: float) -> float:
    r1, r2 = body.radius, body.radius + apogee
    ideal = math.sqrt(2 * body.mu * (r2 - r1) / (r1 * r2))  # a vertical throw to the apogee
    return ideal * _pressure_factor(body) * MARGIN


def _hohmann(mu: float, r1: float, r2: float) -> tuple[float, float]:
    """(burn to leave a circular orbit at r1, speed difference on arrival at r2)."""
    a = (r1 + r2) / 2
    departure = math.sqrt(mu / r1) * (math.sqrt(2 * r2 / (r1 + r2)) - 1)
    arrival = abs(math.sqrt(mu * (2 / r2 - 1 / a)) - math.sqrt(mu / r2))
    return departure, arrival


def transfer_delta_v(origin: Body, parking_altitude: float, target: Body) -> tuple[float, float]:
    """(burn from the parking orbit, speed relative to the target on arrival), both m/s.

    A moon of the origin is reached by a Hohmann transfer around the origin. Any other body is
    reached by a Hohmann transfer around the Sun: the craft leaves the origin with the excess
    speed the origin's planet has over the transfer orbit there, and arrives with the target's
    planet's shortfall.
    """
    if target.parent == origin.name:
        return _hohmann(origin.mu, origin.radius + parking_altitude, target.orbit_radius)
    mu = BODIES["Sun"].mu
    r1, r2 = origin.orbit_radius, target.orbit_radius
    a = (r1 + r2) / 2
    v_out = abs(math.sqrt(mu / r1) - math.sqrt(mu * (2 / r1 - 1 / a)))
    v_in = abs(math.sqrt(mu / r2) - math.sqrt(mu * (2 / r2 - 1 / a)))
    return _leave_soi(origin, parking_altitude, v_out), v_in


def _leave_soi(body: Body, altitude: float, v_inf: float) -> float:
    """Burn from a circular orbit that leaves the body with speed ``v_inf`` relative to it."""
    return math.sqrt(v_inf**2 + body.escape_speed(altitude) ** 2) - body.circular_speed(altitude)


def capture_delta_v(body: Body, orbit_altitude: float, v_inf: float) -> float:
    """Burn at periapsis that turns a flyby at ``v_inf`` into a circular orbit."""
    return (math.sqrt(v_inf**2 + body.escape_speed(orbit_altitude) ** 2) - body.circular_speed(orbit_altitude)) * MARGIN


def return_delta_v(moon: Body, orbit_altitude: float, home: Body, periapsis: float) -> float:
    """Burn from a low orbit around ``moon`` that drops the periapsis at ``home`` to ``periapsis``.

    The transfer to the home body is a Hohmann one out to the moon's own orbit; the moon's sphere
    of influence is small next to that distance (the Mun's is 2.4 million km of a 12 million km
    orbit), so the burn is computed for the moon's orbital radius and then adjusted for the moon's
    own gravity and low orbit.
    """
    transfer = math.sqrt(home.mu / moon.orbit_radius) * (
        math.sqrt(2 * (home.radius + periapsis) / (moon.orbit_radius + home.radius + periapsis)) - 1
    )
    v_inf = abs(transfer) + moon.circular_speed(moon.orbit_radius)
    return _leave_soi(moon, orbit_altitude, v_inf) * MARGIN


def landing_delta_v(body: Body, orbit_altitude: float, propulsive: bool) -> float:
    """Deorbit and touchdown.

    Airless: nearly the whole orbital speed has to be cancelled, with a margin for the long burn.
    With an atmosphere: a small deorbit burn, then either parachutes (the atmosphere does the
    rest) or, for a propulsive landing, an allowance for the final burn out of terminal fall.
    """
    if not body.has_atmosphere:
        return (30 + body.circular_speed(orbit_altitude) * 1.15) * MARGIN
    return (600 if propulsive else 100) * MARGIN


def ascent_from_surface_delta_v(body: Body, orbit_altitude: float) -> float:
    return ascent_delta_v(body, orbit_altitude)


# ---- The presets -----------------------------------------------------------------------------


def _launch(orbit: float) -> Phase:
    return Phase("launch", "launch", "Kerbin", ascent_delta_v(BODIES["Kerbin"], orbit), "avg", 1.3, "Kerbin",
                 f"lift off, pitch over and reach a circular orbit at {orbit / 1000:.0f} km")


def _hop(apogee: float) -> Phase:
    return Phase("hop", "hop", "Kerbin", hop_delta_v(BODIES["Kerbin"], apogee), "avg", 1.3, "Kerbin",
                 f"lift off and coast to at least {apogee / 1000:.0f} km")


def _transfer(target: Body, parking: float) -> Phase:
    burn, _ = transfer_delta_v(BODIES["Kerbin"], parking, target)
    return Phase("transfer", "burn", "Kerbin", burn * MARGIN, "vac", 0.5, "Kerbin",
                 f"leave the parking orbit for {target.name} when the phase angle is right")


def _capture(target: Body, orbit: float, v_inf: float) -> Phase:
    return Phase("capture", "burn", target.name, capture_delta_v(target, orbit, v_inf), "vac", 0.5, target.name,
                 f"brake at periapsis into a circular orbit at {orbit / 1000:.0f} km")


def _landing(target: Body, orbit: float, propulsive: bool) -> Phase:
    return Phase("landing", "landing", target.name, landing_delta_v(target, orbit, propulsive),
                 "sl" if propulsive and target.has_atmosphere else "vac", 2.0 if propulsive else 0.0, target.name,
                 "deorbit and land on engines" if propulsive else "deorbit and come down")


def _ascent(target: Body, orbit: float) -> Phase:
    return Phase("ascent", "ascent", target.name, ascent_from_surface_delta_v(target, orbit), "vac", 1.5, target.name,
                 f"lift off from the surface and reach a {orbit / 1000:.0f} km orbit")


def _return(moon: Body, orbit: float, propulsive: bool) -> Phase:
    home = BODIES["Kerbin"]
    burn = return_delta_v(moon, orbit, home, 35_000)
    tail = landing_delta_v(home, 80_000, propulsive)
    return Phase("return", "burn", moon.name, burn + tail, "sl" if propulsive else "vac", 2.0 if propulsive else 0.5,
                 "Kerbin" if propulsive else moon.name,
                 f"leave {moon.name} for Kerbin, re-enter, and land on engines" if propulsive
                 else f"leave {moon.name} for Kerbin, aerobrake and land under parachutes")


def _chute() -> Phase:
    return Phase("parachute", "parachute", "Kerbin", 0.0, "vac", 0.0, "Kerbin",
                 "deploy the parachutes once the descent is stable and slow enough")


def _aerobrake(body: str) -> Phase:
    return Phase("aerobrake", "aerobrake", body, 0.0, "vac", 0.0, body, "let the atmosphere slow the craft")


LKO = 80_000.0


def _m_mission(mid: str, title: str, summary: str, target: str, orbit: float, *, land: bool, back: bool,
               propulsive: bool = False) -> Mission:
    home, body = BODIES["Kerbin"], BODIES[target]
    _, v_inf = transfer_delta_v(home, LKO, body)
    phases = [_launch(LKO), _transfer(body, LKO)]
    upper = ["transfer"]
    if not land and back:  # flyby: no capture, straight back
        phases.append(_return(body, orbit, False))
        phases.append(_chute())
        upper += ["return", "parachute"]
        needs = {"heat_shield", "parachute", "solar", "antenna"}
    elif land and back:
        phases += [_capture(body, orbit, v_inf), _landing(body, orbit, True), _ascent(body, orbit),
                   _return(body, orbit, False), _chute()]
        upper += ["capture", "landing", "ascent", "return", "parachute"]
        needs = {"heat_shield", "parachute", "legs", "solar", "antenna"}
    else:
        phases.append(_capture(body, orbit, v_inf))
        upper += ["capture"]
        needs = {"solar", "antenna"}
    return Mission(mid, title, summary, "Kerbin", tuple(phases), (tuple(upper), ("launch",)), frozenset(needs),
                   "parachute" if back else "none", LKO, target, orbit, (0, 1, 3))


def _build() -> dict[str, Mission]:
    home = BODIES["Kerbin"]
    out: dict[str, Mission] = {}

    out["hop"] = Mission(
        "hop", "Suborbital hop",
        "Straight up and down: above 70 km, then back under parachutes.",
        "Kerbin", (_hop(80_000), _chute()), (("hop", "parachute"),), frozenset({"parachute"}), "parachute",
        0.0, None, 0.0, (0, 1, 3))

    out["lko"] = Mission(
        "lko", "Low Kerbin orbit",
        "Reach a circular orbit at 80 km and stay there.",
        "Kerbin", (_launch(LKO),), (("launch",),), frozenset({"solar", "antenna"}), "none",
        LKO, None, 0.0, (0, 1, 3))

    out["lko_chute"] = Mission(
        "lko_chute", "Orbit and return (parachute)",
        "Reach orbit, deorbit, re-enter behind a heat shield and land under parachutes.",
        "Kerbin", (_launch(LKO), _landing(home, LKO, False), _chute()), (("launch", "landing", "parachute"),),
        frozenset({"heat_shield", "parachute", "solar", "antenna"}), "parachute", LKO, None, 0.0, (0, 1, 3))

    out["lko_propulsive"] = Mission(
        "lko_propulsive", "Orbit and land (propulsive)",
        "Reach orbit, deorbit, re-enter behind a heat shield and land the upper stage on its engine, on legs.",
        "Kerbin", (_launch(LKO), _landing(home, LKO, True)), (("landing",), ("launch",)),
        frozenset({"heat_shield", "legs", "solar", "antenna"}), "propulsive", LKO, None, 0.0, (0, 1, 3))

    out["mun_flyby"] = _m_mission(
        "mun_flyby", "Mun flyby",
        "Pass the Mun and fall back to Kerbin, landing under parachutes.",
        "Mun", 20_000, land=False, back=True)
    out["mun_orbit"] = _m_mission(
        "mun_orbit", "Mun orbit",
        "Capture into a 20 km orbit around the Mun.",
        "Mun", 20_000, land=False, back=False)
    out["mun_landing"] = _m_mission(
        "mun_landing", "Mun landing and return",
        "Land on the Mun, take off, and come home to a parachute landing on Kerbin.",
        "Mun", 20_000, land=True, back=True)
    out["minmus_landing"] = _m_mission(
        "minmus_landing", "Minmus landing and return",
        "Land on Minmus, take off, and come home to a parachute landing on Kerbin.",
        "Minmus", 10_000, land=True, back=True)
    return out


PRESETS: dict[str, Mission] = _build()
_MENU = ("hop", "lko", "lko_chute", "lko_propulsive", "mun_flyby", "mun_orbit", "mun_landing", "minmus_landing")


def preset(mission_id: str) -> Mission:
    """A mission preset by id."""
    try:
        return PRESETS[mission_id]
    except KeyError:
        raise KeyError(f"unknown mission {mission_id!r}; choose one of {', '.join(_MENU)}") from None


def menu() -> list[Mission]:
    """The presets in the order the dropdown shows them."""
    return [PRESETS[k] for k in _MENU]
