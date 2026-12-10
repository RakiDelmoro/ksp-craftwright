"""The designer: a mission preset and a crew count in, a placed and staged craft out.

Everything here is arithmetic and search over the catalogue. There is no simulation: no flight is
flown and nothing is retried on a predicted outcome. The rocket equation sizes each stage, a
search over the catalogue's parts finds a stack that meets it, and the result is written as
placements the craft writer turns into a file.

What the mission fixes, not the LLM: which stages exist, how much delta-v each needs, what
thrust-to-weight ratio each phase must start with, and which parts a stage may use. The LLM's job
is the flight script.

A stage is one diameter all the way down, because stock parts of different diameters need an
adapter between them and the designer places those explicitly. Stages get wider towards the
bottom, never narrower.
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass, field

from . import craft as craftmod
from .craft import Craft, CraftError, Placement
from .missions import BODIES, G0, Body, Mission, Phase, preset
from .parts import Catalogue, Part

__all__ = ["DesignError", "StageReport", "Design", "design"]

SIZE = {"size0": 0, "size1": 1, "size2": 2, "size3": 3}
DIAMETER = {0: 0.625, 1: 1.25, 2: 2.5, 3: 3.75}
MAX_STAGE_SIZE = 3
MAX_TANKS = 8  # per stage, all of one kind
MAX_CHUTES = 6
SAFE_TOUCHDOWN = 7.0  # m/s under parachutes


class DesignError(ValueError):
    """The catalogue has no parts that can fly the mission, or the search found no stack."""


@dataclass(slots=True)
class StageReport:
    """What the designer chose for one stage, and what it works out to."""

    name: str
    phases: tuple[str, ...]
    tanks: list[str]
    engine: str
    adapters: list[str]
    thrust_sl: float  # kN
    thrust_vac: float  # kN
    isp_sl: float
    isp_vac: float
    dry_mass: float  # t
    propellant: float  # t
    payload: float  # t, everything above this stage
    delta_v: float  # m/s
    required: float  # m/s
    twr: float  # the stage's tightest thrust-to-weight ratio, at the start of the phase below
    twr_phase: str
    twr_body: str
    min_twr: float
    notes: list[str] = field(default_factory=list)

    @property
    def wet_mass(self) -> float:
        return self.dry_mass + self.propellant + self.payload

    @property
    def margin(self) -> float:
        return self.delta_v - self.required


@dataclass(slots=True)
class Design:
    name: str
    mission: Mission
    crew: int
    craft: Craft
    stages: list[StageReport]  # top stage first
    total_delta_v: float
    total_mass: float  # t, wet
    dry_mass: float
    cost: float
    part_count: int
    warnings: list[str]
    notes: list[str]

    def summary(self) -> str:
        lines = [f"{self.name}: {self.mission.title}, crew {self.crew}", ""]
        lines.append(f"{'stage':<8} {'phases':<34} {'engine':<22} {'dV':>5} {'need':>5} {'TWR':>5} {'wet t':>6}")
        for s in self.stages:
            lines.append(f"{s.name:<8} {','.join(s.phases):<34} {s.engine:<22} {s.delta_v:>5.0f} {s.required:>5.0f} "
                         f"{s.twr:>5.2f} {s.wet_mass:>6.1f}")
        lines += ["", f"total delta-v {self.total_delta_v:.0f} m/s, wet mass {self.total_mass:.1f} t, "
                      f"{self.part_count} parts, cost {self.cost:.0f}"]
        for w in self.warnings:
            lines.append(f"warning: {w}")
        for n in self.notes:
            lines.append(f"note: {n}")
        return "\n".join(lines)

    def brief(self) -> str:
        """The design as text for whoever writes the flight script."""
        lines = [self.mission.brief(), "", f"Craft: {self.name} ({self.part_count} parts, {self.total_mass:.1f} t wet)", ""]
        for i, s in enumerate(self.stages):
            lines.append(f"Stage {i + 1} ({s.name}): {s.engine}, {len(s.tanks)} x {s.tanks[0] if s.tanks else '-'}; "
                         f"flies {', '.join(s.phases)}; delta-v {s.delta_v:.0f} m/s")
        lines += ["", f"The craft has {self.craft.stage_count()} stages. The first press ignites the bottom stage; "
                      "each later press decouples the stage below and ignites the next one"]
        if "parachute" in self.mission.needs:
            lines[-1] += "; the last press deploys the parachutes."
        else:
            lines[-1] += "."
        return "\n".join(lines)


# ---- Part selection ---------------------------------------------------------------------------


def _node_size(part: Part, node_id: str) -> int | None:
    """The diameter class of a stack node: its own ``size``, else the part's only bulkhead."""
    node = part.nodes[node_id]
    if node.size is not None:
        return node.size
    known = [SIZE[b] for b in part.bulkheads if b in SIZE]
    return known[0] if len(known) == 1 else None


def _propellant(part: Part, density: dict[str, float]) -> float:
    return sum(max_amount * density.get(name, 0.0) for name, (_, max_amount) in part.resources.items())


def _wet(part: Part, density: dict[str, float]) -> float:
    return part.mass + _propellant(part, density)


def _is_tank(part: Part) -> bool:
    return (
        part.top is not None and part.bottom is not None and part.allow_stack and part.accepts_stack
        and not part.is_separator and not part.is_engine and not part.is_decoupler
        and part.fuel("LiquidFuel") > 0 and part.fuel("Oxidizer") > 0
    )


def _tanks(cat: Catalogue, size: int) -> list[Part]:
    out = []
    for p in cat.parts.values():
        if not _is_tank(p) or _node_size(p, "top") != size or _node_size(p, "bottom") != size:
            continue
        if _propellant(p, cat.density) <= p.mass:
            continue  # a tank that holds less propellant than it weighs is not a tank
        out.append(p)
    return sorted(out, key=lambda p: (-p.fuel("LiquidFuel", "Oxidizer") / p.mass, p.mass, p.name))


def _engines(cat: Catalogue, size: int, *, bottom: bool, landing: bool) -> list[Part]:
    """Liquid engines of this diameter that can sit at the bottom of a stage."""
    out = []
    for p in cat.parts.values():
        if not p.is_engine or p.top is None or not p.allow_stack or _node_size(p, "top") != size:
            continue
        if p.bottom is not None and _node_size(p, "bottom") != size:
            continue
        if p.bottom is None and not bottom:
            continue  # nothing can be hung under it, so it cannot carry a decoupler
        modes = [e for e in p.engines if e.engine_type == "LiquidFuel"]
        if not modes or modes[0].thrust_sl <= 0 or modes[0].isp_vac <= 0:
            continue
        if landing and (not modes[0].throttleable or modes[0].gimbal <= 0):
            continue  # a landing engine must throttle and steer
        out.append(p)
    return sorted(out, key=lambda p: (-p.engines[0].isp_vac, p.mass, p.name))


def _decoupler(cat: Catalogue, size: int) -> Part | None:
    """A stack decoupler of this diameter that separates at its top node."""
    for p in sorted(cat.parts.values(), key=lambda p: (p.mass, p.name)):
        if not p.is_decoupler or p.is_separator or not p.allow_stack or p.decoupler is None:
            continue
        if p.decoupler.explosive_node != "top" or p.top is None or p.bottom is None:
            continue
        if _node_size(p, "top") == size and _node_size(p, "bottom") == size:
            return p
    return None


def _adapter(cat: Catalogue, small: int) -> Part | None:
    """The lightest part whose top node is ``small`` and whose bottom node is one size wider."""
    for p in sorted(cat.parts.values(), key=lambda p: (p.mass, p.name)):
        if p.top is None or p.bottom is None or not p.allow_stack or not p.accepts_stack or p.is_separator:
            continue
        if _node_size(p, "top") == small and _node_size(p, "bottom") == small + 1:
            return p
    return None


def _command_part(cat: Catalogue, crew: int) -> tuple[Part | None, str]:
    """The command part that carries ``crew`` kerbals, or a probe when crew is 0.

    Only parts whose top and bottom nodes have a diameter class are candidates: a stage is one
    diameter all the way down, and a part with unsized nodes (the Mk2 drone core) cannot be
    matched to one.
    """
    cores = [p for p in cat.parts.values() if p.is_command and p.top is not None and p.bottom is not None
             and _node_size(p, "top") is not None and _node_size(p, "bottom") is not None]
    if crew > 0:
        pods = sorted((p for p in cores if p.crew >= crew), key=lambda p: (p.mass, p.name))
        if pods:
            return pods[0], ""
        return None, f"no pod carries {crew} kerbals; a probe is used instead"
    probes = sorted((p for p in cores if p.is_probe and p.torque is not None),
                    key=lambda p: (-(p.torque or (0.0, 0.0, 0.0))[0], p.mass, p.name))
    if probes:
        return probes[0], ""
    if cores:
        return sorted(cores, key=lambda p: (p.mass, p.name))[0], ""
    return None, "the catalogue has no command part"


# ---- The stage solver ------------------------------------------------------------------------


@dataclass(slots=True)
class _Stage:
    name: str
    phases: tuple[Phase, ...]
    tanks: list[Part]
    engine: Part
    adapters: list[Part]
    size: int

    @property
    def required(self) -> float:
        return sum(p.delta_v for p in self.phases)

    def dry(self, density: dict[str, float]) -> float:
        return sum(p.mass for p in self.tanks) + sum(p.mass for p in self.adapters) + self.engine.mass

    def propellant(self, density: dict[str, float]) -> float:
        return (_propellant(self.engine, density) + sum(_propellant(p, density) for p in self.tanks)
                + sum(_propellant(p, density) for p in self.adapters))

    def wet(self, density: dict[str, float]) -> float:
        return self.dry(density) + self.propellant(density)

    def evaluate(self, density: dict[str, float], payload: float) -> tuple[float, list[tuple[Phase, float]]]:
        """(delta-v the stage delivers, [(phase, its thrust-to-weight ratio at its start)]).

        The stage burns through its phases in order. Each ratio is measured with the mass the
        stage has at the start of that phase, against the gravity of the body the phase happens
        on. Propellant left after the last phase still counts as delta-v; a phase the stage runs
        dry inside counts only for what it delivered before that.
        """
        mode = self.engine.engines[0]
        m_end = payload + self.dry(density)
        m = payload + self.wet(density)
        ratios: list[tuple[Phase, float]] = []
        delivered = 0.0
        isp = mode.isp_vac
        for phase in self.phases:
            body = BODIES[phase.twr_body]
            thrust = mode.thrust_sl if _at_surface_in_air(phase) else mode.thrust_vac
            ratios.append((phase, thrust / (m * body.surface_gravity)))
            isp = _isp_for(phase, mode.isp_sl, mode.isp_vac)
            if isp <= 0 or m <= m_end:
                continue
            m_next = m * math.exp(-phase.delta_v / (isp * G0))
            if m_next < m_end:  # the stage runs dry inside this phase
                delivered += isp * G0 * math.log(m / m_end)
                m = m_end
            else:
                delivered += phase.delta_v
                m = m_next
        if m > m_end:  # propellant left over after the last phase still buys delta-v
            delivered += isp * G0 * math.log(m / m_end)
        return delivered, ratios


def _isp_for(phase: Phase, isp_sl: float, isp_vac: float) -> float:
    if phase.isp == "sl":
        return isp_sl
    if phase.isp == "vac":
        return isp_vac
    return (isp_sl + isp_vac) / 2  # "avg": half the burn in air, half in vacuum


def _at_surface_in_air(phase: Phase) -> bool:
    return phase.kind in ("launch", "hop", "landing") and BODIES[phase.body].has_atmosphere


def _solve_stage(name: str, phases: tuple[Phase, ...], cat: Catalogue, payload: float, size: int, *,
                 adapters: list[Part], bottom: bool, landing: bool) -> _Stage | None:
    """The lightest stage of this diameter that meets its delta-v and every phase's ratio."""
    required = sum(p.delta_v for p in phases)
    tanks, engines = _tanks(cat, size), _engines(cat, size, bottom=bottom, landing=landing)
    best: tuple[float, _Stage] | None = None
    for engine in engines:
        for tank in tanks:
            for n in range(1, MAX_TANKS + 1):
                stage = _Stage(name, phases, [tank] * n, engine, adapters, size)
                dv, ratios = stage.evaluate(cat.density, payload)
                if dv < required or any(ratio < phase.min_twr for phase, ratio in ratios):
                    continue
                mass = stage.wet(cat.density)
                if best is None or mass < best[0]:
                    best = (mass, stage)
    return best[1] if best else None


# ---- The payload stack ------------------------------------------------------------------------


@dataclass(slots=True)
class _Payload:
    cmd: Part
    inline: list[Part]  # under the command part, top to bottom
    top: Part | None  # the parachute on the command part's top node
    surface: list[Placement]  # parts on the command part's side
    mass: float
    warnings: list[str]
    notes: list[str]


def _chutes_needed(dry_mass: float, body: Body) -> int:
    """How many Mk16-class parachutes bring ``dry_mass`` down at ``SAFE_TOUCHDOWN``."""
    density = body.sea_level_pressure * 1000.0 / (287.0 * 288.0)  # dry air at sea level
    per_chute = 0.5 * density * SAFE_TOUCHDOWN**2 * 500.0 / G0  # 500 is the Mk16's drag area
    return max(1, min(MAX_CHUTES, math.ceil(dry_mass * 1000.0 / per_chute))) if per_chute > 0 else 1


def _build_payload(cat: Catalogue, mission: Mission, cmd: Part, chutes: int, boot: str) -> _Payload:
    top_size, bottom_size = _node_size(cmd, "top"), _node_size(cmd, "bottom")
    warnings: list[str] = []
    notes: list[str] = []
    inline: list[Part] = []
    surface: list[Placement] = []
    top: Part | None = None
    n = 0

    def next_id(part: Part, tag: str) -> str:
        nonlocal n
        n += 1
        return f"{part.name}#{tag}{n}"

    if "heat_shield" in mission.needs:
        shields = sorted((p for p in cat.parts.values() if p.is_heat_shield and p.top is not None and p.bottom is not None
                          and _node_size(p, "top") == bottom_size and _node_size(p, "bottom") == bottom_size),
                         key=lambda p: (p.mass, p.name))
        if shields:
            inline.append(shields[0])
        else:
            warnings.append(f"no heat shield fits under {cmd.name}; the craft re-enters without one")

    kos = sorted((p for p in cat.parts.values() if p.is_kos), key=lambda p: (p.mass, p.name))
    if not kos:
        warnings.append("kOS is not installed, so the craft carries no flight computer")
    else:
        in_line = [p for p in kos if p.top is not None and p.bottom is not None
                   and _node_size(p, "top") == bottom_size and _node_size(p, "bottom") == bottom_size]
        radial = [p for p in kos if p.allow_surface and p.surface]
        if in_line:
            inline.insert(0, in_line[0])
        elif radial:
            surface.append(Placement(radial[0].name, id=next_id(radial[0], "cpu"), attach="surface", parent=cmd.name,
                                     azimuth_deg=67.5, height=0.0, boot_file=boot))
        else:
            warnings.append("no kOS computer fits this command part; the flight script has nothing to run on")

    if "parachute" in mission.needs:
        stack_chutes = sorted((p for p in cat.parts.values() if p.is_parachute and p.bottom is not None
                               and _node_size(p, "bottom") == top_size),
                              key=lambda p: (-(p.parachute.drag if p.parachute else 0.0), p.mass, p.name))
        radial_chutes = sorted((p for p in cat.parts.values() if p.is_parachute and p.surface and p.allow_surface
                                and p.bottom is None),
                               key=lambda p: (-(p.parachute.drag if p.parachute else 0.0), p.mass, p.name))
        if not stack_chutes:
            warnings.append(f"no parachute fits on top of {cmd.name}; the craft has none")
        else:
            top = stack_chutes[0]
            for i in range(chutes - 1):
                if radial_chutes and cmd.accepts_surface:
                    surface.append(Placement(radial_chutes[0].name, id=next_id(radial_chutes[0], "chute"),
                                             attach="surface", parent=cmd.name, azimuth_deg=90.0 * i, height=0.0))
                else:
                    warnings.append(f"only one parachute fits; {chutes} are needed to land this mass gently")
                    break

    if "solar" in mission.needs:
        panels = sorted((p for p in cat.parts.values() if p.is_solar and p.allow_surface),
                        key=lambda p: (-p.solar_rate / max(p.mass, 1e-6), p.name))
        if panels and cmd.accepts_surface:
            for i in range(4):
                surface.append(Placement(panels[0].name, id=next_id(panels[0], "panel"), attach="surface",
                                         parent=cmd.name, azimuth_deg=45.0 + 90.0 * i, height=0.0))
        else:
            warnings.append("no solar panel can be fitted to the command part")

    if "antenna" in mission.needs:
        reach = BODIES[mission.target].orbit_radius if mission.target else BODIES[mission.home].radius + 600_000
        antennas = sorted((p for p in cat.parts.values() if p.is_antenna and p.allow_surface and not p.is_command
                           and p.antenna_range >= reach), key=lambda p: (p.mass, p.name))
        if not antennas:
            antennas = sorted((p for p in cat.parts.values() if p.is_antenna and p.allow_surface and not p.is_command),
                              key=lambda p: (-p.antenna_range, p.name))
            if antennas:
                warnings.append("no antenna reaches the target; the longest-range one is fitted instead")
        if antennas and cmd.accepts_surface:
            surface.append(Placement(antennas[0].name, id=next_id(antennas[0], "antenna"), attach="surface",
                                     parent=cmd.name, azimuth_deg=22.5, height=0.1))
        else:
            warnings.append("no antenna can be fitted to the command part")

    parts = [cmd] + inline + ([top] if top else []) + [cat[p.name] for p in surface]
    mass = sum(_wet(p, cat.density) for p in parts)
    return _Payload(cmd, inline, top, surface, mass, warnings, notes)


# ---- The designer -----------------------------------------------------------------------------


def design(mission: str | Mission, crew: int, catalogue: Catalogue, *, seed: int = 0) -> Design:
    """Design a rocket for a mission preset and a crew count.

    The stages are the mission's groups, top stage first. Each is sized for its own delta-v with
    everything above it as payload. Raises :class:`DesignError` when the catalogue cannot support
    the mission.
    """
    m = preset(mission) if isinstance(mission, str) else mission
    if crew not in m.crew_options:
        raise DesignError(f"{m.title} takes {' or '.join(map(str, m.crew_options))} kerbals, not {crew}")
    name = f"{m.id}_crew{crew}"
    boot = f"/boot/{name}.ks"
    home = BODIES[m.home]
    warnings: list[str] = []
    notes: list[str] = []

    cmd, note = _command_part(catalogue, crew)
    if note:
        warnings.append(note)
    if cmd is None:
        raise DesignError("the catalogue has no command part")
    top_size = _node_size(cmd, "bottom")
    if top_size is None or _node_size(cmd, "top") is None:
        raise DesignError(f"{cmd.name} has no sized stack nodes")
    stage_count = len(m.groups)
    size_options = [[top_size]] + [list(range(top_size, MAX_STAGE_SIZE + 1)) for _ in range(stage_count - 1)]

    best: tuple[float, list[_Stage], _Payload] | None = None
    chutes = 1 if "parachute" in m.needs else 0
    for _ in range(4):  # the chute count depends on the dry mass, which depends on the chutes
        payload = _build_payload(catalogue, m, cmd, chutes, boot)
        found: tuple[float, list[_Stage], _Payload] | None = None
        for sizes in itertools.product(*size_options):
            if any(b < a for a, b in zip(sizes, sizes[1:])):
                continue
            stages: list[_Stage] = []
            above = payload.mass
            ok = True
            for i, group in enumerate(m.groups):
                phases = tuple(m.phase(n) for n in group)
                adapters: list[Part] = []
                if i + 1 < stage_count:
                    for s in range(sizes[i], sizes[i + 1]):
                        adapter = _adapter(catalogue, s)
                        if adapter is None:
                            ok = False
                            break
                        adapters.append(adapter)
                if not ok:
                    break
                stage = _solve_stage(f"stage{i + 1}", phases, catalogue, above, sizes[i], adapters=adapters,
                                     bottom=i == stage_count - 1, landing=_lands(phases))
                if stage is None:
                    ok = False
                    break
                stages.append(stage)
                above += stage.wet(catalogue.density) + (_decoupler(catalogue, sizes[i + 1]).mass  # type: ignore[union-attr]
                                                          if i + 1 < stage_count else 0.0)
            if ok:
                total = sum(s.wet(catalogue.density) for s in stages)
                if found is None or total < found[0]:
                    found = (total, stages, payload)
        if found is None:
            raise DesignError(
                f"no rocket in this catalogue can fly {m.title} with {crew} kerbals: "
                f"the stages need {', '.join(f'{sum(m.phase(n).delta_v for n in g):.0f}' for g in m.groups)} m/s"
            )
        best = found
        if not chutes:
            break
        dry = payload.mass + sum(s.dry(catalogue.density) for s in found[1])
        need = _chutes_needed(dry, home)
        if need == chutes:
            break
        chutes = need
    assert best is not None
    _, stages, payload = best
    warnings.extend(payload.warnings)

    placements = _placements(catalogue, payload, stages, m, boot, notes)
    c = craftmod.place(name, placements, catalogue, seed=seed)
    craftmod.finalize_staging(c, catalogue)
    craftmod.assign_ignitions(c, _events(c, placements, stages, catalogue))
    problems = craftmod.check(c, catalogue)
    if problems:
        raise DesignError("the designed craft does not check out: " + "; ".join(problems))

    reports: list[StageReport] = []
    above = payload.mass
    for i, stage in enumerate(stages):
        dv, ratios = stage.evaluate(catalogue.density, above)
        mode = stage.engine.engines[0]
        tight = min(ratios, key=lambda pr: pr[1] - pr[0].min_twr) if ratios else None
        reports.append(StageReport(
            name=stage.name, phases=tuple(p.name for p in stage.phases), tanks=[t.name for t in stage.tanks],
            engine=stage.engine.name, adapters=[a.name for a in stage.adapters], thrust_sl=mode.thrust_sl,
            thrust_vac=mode.thrust_vac, isp_sl=mode.isp_sl, isp_vac=mode.isp_vac,
            dry_mass=stage.dry(catalogue.density), propellant=stage.propellant(catalogue.density), payload=above,
            delta_v=dv, required=stage.required,
            twr=tight[1] if tight else 0.0, twr_phase=tight[0].name if tight else "",
            twr_body=tight[0].twr_body if tight else "", min_twr=tight[0].min_twr if tight else 0.0))
        above += stage.wet(catalogue.density)

    info = [catalogue[p.name] for p in c.parts]
    wet = sum(_wet(p, catalogue.density) for p in info)
    return Design(
        name=name, mission=m, crew=crew, craft=c, stages=reports,
        total_delta_v=sum(r.delta_v for r in reports), total_mass=wet,
        dry_mass=sum(p.mass for p in info), cost=sum(p.cost for p in info), part_count=len(c.parts),
        warnings=warnings, notes=notes)


def _lands(phases: tuple[Phase, ...]) -> bool:
    return any(p.kind == "landing" and p.min_twr > 0 for p in phases)


def _placements(cat: Catalogue, payload: _Payload, stages: list[_Stage], mission: Mission, boot: str,
                notes: list[str]) -> list[Placement]:
    """The whole rocket as placements: the command part is the root, everything hangs below it."""
    cmd = payload.cmd
    out: list[Placement] = [Placement(cmd.name, parent=None)]
    if payload.top is not None:
        out.append(Placement(payload.top.name, id=f"{payload.top.name}#top", parent=cmd.name,
                             parent_node="top", child_node="bottom"))
    out.extend(payload.surface)
    parent, parent_bottom = cmd.name, _node_size(cmd, "bottom")
    for part in payload.inline:
        if _node_size(part, "top") != parent_bottom:
            raise DesignError(f"{part.name} does not fit under what is above it")
        out.append(Placement(part.name, id=f"{part.name}#in{len(out)}", parent=parent,
                             parent_node="bottom", child_node="top",
                             boot_file=boot if part.is_kos else None))
        parent, parent_bottom = out[-1].id, _node_size(part, "bottom")  # type: ignore[assignment]

    for i, stage in enumerate(stages):
        group = f"stage{i + 1}"
        for j, tank in enumerate(stage.tanks):
            if _node_size(tank, "top") != parent_bottom:
                raise DesignError(f"{tank.name} ({DIAMETER[_node_size(tank, 'top') or 0]} m) does not fit "
                                  f"under the {DIAMETER[parent_bottom or 0]} m part above it")
            out.append(Placement(tank.name, id=f"{group}_tank{j}", parent=parent, group=group))
            parent, parent_bottom = out[-1].id, _node_size(tank, "bottom")  # type: ignore[assignment]
        if _node_size(stage.engine, "top") != parent_bottom:
            raise DesignError(f"{stage.engine.name} does not fit under its tanks")
        out.append(Placement(stage.engine.name, id=f"{group}_engine", parent=parent, group=group))
        parent = out[-1].id
        parent_bottom = _node_size(stage.engine, "bottom") if stage.engine.bottom is not None else None
        for j, adapter in enumerate(stage.adapters):
            if _node_size(adapter, "top") != parent_bottom:
                raise DesignError(f"{adapter.name} does not fit under the stage above it")
            out.append(Placement(adapter.name, id=f"{group}_adapter{j}", parent=parent, group=group))
            parent, parent_bottom = out[-1].id, _node_size(adapter, "bottom")  # type: ignore[assignment]
        if i + 1 < len(stages):
            size = stages[i + 1].size
            decoupler = _decoupler(cat, size)
            if decoupler is None or parent_bottom != size:
                raise DesignError(f"no decoupler joins a {DIAMETER[parent_bottom or 0]} m stage to a {DIAMETER[size]} m one")
            out.append(Placement(decoupler.name, id=f"{group}_decoupler", parent=parent, group=group))
            parent, parent_bottom = out[-1].id, size  # type: ignore[assignment]

    if _lands(tuple(p for s in stages for p in s.phases)):
        leg_stage = next(s for s in stages if _lands(s.phases))
        legs = sorted((p for p in cat.parts.values() if p.is_leg and p.allow_surface and not p.is_engine),
                      key=lambda p: (p.mass, p.name))
        lowest = leg_stage.tanks[-1]
        if not legs or not lowest.accepts_surface:
            notes.append("no landing leg could be fitted; the craft lands on its engine")
        else:
            bottom, top = lowest.node("bottom"), lowest.node("top")
            height = (bottom.pos[1] + 0.2 * (top.pos[1] - bottom.pos[1])) if bottom and top else 0.0  # type: ignore[union-attr]
            for k in range(4):
                out.append(Placement(legs[0].name, id=f"{legs[0].name}#leg{k}", attach="surface",
                                     parent=f"{leg_stage.name}_tank{len(leg_stage.tanks) - 1}",
                                     azimuth_deg=45.0 + 90.0 * k, height=height))
            notes.append("leg length is not modelled; check in the VAB that the craft stands on its legs")
    return out


def _events(c: Craft, placements: list[Placement], stages: list[_Stage], cat: Catalogue) -> list[list[int]]:
    """The spacebar presses in flight order, each as the part indices it activates.

    First the bottom stage's engine. Then, for each stage above it from the bottom up, the
    decoupler under it together with its own engine. Last the parachutes. A heat shield is not
    staged: its config turns staging off.
    """
    order = craftmod.placement_order(placements)
    index = {p.id: i for i, p in enumerate(order) if p.id is not None}
    groups: dict[str, list[int]] = {}
    for p in order:
        if p.group and p.id in index:
            groups.setdefault(p.group, []).append(index[p.id])

    def staged(name: str) -> list[int]:
        return [i for i in groups.get(name, []) if cat[c.parts[i].name].is_engine]

    def decoupler(name: str) -> list[int]:
        return [i for i in groups.get(name, []) if cat[c.parts[i].name].is_decoupler]

    events = [staged(stages[-1].name)]
    for stage in reversed(stages[:-1]):
        events.append(decoupler(stage.name) + staged(stage.name))
    chutes = [i for i, p in enumerate(c.parts) if cat[p.name].is_parachute]
    if chutes:
        events.append(chutes)
    return events
