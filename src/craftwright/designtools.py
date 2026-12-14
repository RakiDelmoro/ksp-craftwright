"""Design tools: what the LLM calls to design a spacecraft.

The LLM decides everything a designer decides: which command part, how many stages, which engine
and tanks in each, which mission phase each stage flies, what hangs on the outside. This module
does what a designer does not do by hand: it looks parts up in the catalogue, works out the mass,
delta-v and thrust-to-weight of what was chosen, joins the parts node to node, numbers the stages,
writes the ``.craft`` file and checks it.

A design is a plain object (see :data:`DESIGN_SCHEMA`):

* ``command``: the part that carries the crew, or the probe core.
* ``top``: parts stacked on top of the command part, bottom one first (usually a parachute).
* ``inline``: parts stacked under the command part, top to bottom (a heat shield, a battery).
* ``surface``: parts on the side of the command part or of a stage's lowest tank (solar panels,
  antennas, legs).
* ``stages``: top stage first; each has an ``engine``, its ``tanks`` top to bottom, and the
  mission ``phases`` it flies.

``analyse`` reports what a design works out to without writing anything; ``build`` writes the file
when the design checks out. Both return ``ok`` and a list of ``problems`` rather than raising, so
the LLM can correct the design and try again.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

from . import craft as craftmod
from .llm import validate
from .missions import BODIES, G0, Mission, Phase
from .parts import Catalogue, Part

__all__ = [
    "DesignToolError",
    "Bench",
    "DESIGN_SCHEMA",
    "SIZE",
    "DIAMETER",
    "PAD_HEIGHT_LIMIT",
    "PAD_MASS_LIMIT",
    "height_estimate",
    "staging_table",
    "resolve_part",
    "node_size",
    "propellant",
    "wet_mass",
    "adapter",
    "decoupler",
    "isp_for",
    "at_surface_in_air",
    "name_problem",
]

SIZE = {"size0": 0, "size1": 1, "size2": 2, "size3": 3}
DIAMETER = {0: 0.625, 1: 1.25, 2: 2.5, 3: 3.75}
_DIAMETER_TO_SIZE = {v: k for k, v in DIAMETER.items()}
# The launch pad's height limit in metres at its first upgrade level; a taller craft is refused
# by the game. Raise it when the pad is upgraded (36 m at the second level, none at the third).
PAD_HEIGHT_LIMIT = 20.0
# The launch pad's mass limit in tonnes at its first upgrade level, in the game's own words:
# "The LaunchPad can't support vessels heavier than 18t". Raise it when the pad is upgraded.
PAD_MASS_LIMIT = 18.0
# The game measures a craft by its models, which the design tools do not have: they know where
# the nodes are. A stacked part's model reaches a little beyond its end nodes, and a part on a
# surface can reach far beyond where it is attached (an antenna stands half a metre above its
# mount, a landing leg hangs a metre below it). On the one craft measured both ways the models
# reached 0.07 m beyond a stack node and 1.02 m beyond a surface mount; these allowances are
# larger, so the estimate errs on the high side. A long part on a surface, such as a radial
# booster, is not modelled.
_STACK_REACH = 0.25
_SURFACE_REACH = 1.5
ROLES = (
    "engine", "tank", "pod", "probe", "decoupler", "separator", "parachute", "radial_parachute",
    "heat_shield", "leg", "solar", "antenna", "battery", "rcs", "adapter", "clamp",
)


class DesignToolError(ValueError):
    """A design tool was called with an unknown name or arguments that do not fit its schema."""


_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9 _.\-]*")

# What a mission's ``needs`` entries are satisfied by.
_NEEDS = {
    "heat_shield": lambda p: p.is_heat_shield,
    "parachute": lambda p: p.is_parachute,
    "legs": lambda p: p.is_leg,
    "solar": lambda p: p.is_solar,
    "antenna": lambda p: p.is_antenna,
}

# The places (as ``_report`` names them) whose parts are never jettisoned: everything on the
# command part, and the top stage, which nothing decouples.
_STAYS = frozenset({"the command part", "the 'top' list", "the 'inline' list",
                    "the surface of command", "the surface of stage1", "stage1"})


# ---- Catalogue helpers ------------------------------------------------------------------------


def node_size(part: Part, node_id: str) -> int | None:
    """The diameter class of a stack node: its own ``size``, else the part's only bulkhead."""
    node = part.nodes[node_id]
    if node.size is not None:
        return node.size
    known = [SIZE[b] for b in part.bulkheads if b in SIZE]
    return known[0] if len(known) == 1 else None


def propellant(part: Part, density: Mapping[str, float]) -> float:
    """Tonnes of propellant the part holds when full."""
    return sum(max_amount * density.get(name, 0.0) for name, (_, max_amount) in part.resources.items())


def wet_mass(part: Part, density: Mapping[str, float]) -> float:
    return part.mass + propellant(part, density)


def is_tank(part: Part) -> bool:
    return (
        part.top is not None and part.bottom is not None and part.allow_stack and part.accepts_stack
        and not part.is_separator and not part.is_engine and not part.is_decoupler
        and part.fuel("LiquidFuel") > 0 and part.fuel("Oxidizer") > 0
    )


def decoupler(cat: Catalogue, size: int) -> Part | None:
    """The lightest stack decoupler of this diameter that separates at its top node."""
    for p in sorted(cat.parts.values(), key=lambda p: (p.mass, p.name)):
        if not p.is_decoupler or p.is_separator or not p.allow_stack or p.decoupler is None:
            continue
        if p.decoupler.explosive_node != "top" or p.top is None or p.bottom is None:
            continue
        if node_size(p, "top") == size and node_size(p, "bottom") == size:
            return p
    return None


def adapter(cat: Catalogue, small: int) -> Part | None:
    """The lightest part whose top node is ``small`` and whose bottom node is one size wider."""
    for p in sorted(cat.parts.values(), key=lambda p: (p.mass, p.name)):
        if p.top is None or p.bottom is None or not p.allow_stack or not p.accepts_stack or p.is_separator:
            continue
        if node_size(p, "top") == small and node_size(p, "bottom") == small + 1:
            return p
    return None


def isp_for(phase: Phase, isp_sl: float, isp_vac: float) -> float:
    if phase.isp == "sl":
        return isp_sl
    if phase.isp == "vac":
        return isp_vac
    return (isp_sl + isp_vac) / 2  # "avg": half the burn in air, half in vacuum


def at_surface_in_air(phase: Phase) -> bool:
    return phase.kind in ("launch", "hop", "landing") and BODIES[phase.body].has_atmosphere


def height_estimate(craft: craftmod.Craft, catalogue: Catalogue) -> float:
    """How tall ``craft`` is expected to stand, in metres, from where its parts' nodes are.

    Stacked parts are measured from node to node; a part on a surface is taken to reach
    ``_SURFACE_REACH`` above and below the point it is attached at. The real height is the span
    of the parts' models, which only the page can measure once the model files are there.
    """
    low = high = None
    for p in craft.parts:
        info = catalogue[p.name]
        if p.attach == "surface":
            node = info.node("attach")
            y = p.pos[1] + craftmod.q_rot(p.rot, node.pos)[1] if node is not None else p.pos[1]
            ys = (y - _SURFACE_REACH, y + _SURFACE_REACH)
        else:
            ys = [p.pos[1] + craftmod.q_rot(p.rot, info.node(k).pos)[1]  # type: ignore[union-attr]
                  for k in info.nodes if info.node(k) is not None]
            ys = (min(ys) - _STACK_REACH, max(ys) + _STACK_REACH) if ys else (p.pos[1], p.pos[1])
        low = ys[0] if low is None else min(low, ys[0])
        high = ys[1] if high is None else max(high, ys[1])
    return 0.0 if low is None or high is None else high - low


def _height_problem(height: float) -> str | None:
    """Why a craft of this height cannot be launched, or None when it can."""
    if height <= PAD_HEIGHT_LIMIT:
        return None
    return (f"the craft would stand about {height:.2f} m tall and the launch pad takes at most "
            f"{PAD_HEIGHT_LIMIT:g} m; use fewer or shorter tanks, or mount the parts on its surface lower down")


def _mass_problem(mass: float) -> str | None:
    """Why a craft of this mass cannot be launched, or None when it can."""
    if mass <= PAD_MASS_LIMIT:
        return None
    return (f"the craft would weigh {mass:.2f} t and the launch pad takes at most {PAD_MASS_LIMIT:g} t; "
            "use fewer or smaller tanks")


def resolve_part(catalogue: Catalogue, name: str) -> Part | None:
    """The part a design names: by its name, or failing that by its title.

    The model reads titles ("FL-T400 Fuel Tank") and often sends the first words ("FL-T400"). A
    unique title match resolves; an unknown or ambiguous name does not, so a typo is still said.
    """
    part = catalogue.get(name)
    if part is not None:
        return part
    folded = name.strip().casefold()
    if not folded:
        return None
    hits = [p for p in catalogue.parts.values()
            if p.name.casefold() == folded or p.title.casefold() == folded
            or p.title.casefold().startswith(folded + " ")]
    return hits[0] if len(hits) == 1 else None


def staging_table(craft: craftmod.Craft, catalogue: Catalogue) -> list[dict[str, Any]]:
    """What each press of the staging key does, in flight order.

    Read from the craft file's own ``ignite`` numbers, so a craft can be flown without the design
    that made it.
    """
    rows = []
    for stage in sorted({p.ignite for p in craft.parts if p.ignite >= 0}, reverse=True):
        fired = [p for p in craft.parts if p.ignite == stage]
        rows.append({
            "press": len(rows) + 1,
            "stage_number": stage,
            "activates": sorted({p.name for p in fired}),
            "ignites_engines": sorted({p.name for p in fired if catalogue[p.name].is_engine}),
            "decouples": sorted({p.name for p in fired if catalogue[p.name].is_decoupler}),
            "deploys_parachutes": sorted({p.name for p in fired if catalogue[p.name].is_parachute}),
        })
    return rows


# ---- Part records -----------------------------------------------------------------------------


def _record(part: Part, density: Mapping[str, float]) -> dict[str, Any]:
    rec: dict[str, Any] = {"name": part.name, "title": part.title, "mass_t": round(part.mass, 4),
                           "cost": round(part.cost)}
    if part.top is not None:
        rec["top_diameter_m"] = DIAMETER.get(node_size(part, "top") or -1)
    if part.bottom is not None:
        rec["bottom_diameter_m"] = DIAMETER.get(node_size(part, "bottom") or -1)
    if not part.stack:
        rec["surface_only"] = True
    if part.engines:
        e = part.engines[0]
        rec.update(thrust_vac_kN=round(e.thrust_vac, 1), thrust_sl_kN=round(e.thrust_sl, 1),
                   isp_vac_s=round(e.isp_vac), isp_sl_s=round(e.isp_sl), gimbal_deg=e.gimbal,
                   throttleable=e.throttleable, engine_type=e.engine_type)
    units = {name: round(max_amount) for name, (_, max_amount) in part.resources.items() if max_amount > 0}
    if units:
        rec["propellant_units"] = units
        rec["propellant_t"] = round(propellant(part, density), 3)
    if part.crew:
        rec["crew"] = part.crew
    if part.torque:
        rec["torque_kNm"] = round(max(part.torque), 2)
    if part.parachute:
        rec["parachute"] = {"drag": part.parachute.drag, "deploy_altitude_m": part.parachute.deploy_altitude,
                            "min_pressure_atm": part.parachute.min_pressure}
        rec["stacks_on_top"] = part.bottom is not None  # a stack parachute's bottom node may be missing a size
    if part.decoupler:
        rec["decoupler"] = {"radial": part.decoupler.radial, "omni": part.decoupler.omni}
    if part.is_solar:
        rec["charge_rate"] = round(part.solar_rate, 2)
    if part.is_antenna and not part.is_command:
        rec["range_m"] = part.antenna_range
    if part.is_rcs:
        rec["rcs_power_kN"] = part.rcs_power
    if part.is_heat_shield:
        rec["ablator"] = round(part.resources.get("Ablator", (0.0, 0.0))[1])
    if part.is_leg:
        rec["crash_tolerance"] = part.crash_tolerance
    return rec


def _role_matches(part: Part) -> dict[str, bool]:
    stack = part.top is not None and part.bottom is not None
    liquid = any(e.engine_type == "LiquidFuel" for e in part.engines)
    return {
        "engine": part.is_engine and part.top is not None and part.allow_stack and liquid,
        "tank": is_tank(part),
        "pod": part.is_pod and stack,
        "probe": part.is_probe and stack,
        "decoupler": bool(part.decoupler) and not part.is_separator and part.allow_stack and stack
        and part.decoupler.explosive_node == "top",  # type: ignore[union-attr]
        "separator": part.is_separator and stack,
        "parachute": part.is_parachute and part.bottom is not None,
        "radial_parachute": part.is_parachute and part.bottom is None and part.allow_surface,
        "heat_shield": part.is_heat_shield and stack,
        "leg": part.is_leg and part.allow_surface,
        "solar": part.is_solar and part.allow_surface,
        "antenna": part.is_antenna and part.allow_surface and not part.is_command,
        "battery": part.is_battery and (part.allow_surface or stack),
        "rcs": part.is_rcs and part.allow_surface,
        "adapter": stack and node_size(part, "top") is not None and node_size(part, "bottom") is not None
        and node_size(part, "top") != node_size(part, "bottom") and not part.is_pod,
        "clamp": part.is_launch_clamp,
    }


def _sort_key(role: str, part: Part, density: Mapping[str, float]) -> tuple:
    if role == "engine":
        return (-part.engines[0].isp_vac, part.mass, part.name)
    if role == "tank":
        return (-part.fuel("LiquidFuel", "Oxidizer") / max(part.mass, 1e-9), part.mass, part.name)
    return (part.mass, part.name)


# ---- Tool definitions -------------------------------------------------------------------------

_SURFACE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["part"],
    "properties": {
        "part": {"type": "string", "description": "Config name of a part that attaches to a surface."},
        "on": {"type": "string",
               "description": "Where it goes: 'command' (default) for the side of the command part, "
                              "or 'stageN' for the side of the lowest tank of stage N (stage1 is the top stage)."},
        "azimuth_deg": {"type": "number", "description": "Direction round the parent's axis, degrees; 0 = +X, 90 = +Z."},
        "height_m": {"type": "number", "description": "Height along the parent's axis, metres; 0 is its middle."},
        "count": {"type": "integer", "minimum": 1, "maximum": 8,
                  "description": "How many copies, spread evenly round the axis."},
    },
}

_STAGE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["engine", "tanks", "phases"],
    "properties": {
        "engine": {"type": "string", "description": "Config name of the stage's liquid engine; it sits under the tanks."},
        "tanks": {"type": "array", "items": {"type": "string"}, "minItems": 1,
                  "description": "Config names of the stage's tanks, top to bottom; repeat a name for several."},
        "phases": {"type": "array", "items": {"type": "string"}, "minItems": 1,
                   "description": "Names of the mission phases this stage flies, in flight order."},
    },
}

DESIGN_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["command", "stages"],
    "properties": {
        "command": {"type": "string", "description": "Config name of the command part (pod or probe core)."},
        "top": {"type": "array", "items": {"type": "string"},
                "description": "Parts stacked on top of the command part, bottom one first (usually one parachute)."},
        "inline": {"type": "array", "items": {"type": "string"},
                   "description": "Parts stacked under the command part, top to bottom (a heat shield, a battery)."},
        "surface": {"type": "array", "items": _SURFACE_SCHEMA,
                    "description": "Parts attached to the side of the command part or of a stage's lowest tank."},
        "stages": {"type": "array", "items": _STAGE_SCHEMA, "minItems": 1,
                   "description": "The stages, top stage first. Every mission phase belongs to exactly one stage."},
    },
}

TOOLS: tuple[dict[str, Any], ...] = (
    {
        "name": "list_parts",
        "description": "Search the parts catalogue by role. Returns compact records (mass in tonnes, thrust in kN, "
                       "Isp in seconds, propellant in tonnes, diameters in metres). Use it to see what exists before "
                       "choosing; use part_info for the full detail of one part.",
        "parameters": {
            "type": "object", "additionalProperties": False, "required": ["role"],
            "properties": {
                "role": {"type": "string", "enum": list(ROLES),
                         "description": "engine: liquid engines that stack. tank: liquid fuel/oxidiser tanks. pod: crewed "
                                        "command parts. probe: uncrewed cores. decoupler: stack decouplers. separator: "
                                        "omni separators. parachute: stack parachutes. radial_parachute: surface "
                                        "parachutes. heat_shield, leg, solar, antenna, battery, rcs: surface or stack "
                                        "parts of that kind. adapter: parts joining two "
                                        "diameters. clamp: launch clamps."},
                "diameter_m": {"type": "number", "enum": [0.625, 1.25, 2.5, 3.75],
                               "description": "Only parts whose stack node has this diameter."},
                "limit": {"type": "integer", "minimum": 1, "maximum": 100, "description": "Most records to return (default 30)."},
            },
        },
    },
    {
        "name": "part_info",
        "description": "Everything the catalogue knows about one part: its record, every attach node (diameter, "
                       "position along the part's axis in metres, direction), attach rules, resources and modules.",
        "parameters": {
            "type": "object", "additionalProperties": False, "required": ["part"],
            "properties": {"part": {"type": "string", "description": "Config name, as returned by list_parts."}},
        },
    },
    {
        "name": "mission_phases",
        "description": "The mission's flight phases in order, with the delta-v each needs (m/s, a 10% margin included), "
                       "which engine Isp applies (sl = sea level, vac = vacuum, avg = half and half), the body it "
                       "happens on, and the thrust-to-weight ratio the stage must have at its start (0 = no requirement).",
        "parameters": {"type": "object", "additionalProperties": False, "properties": {}},
    },
    {
        "name": "analyse",
        "description": "Work out what a design gives: for every stage its wet and dry mass, the delta-v it delivers "
                       "with the mass above it as payload, and the thrust-to-weight ratio at the start of each of its "
                       "phases. Writes nothing. Returns ok=false and a list of problems when the design is incomplete, "
                       "does not fit together, runs short of delta-v, has too little thrust or would stand taller "
                       "than the launch pad; and how tall the craft would stand.",
        "parameters": {
            "type": "object", "additionalProperties": False, "required": ["design"],
            "properties": {"design": DESIGN_SCHEMA},
        },
    },
    {
        "name": "build",
        "description": "Assemble a design, number its stages, write the .craft file and check it. Only writes when the "
                       "design has no problems. Returns the analysis, the file path, and what each press of the staging "
                       "key does.",
        "parameters": {
            "type": "object", "additionalProperties": False, "required": ["design"],
            "properties": {
                "design": DESIGN_SCHEMA,
                "name": {"type": "string", "description": "Craft name; letters, digits, spaces, '_', '-' and '.'."},
            },
        },
    },
    {
        "name": "finish",
        "description": "End the design session with a short summary of what was built.",
        "parameters": {
            "type": "object", "additionalProperties": False, "required": ["summary"],
            "properties": {"summary": {"type": "string", "description": "Two or three sentences."}},
        },
    },
)
_BY_NAME = {t["name"]: t for t in TOOLS}


def name_problem(name: str) -> str | None:
    """Why a craft name cannot be used, or None when it can.

    The name is the craft file's name, so it has to be one path segment Windows accepts: no ``/``
    or ``\\``, no trailing dot or space (Windows drops them), and short enough for a path under
    the KSP folder.
    """
    if not name or len(name) > 60 or not _NAME.fullmatch(name) or name[-1] in " .":
        return (f"craft name {name!r} cannot be used: use 1 to 60 letters, digits, spaces, '_', '-' and '.', "
                "starting with a letter or digit and not ending with a space or a dot")
    return None


# ---- The workbench ----------------------------------------------------------------------------


@dataclass(slots=True)
class _StageParts:
    index: int  # 1 is the top stage
    tanks: list[Part]
    adapters: list[Part]
    engine: Part
    phases: list[Phase]
    decoupler_above: Part | None = None
    decoupler_below: Part | None = None
    payload: float = 0.0
    dry: float = 0.0
    prop: float = 0.0
    delta_v: float = 0.0
    ratios: list[tuple[Phase, float]] = field(default_factory=list)

    def parts(self) -> list[Part]:
        """The stage's own parts in the order they stack: tanks, engine, then the adapters that
        widen it towards the stage below."""
        return [*self.tanks, self.engine, *self.adapters]


@dataclass(slots=True)
class Bench:
    """The LLM's workbench for one mission and crew count.

    ``call`` runs a tool by name with a JSON object of arguments and returns a JSON-serialisable
    result. A wrongly called tool raises :class:`DesignToolError`; a design that does not work out
    comes back as ``{"ok": False, "problems": [...]}``.
    """

    catalogue: Catalogue
    mission: Mission
    crew: int
    out: Path
    name: str = ""
    fixed_name: str = ""  # the name the player gave the craft: it is used whatever the LLM asks for
    seed: int = 0
    built: dict[str, Any] | None = None
    done: bool = False
    summary: str = ""

    def __post_init__(self) -> None:
        if self.fixed_name:
            self.name = self.fixed_name
        elif not self.name:
            self.name = f"{self.mission.id}_crew{self.crew}"

    @property
    def tools(self) -> tuple[dict[str, Any], ...]:
        return TOOLS

    def call(self, name: str, arguments: Mapping[str, Any]) -> Any:
        tool = _BY_NAME.get(name)
        if tool is None:
            raise DesignToolError(f"unknown tool {name!r}; available: {', '.join(_BY_NAME)}")
        problems = validate(dict(arguments), tool["parameters"])
        if problems:
            raise DesignToolError(f"{name}: " + "; ".join(problems))
        return getattr(self, f"_{name}")(dict(arguments))

    # -- tools ----------------------------------------------------------------------------------

    def _list_parts(self, args: dict[str, Any]) -> dict[str, Any]:
        role = args["role"]
        size = _DIAMETER_TO_SIZE.get(args["diameter_m"]) if "diameter_m" in args else None
        matches = []
        for part in self.catalogue.parts.values():
            if not _role_matches(part)[role]:
                continue
            if size is not None:
                sizes = {node_size(part, k) for k in ("top", "bottom") if k in part.nodes}
                if size not in sizes:
                    continue
            matches.append(part)
        matches.sort(key=lambda p: _sort_key(role, p, self.catalogue.density))
        limit = int(args.get("limit", 30))
        return {
            "role": role,
            "count": len(matches),
            "parts": [_record(p, self.catalogue.density) for p in matches[:limit]],
        }

    def _part_info(self, args: dict[str, Any]) -> dict[str, Any]:
        part = self.catalogue.get(args["part"])
        if part is None:
            raise DesignToolError(f"no part named {args['part']!r}; use list_parts to find the config names")
        rec = _record(part, self.catalogue.density)
        rec["nodes"] = {
            k: {"diameter_m": DIAMETER.get(node_size(part, k) or -1) if k != "attach" else None,
                "y_m": round(part.node(k).pos[1], 4), "direction": [round(c, 3) for c in part.node(k).dir]}  # type: ignore[union-attr]
            for k in sorted(part.nodes)
        }
        rec["attach_rules"] = {
            "can_stack_onto_another": part.allow_stack, "can_attach_to_a_surface": part.allow_surface,
            "accepts_a_part_stacked_on_it": part.accepts_stack, "accepts_a_part_on_its_surface": part.accepts_surface,
        }
        rec["resources"] = {k: {"amount": a, "max": m} for k, (a, m) in part.resources.items()}
        rec["modules"] = list(part.modules)
        if part.engines:
            rec["engine_modes"] = [e.to_dict() for e in part.engines]
        return rec

    def _mission_phases(self, args: dict[str, Any]) -> dict[str, Any]:
        m = self.mission
        return {
            "mission": m.title, "summary": m.summary, "crew": self.crew,
            "home": m.home, "target": m.target, "total_delta_v": round(m.total_delta_v),
            "needs": sorted(m.needs), "landing": m.landing,
            "launch_pad_height_limit_m": PAD_HEIGHT_LIMIT,
            "launch_pad_mass_limit_t": PAD_MASS_LIMIT,
            "phases": [
                {"name": p.name, "kind": p.kind, "body": p.body, "delta_v": round(p.delta_v),
                 "isp": p.isp, "min_twr": p.min_twr, "twr_body": p.twr_body, "what_happens": p.note}
                for p in m.phases
            ],
        }

    def _analyse(self, args: dict[str, Any]) -> dict[str, Any]:
        report = self._report(args["design"])
        if not report["ok"]:
            return report
        try:
            placed = craftmod.place("", self._placements(args["design"]), self.catalogue, seed=self.seed)
        except craftmod.CraftError as exc:  # the whole stack must place, not only add up
            return {**report, "ok": False, "problems": [str(exc)]}
        height = round(height_estimate(placed, self.catalogue), 2)
        problem = _height_problem(height)
        return {**report, "height_m": height, "ok": problem is None,
                "problems": [*report["problems"], *([problem] if problem else [])]}

    def _build(self, args: dict[str, Any]) -> dict[str, Any]:
        design = args["design"]
        report = self._report(design)
        if not report["ok"]:
            return report
        name = self.fixed_name or str(args.get("name") or self.name).strip()
        problem = name_problem(name)
        if problem:
            return {"ok": False, "problems": [problem]}
        self.name = name
        placements = self._placements(design)
        try:
            c = craftmod.place(name, placements, self.catalogue, seed=self.seed)
            craftmod.finalize_staging(c, self.catalogue)
            craftmod.assign_ignitions(c, self._events(c, placements))
            problems = craftmod.check(c, self.catalogue)
        except craftmod.CraftError as exc:
            return {"ok": False, "problems": [str(exc)]}
        height = round(height_estimate(c, self.catalogue), 2)
        too_tall = _height_problem(height)
        if too_tall:
            problems.append(too_tall)
        if problems:
            return {"ok": False, "problems": problems}
        self.out.mkdir(parents=True, exist_ok=True)
        path = self.out / f"{name}.craft"
        try:
            craftmod.write(c, path, self.catalogue)
        except OSError as exc:
            return {"ok": False, "problems": [f"the craft file could not be written: {exc}"]}
        info = [self.catalogue[p.name] for p in c.parts]
        report.update(
            craft_path=str(path), craft_name=name, part_count=len(c.parts), height_m=height,
            wet_mass_t=round(sum(wet_mass(p, self.catalogue.density) for p in info), 2),
            cost=round(sum(p.cost for p in info)),
            staging=self._staging_table(c),
            parts=[p.name for p in c.parts],
        )
        self.built = report
        return report

    def _finish(self, args: dict[str, Any]) -> dict[str, Any]:
        if self.built is None:
            return {"ok": False, "problems": ["before finishing, build the craft"]}
        self.done = True
        self.summary = str(args["summary"])
        return {"ok": True, "finished": True, "summary": self.summary}

    # -- assembly -------------------------------------------------------------------------------

    def _stages(self, design: Mapping[str, Any]) -> tuple[list[_StageParts], list[str]]:
        """The design's stages as parts, top first, with every problem found on the way."""
        cat = self.catalogue
        problems: list[str] = []

        def part(name: str, what: str) -> Part | None:
            p = resolve_part(cat, name)
            if p is None:
                problems.append(f"{what}: no part named {name!r}")
            return p

        raw = design.get("stages") or []
        if not raw:
            return [], ["the design has no stages"]
        stages: list[_StageParts] = []
        for i, spec in enumerate(raw, start=1):
            what = f"stage{i}"
            engine = part(str(spec.get("engine", "")), f"{what} engine")
            tanks = [p for p in (part(str(n), f"{what} tank") for n in spec.get("tanks") or []) if p]
            phases = []
            for n in spec.get("phases") or []:
                try:
                    phases.append(self.mission.phase(str(n)))
                except KeyError:
                    known = ", ".join(p.name for p in self.mission.phases)
                    problems.append(f"{what}: the mission has no phase named {n!r}; its phases are {known}")
            if engine is None or not tanks or not phases:
                continue
            if not engine.is_engine or not any(e.engine_type == "LiquidFuel" for e in engine.engines):
                problems.append(f"{what}: {engine.name} is not a liquid engine")
            if engine.top is None:
                problems.append(f"{what}: {engine.name} has no top node, so nothing can sit on it")
            for t in tanks:
                if t.top is None or t.bottom is None:
                    problems.append(f"{what}: {t.name} has no stack nodes")
                elif not t.allow_stack or not t.accepts_stack:
                    problems.append(f"{what}: {t.name} cannot be stacked")
                elif not is_tank(t):
                    problems.append(f"{what}: {t.name} is not a fuel tank; a tank holds liquid fuel and "
                                    "oxidiser, other parts go in 'inline' or 'surface'")
            stages.append(_StageParts(i, tanks, [], engine, phases))

        # Every phase exactly once, and in flight order from the bottom stage up.
        flight = [p.name for s in reversed(stages) for p in s.phases]
        expected = [p.name for p in self.mission.phases]
        if sorted(flight) != sorted(expected):
            missing = [n for n in expected if n not in flight]
            repeated = [n for n in dict.fromkeys(flight) if flight.count(n) > 1]
            if missing:
                problems.append(f"no stage flies {', '.join(missing)}")
            if repeated:
                problems.append(f"{', '.join(repeated)} is flown more than once; every phase belongs to exactly one stage")
        elif flight != expected:
            problems.append(f"the phases must run in mission order from the bottom stage up; they run {flight}")

        for a, b in zip(stages, stages[1:]):
            if a.engine.bottom is None:
                problems.append(f"stage{a.index}: {a.engine.name} has no bottom node, so stage{b.index} cannot hang under it")
                continue
            low = node_size(a.engine, "bottom")
            high = node_size(b.tanks[0], "top")
            if low is None or high is None:
                problems.append(f"stage{a.index} or stage{b.index} has nodes of unknown diameter")
                continue
            if low > high:
                problems.append(f"stage{a.index} is {DIAMETER[low]} m at its engine but stage{b.index} below it is "
                                f"{DIAMETER[high]} m; a stage cannot get narrower going down, put the wider one lower")
                continue
            for s in range(low, high):
                ad = adapter(cat, s)
                if ad is None:
                    problems.append(f"no adapter joins {DIAMETER[s]} m to {DIAMETER[s + 1]} m")
                    break
                a.adapters.append(ad)
            d = decoupler(cat, high)
            if d is None:
                problems.append(f"no stack decoupler of {DIAMETER[high]} m")
                continue
            a.decoupler_below = d
            b.decoupler_above = d
        return stages, problems

    def _report(self, design: Mapping[str, Any]) -> dict[str, Any]:
        cat = self.catalogue
        problems: list[str] = []
        cmd = resolve_part(cat, str(design.get("command", "")))
        if cmd is None:
            return {"ok": False, "problems": [f"no command part named {design.get('command')!r}"]}
        if cmd.top is None or cmd.bottom is None or node_size(cmd, "top") is None or node_size(cmd, "bottom") is None:
            return {"ok": False, "problems": [f"{cmd.name} has no sized stack nodes, so it cannot carry a stack"]}
        if cmd.crew < self.crew:
            problems.append(f"{cmd.name} carries {cmd.crew} kerbals, the mission needs {self.crew}")
        if not cmd.is_command:
            problems.append(f"{cmd.name} is not a command part")

        # Where each part sits. "stage1" is the top stage: nothing decouples it, so what sits
        # there stays with the craft to the end.
        located: list[tuple[Part, str]] = [(cmd, "the command part")]
        payload_parts: list[Part] = [cmd]
        for key in ("top", "inline"):
            for n in design.get(key) or []:
                p = resolve_part(cat, str(n))
                if p is None:
                    problems.append(f"{key}: no part named {n!r}")
                else:
                    payload_parts.append(p)
                    located.append((p, f"the '{key}' list"))
        surface_parts: list[Part] = []
        surface_on: dict[str, list[Part]] = {}  # where a surface part rides: "command" or "stageN"
        for item in design.get("surface") or []:
            p = resolve_part(cat, str(item.get("part", "")))
            if p is None:
                problems.append(f"surface: no part named {item.get('part')!r}")
                continue
            on = str(item.get("on", "command"))
            for _ in range(int(item.get("count", 1))):
                surface_parts.append(p)
                surface_on.setdefault(on, []).append(p)
                located.append((p, f"the surface of {on}"))

        stages, stage_problems = self._stages(design)
        problems.extend(stage_problems)
        if stage_problems and not stages:
            return {"ok": False, "problems": problems}
        for on, parts in surface_on.items():
            if on != "command" and not (on.startswith("stage") and on[5:].isdigit() and 1 <= int(on[5:]) <= len(stages)):
                problems.append(f"surface part {parts[0].name}: 'on' must be 'command' or 'stageN' (N = 1..{len(stages)})")
        for s in stages:
            located.extend((q, f"stage{s.index}") for q in s.parts())

        # What the mission needs is the LLM's call, so a missing item is a note, not a problem.
        notes = [f"the mission needs {need.replace('_', ' ')} and no part that stays with the craft provides it"
                 for need, has in _NEEDS.items()
                 if need in self.mission.needs and not any(has(p) for p, where in located if where in _STAYS)]

        # Sizes along the stack under the command part (the parts on top of it are checked by
        # the placement itself: a parachute's node may carry no size, and the game accepts it).
        chain: list[Part] = [cmd]
        chain.extend(p for n in design.get("inline") or [] if (p := resolve_part(cat, str(n))) is not None)
        for s in stages:
            chain.extend(s.parts())
            if s.decoupler_below is not None:
                chain.append(s.decoupler_below)
        for upper, lower in zip(chain, chain[1:]):
            if upper.bottom is None or lower.top is None:
                problems.append(f"{lower.name} cannot sit under {upper.name}: one of them has no node on that side")
                continue
            a, b = node_size(upper, "bottom"), node_size(lower, "top")
            if a is not None and b is not None and a != b:
                problems.append(f"{lower.name} is {DIAMETER[b]} m at its top but {upper.name} above it is "
                                f"{DIAMETER[a]} m at its bottom; stack parts must have the same diameter: use a "
                                "part of the other size, or put an adapter between them")
        for n in design.get("top") or []:
            p = cat.get(str(n))
            if p is None:
                continue
            if p.bottom is None:
                problems.append(f"top: {p.name} has no bottom node, so it cannot sit on top of the command part")

        # Masses: each stage's payload is everything above it. A stack decoupler separates at its
        # top node, so it stays with the stage below and is part of that stage's dry mass. A part
        # on a stage's side rides on that stage, so it weighs on that stage, not on the one above.
        above = sum(wet_mass(p, cat.density) for p in payload_parts + surface_on.get("command", []))
        for s in stages:
            s.payload = above
            s.dry = (sum(p.mass for p in s.parts()) + (s.decoupler_above.mass if s.decoupler_above else 0.0)
                     + sum(wet_mass(p, cat.density) for p in surface_on.get(f"stage{s.index}", [])))
            s.prop = sum(propellant(p, cat.density) for p in s.parts())
            above += s.dry + s.prop

        reports = []
        for s in stages:
            mode = next((e for e in s.engine.engines if e.engine_type == "LiquidFuel"), None)
            if mode is None:
                continue  # _stages has already said what is wrong with this engine
            m_end = s.payload + s.dry
            m = s.payload + s.dry + s.prop
            delivered, isp = 0.0, mode.isp_vac
            s.ratios = []
            for phase in s.phases:
                body = BODIES[phase.twr_body]
                thrust = mode.thrust_sl if at_surface_in_air(phase) else mode.thrust_vac
                s.ratios.append((phase, thrust / (m * body.surface_gravity)))
                isp = isp_for(phase, mode.isp_sl, mode.isp_vac)
                if isp <= 0 or m <= m_end:
                    continue
                m_next = m * math.exp(-phase.delta_v / (isp * G0))
                if m_next < m_end:
                    delivered += isp * G0 * math.log(m / m_end)
                    m = m_end
                else:
                    delivered += phase.delta_v
                    m = m_next
            if m > m_end:
                delivered += isp * G0 * math.log(m / m_end)
            s.delta_v = delivered
            required = sum(p.delta_v for p in s.phases)
            if delivered < required:
                problems.append(f"stage{s.index} delivers {delivered:.0f} m/s but its phases need {required:.0f} m/s")
            for phase, ratio in s.ratios:
                if ratio < phase.min_twr:
                    problems.append(f"stage{s.index}: {phase.name} starts with thrust-to-weight {ratio:.2f} on "
                                    f"{phase.twr_body}, it needs at least {phase.min_twr:g}")
                if phase.kind == "landing" and phase.min_twr > 0 and (not mode.throttleable or mode.gimbal <= 0):
                    problems.append(f"stage{s.index}: {phase.name} needs an engine that throttles and gimbals")
            reports.append({
                "stage": s.index,
                "engine": s.engine.name,
                "tanks": [t.name for t in s.tanks],
                "adapters": [a.name for a in s.adapters],
                "decoupler_below": s.decoupler_below.name if s.decoupler_below else None,
                "phases": [{"name": p.name, "delta_v": round(p.delta_v), "twr": round(r, 2), "min_twr": p.min_twr,
                            "twr_body": p.twr_body} for p, r in s.ratios],
                "delta_v": round(delivered), "required": round(required),
                "dry_mass_t": round(s.dry, 2), "propellant_t": round(s.prop, 2), "payload_t": round(s.payload, 2),
                "wet_mass_t": round(s.payload + s.dry + s.prop, 2),
            })

        total_wet = sum(wet_mass(p, cat.density) for p in payload_parts + surface_on.get("command", [])) + sum(
            s.dry + s.prop for s in stages)
        too_heavy = _mass_problem(total_wet)
        if too_heavy:
            problems.append(too_heavy)
        return {
            "ok": not problems,
            "problems": problems,
            "notes": notes,
            "stages": reports,
            "total_delta_v": round(sum(s.delta_v for s in stages)),
            "mission_delta_v": round(self.mission.total_delta_v),
            "wet_mass_t": round(total_wet, 2),
            "pad_mass_limit_t": PAD_MASS_LIMIT,
            "part_count": len(payload_parts) + len(surface_parts) + sum(len(s.parts()) + (1 if s.decoupler_below else 0) for s in stages),
            "cost": round(sum(p.cost for p in payload_parts + surface_parts) + sum(p.cost for s in stages for p in s.parts())),
        }

    def _placements(self, design: Mapping[str, Any]) -> list[craftmod.Placement]:
        """The design as placements: the command part is the root and everything hangs off it."""
        cat = self.catalogue
        cmd = resolve_part(cat, str(design["command"]))
        out: list[craftmod.Placement] = [craftmod.Placement(cmd.name, parent=None)]

        # The command part is the root. What goes on top of it is listed bottom-most first, so it
        # is built outward from the command part; what goes under it is listed top first.
        parent = cmd.name
        for i, n in enumerate(design.get("top") or []):
            part = resolve_part(cat, str(n))
            out.append(craftmod.Placement(part.name, id=f"top{i}", parent=parent, parent_node="top", child_node="bottom"))
            parent = f"top{i}"
        parent = cmd.name
        for i, n in enumerate(design.get("inline") or []):
            part = resolve_part(cat, str(n))
            out.append(craftmod.Placement(part.name, id=f"inline{i}", parent=parent, parent_node="bottom", child_node="top"))
            parent = f"inline{i}"

        stages, problems = self._stages(design)
        if problems:
            raise craftmod.CraftError("; ".join(problems))
        lowest_tank: dict[int, str] = {}
        for s in stages:
            group = f"stage{s.index}"
            for j, tank in enumerate(s.tanks):
                out.append(craftmod.Placement(tank.name, id=f"{group}_tank{j}", parent=parent, group=group))
                parent = f"{group}_tank{j}"
            lowest_tank[s.index] = parent
            out.append(craftmod.Placement(s.engine.name, id=f"{group}_engine", parent=parent, group=group))
            parent = f"{group}_engine"
            for j, ad in enumerate(s.adapters):
                out.append(craftmod.Placement(ad.name, id=f"{group}_adapter{j}", parent=parent, group=group))
                parent = f"{group}_adapter{j}"
            if s.decoupler_below is not None:
                out.append(craftmod.Placement(s.decoupler_below.name, id=f"{group}_decoupler", parent=parent, group=group))
                parent = f"{group}_decoupler"

        n = 0
        for item in design.get("surface") or []:
            part = resolve_part(cat, str(item["part"]))
            on = str(item.get("on", "command"))
            count = int(item.get("count", 1))
            if on == "command":
                host, height = cmd, float(item.get("height_m", 0.0))
            else:
                if not on.startswith("stage") or not on[5:].isdigit() or int(on[5:]) not in lowest_tank:
                    raise craftmod.CraftError(f"surface part {part.name}: 'on' must be 'command' or 'stageN' (N = 1..{len(stages)})")
                host = resolve_part(cat, str(design["stages"][int(on[5:]) - 1]["tanks"][-1]))
                bottom, top = host.node("bottom"), host.node("top")
                default = (bottom.pos[1] + 0.2 * (top.pos[1] - bottom.pos[1])) if bottom and top else 0.0  # type: ignore[union-attr]
                height = float(item.get("height_m", default))
            start = float(item.get("azimuth_deg", 45.0 if count == 4 else 0.0))
            for k in range(count):
                n += 1
                out.append(craftmod.Placement(
                    part.name, id=f"surface{n}", attach="surface", parent=cmd.name if on == "command" else lowest_tank[int(on[5:])],
                    azimuth_deg=(start + 360.0 * k / count) % 360.0, height=height))
        return out

    def _events(self, c: craftmod.Craft, placements: list[craftmod.Placement]) -> list[list[int]]:
        """The staging presses in flight order: what each one activates."""
        order = craftmod.placement_order(placements)
        index = {p.id: i for i, p in enumerate(order) if p.id is not None}
        groups: dict[str, list[int]] = {}
        for p in order:
            if p.group and p.id in index:
                groups.setdefault(p.group, []).append(index[p.id])
        names = sorted(groups, key=lambda g: int(g[5:]))  # stage1 is the top stage
        events: list[list[int]] = []
        for group in reversed(names):  # bottom stage first
            members = groups[group]
            engines = [i for i in members if self.catalogue[c.parts[i].name].is_engine]
            decouplers = [i for i in members if self.catalogue[c.parts[i].name].is_decoupler]
            events.append(engines + decouplers)
        chutes = [i for i, p in enumerate(c.parts) if self.catalogue[p.name].is_parachute]
        if chutes:
            events.append(chutes)
        return events

    def _staging_table(self, c: craftmod.Craft) -> list[dict[str, Any]]:
        """What each press of the staging key does, in flight order."""
        return staging_table(c, self.catalogue)
