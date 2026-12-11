"""Part catalogue built from a KSP install's ``.cfg`` files.

The game is the only source of truth for which parts exist, what they are called and where
their attachment nodes are. A craft that names an unknown part loads with a hole in it, and a
part placed a centimetre off its node is a collision or a gap. So nothing here is typed in by
hand: :func:`load` reads the install's ``GameData`` tree.

Which parts are loadable comes from ``KSP.log`` (``PartLoader: Compiling Part '<dir>/<stem>/<name>'``
lines, one per loaded part, resolved to ``<dir>/<stem>.cfg``). Configs that ship in the install
but are never compiled (``Squad/zDeprecated`` holds 64 of them) are excluded, because the game
would not load a craft that referenced them. Without a log, every ``PART`` outside
``zDeprecated`` is taken and the catalogue is marked ``verified = False``.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .confignode import Node, parse

__all__ = [
    "AttachNode",
    "Decoupler",
    "EngineMode",
    "Parachute",
    "Part",
    "Catalogue",
    "load",
]

Vec3 = tuple[float, float, float]

# Part modules this catalogue reads details from. Compared case-insensitively.
_ENGINE_MODULES = frozenset({"moduleengines", "moduleenginesfx"})
_DECOUPLER_MODULES = frozenset({"moduledecouple", "moduleanchoreddecoupler"})
_COMMAND_MODULES = frozenset({"modulecommand"})
_PARACHUTE_MODULES = frozenset({"moduleparachute"})
_REACTION_WHEEL_MODULES = frozenset({"modulereactionwheel"})
_SOLAR_MODULES = frozenset({"moduledeployablesolarpanel"})
_ANTENNA_MODULES = frozenset({"moduledatatransmitter"})
_RCS_MODULES = frozenset({"modulercs", "modulercsfx"})
_GIMBAL_MODULES = frozenset({"modulegimbal"})
_FAIRING_MODULES = frozenset({"moduleproceduralfairing"})
_LIFTING_MODULES = frozenset({"moduleliftingsurface"})
_DOCKING_MODULES = frozenset({"moduledockingnode"})
_KOS_MODULES = frozenset({"kosprocessor"})
_LAUNCH_CLAMP_MODULES = frozenset({"launchclamp"})
_LEG_MODULES = frozenset({
    "modulelandingleg", "modulelandinggear", "modulewheelbase", "modulewheelfriction",
})

_COMPILED = re.compile(r"PartLoader: Compiling Part '([^']+)'")
_VERSION = re.compile(r"Kerbal Space Program - ([\d.]+)")
_AUTOLOC = re.compile(r"\s*(#autoLOC_\d+)")


def _floats(value: str | None) -> list[float]:
    if not value:
        return []
    out = []
    for chunk in value.split(","):
        chunk = chunk.strip()
        if chunk:
            try:
                out.append(float(chunk))
            except ValueError:
                return []
    return out


def _float(value: str | None, default: float = 0.0) -> float:
    nums = _floats(value)
    return nums[0] if nums else default


def _int(value: str | None, default: int = 0) -> int:
    try:
        return int(float(value)) if value is not None else default  # type: ignore[arg-type]
    except ValueError:
        return default


def _bool(value: str | None, default: bool = False) -> bool:
    if value is None:
        return default
    return value.strip().lower() in ("true", "1", "yes")


def _node_id(key: str) -> str:
    """``node_stack_bottom01`` -> ``bottom01``, ``node_attach`` -> ``attach``.

    A craft file names a stack node by the part after ``stack_`` (an ``attN`` line reads
    ``bottom,otherPart_...``), which is how the game resolves it back to the config node.
    """
    name = key[5:]
    return name[6:] if name.startswith("stack_") else name


def _scale(value: str | None) -> Vec3:
    """A config ``scale`` (one number or three) as a per-axis factor; absent means 1."""
    nums = _floats(value)
    if len(nums) == 1:
        return (nums[0], nums[0], nums[0])
    if len(nums) == 3:
        return (nums[0], nums[1], nums[2])
    return (1.0, 1.0, 1.0)


@dataclass(frozen=True, slots=True)
class AttachNode:
    """One attachment node: position and outward direction in part-local space, metres.

    ``pos``/``dir`` are as written in the config. The values a craft file carries are the
    position times the part's :attr:`Part.scale` (the config's ``scale``) and its
    :attr:`Part.rescale` (``rescaleFactor``); see :meth:`Part.node`.
    """

    id: str
    pos: Vec3
    dir: Vec3
    size: int | None = None

    def scaled(self, factor: Vec3) -> AttachNode:
        if factor == (1.0, 1.0, 1.0):
            return self
        return AttachNode(
            self.id,
            (self.pos[0] * factor[0], self.pos[1] * factor[1], self.pos[2] * factor[2]),
            self.dir,
            self.size,
        )

    def to_dict(self) -> dict[str, Any]:
        return {"id": self.id, "pos": list(self.pos), "dir": list(self.dir), "size": self.size}

    @staticmethod
    def from_dict(d: dict[str, Any]) -> AttachNode:
        return AttachNode(d["id"], tuple(d["pos"]), tuple(d["dir"]), d.get("size"))  # type: ignore[arg-type]


@dataclass(frozen=True, slots=True)
class EngineMode:
    """One throttle-able engine configuration (``engineID``) of a part."""

    id: str
    engine_type: str  # LiquidFuel, SolidBooster, Nuclear, Electric, Turbine
    thrust_vac: float  # kN
    thrust_sl: float  # kN at 1 atm
    isp_vac: float  # s
    isp_sl: float  # s at 1 atm
    propellants: tuple[tuple[str, float], ...]  # (resource, ratio), air excluded
    gimbal: float  # degrees
    throttleable: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "engine_type": self.engine_type,
            "thrust_vac": self.thrust_vac,
            "thrust_sl": self.thrust_sl,
            "isp_vac": self.isp_vac,
            "isp_sl": self.isp_sl,
            "propellants": [list(p) for p in self.propellants],
            "gimbal": self.gimbal,
            "throttleable": self.throttleable,
        }

    @staticmethod
    def from_dict(d: dict[str, Any]) -> EngineMode:
        return EngineMode(
            d["id"], d["engine_type"], d["thrust_vac"], d["thrust_sl"], d["isp_vac"], d["isp_sl"],
            tuple((p[0], p[1]) for p in d["propellants"]), d["gimbal"], d["throttleable"],
        )


@dataclass(frozen=True, slots=True)
class Decoupler:
    """How a part separates, and how it shifts the staging of what hangs below it."""

    module: str  # ModuleDecouple | ModuleAnchoredDecoupler | LaunchClamp
    explosive_node: str  # "top", "srf" or "" (nothing: an omni separator / a clamp)
    omni: bool  # fires on every node (a separator, or a heat shield)
    ejection_force: float
    stage_offset: int  # Part.stageOffset
    child_stage_offset: int  # Part.childStageOffset

    @property
    def radial(self) -> bool:
        return self.explosive_node == "srf"

    def to_dict(self) -> dict[str, Any]:
        return {
            "module": self.module,
            "explosive_node": self.explosive_node,
            "omni": self.omni,
            "ejection_force": self.ejection_force,
            "stage_offset": self.stage_offset,
            "child_stage_offset": self.child_stage_offset,
        }

    @staticmethod
    def from_dict(d: dict[str, Any]) -> Decoupler:
        return Decoupler(
            d["module"], d["explosive_node"], d["omni"], d["ejection_force"],
            d["stage_offset"], d["child_stage_offset"],
        )


@dataclass(frozen=True, slots=True)
class Parachute:
    deploy_altitude: float  # m above ground for full deployment
    semi_deploy_speed: float  # m/s
    min_pressure: float  # atm below which it will not open
    max_temp: float  # K
    drag: float  # fully deployed; a velocity-independent drag coefficient
    semi_drag: float  # semi-deployed

    def to_dict(self) -> dict[str, Any]:
        return {
            "deploy_altitude": self.deploy_altitude,
            "semi_deploy_speed": self.semi_deploy_speed,
            "min_pressure": self.min_pressure,
            "max_temp": self.max_temp,
            "drag": self.drag,
            "semi_drag": self.semi_drag,
        }

    @staticmethod
    def from_dict(d: dict[str, Any]) -> Parachute:
        return Parachute(
            d["deploy_altitude"], d["semi_deploy_speed"], d["min_pressure"], d["max_temp"],
            d.get("drag", 0.0), d.get("semi_drag", 0.0),
        )


@dataclass(frozen=True, slots=True)
class Part:
    name: str  # config name, as a craft file's `part = <name>_<uid>` must spell it
    title: str
    category: str
    tech: str
    cost: float
    mass: float  # tonnes, dry (resources are added on top)
    rescale: float  # the config's rescaleFactor; KSP's default when the config omits it is 1.25
    scale: Vec3  # the config's `scale`, which the model was authored at
    nodes: dict[str, AttachNode]
    stack: bool  # has stack attachment nodes
    surface: bool  # has a surface attachment node
    allow_stack: bool  # may be stacked onto another part's node
    allow_surface: bool  # may be attached to another part's surface
    accepts_stack: bool  # other parts may be stacked onto it
    accepts_surface: bool  # other parts may be attached to its surface
    bulkheads: tuple[str, ...]
    crew: int
    crash_tolerance: float  # m/s; the speed the part survives touching down at
    resources: dict[str, tuple[float, float]]  # name -> (amount, maxAmount)
    modules: tuple[str, ...]
    engines: tuple[EngineMode, ...] = ()
    decoupler: Decoupler | None = None
    parachute: Parachute | None = None
    torque: Vec3 | None = None  # kN*m, reaction wheel
    min_crew: int = 0
    solar_rate: float = 0.0  # EC/s
    antenna_range: float = 0.0  # m, 0 = unknown
    rcs_power: float = 0.0  # kN
    kos_disk: int = 0  # bytes the kOS processor's local disk holds (its config's diskSpace); 0 = no processor

    # ---- roles, derived from the modules above -------------------------------------------------
    @property
    def is_engine(self) -> bool:
        return bool(self.engines)

    @property
    def is_command(self) -> bool:
        return any(m.lower() in _COMMAND_MODULES for m in self.modules)

    @property
    def is_pod(self) -> bool:
        return self.is_command and self.crew > 0

    @property
    def is_probe(self) -> bool:
        return self.is_command and self.crew == 0

    @property
    def is_decoupler(self) -> bool:
        return self.decoupler is not None

    @property
    def is_parachute(self) -> bool:
        return self.parachute is not None

    @property
    def is_heat_shield(self) -> bool:
        return "Ablator" in self.resources

    @property
    def is_separator(self) -> bool:
        """An omni-directional decoupler: fires on every node, so nothing can be stacked through it."""
        return self.decoupler is not None and self.decoupler.omni

    @property
    def is_leg(self) -> bool:
        """A landing leg or gear: a surface part whose module deploys it."""
        return self.surface and not self.stack and any(
            m.lower() in _LEG_MODULES for m in self.modules
        )

    @property
    def is_solar(self) -> bool:
        return self.solar_rate > 0

    @property
    def is_battery(self) -> bool:
        return "ElectricCharge" in self.resources and not self.is_solar and not self.is_engine

    @property
    def is_antenna(self) -> bool:
        return self.antenna_range > 0

    @property
    def is_rcs(self) -> bool:
        return self.rcs_power > 0

    @property
    def is_kos(self) -> bool:
        return any(m.lower() in _KOS_MODULES for m in self.modules)

    @property
    def is_fairing(self) -> bool:
        return any(m.lower() in _FAIRING_MODULES for m in self.modules)

    @property
    def is_lifting_surface(self) -> bool:
        return any(m.lower() in _LIFTING_MODULES for m in self.modules)

    @property
    def is_docking_port(self) -> bool:
        return any(m.lower() in _DOCKING_MODULES for m in self.modules)

    @property
    def is_launch_clamp(self) -> bool:
        return any(m.lower() in _LAUNCH_CLAMP_MODULES for m in self.modules)

    def fuel(self, *names: str) -> float:
        """Total units of the named resources this part holds when full."""
        return sum(self.resources.get(n, (0.0, 0.0))[1] for n in names)

    def node(self, node_id: str) -> AttachNode | None:
        """The node as a craft file carries it: config position times ``scale`` times ``rescale``.

        KSP's ``Part.rescaleFactor`` "rescales the model and any nodes" (its default is 1.25), and
        a config's ``scale`` is the factor the model was authored at; legacy parts set only
        ``scale``. Measured on the install's stock craft: the ``liquidEngine2`` of 1.6 files
        carries its top node at 7.21461 x 0.1 x 1.25 = 0.9018263, and ``sasModule``
        (``rescaleFactor = 0.5``) at half its config value.
        """
        n = self.nodes.get(node_id)
        if n is None:
            return None
        f = self.rescale
        return n.scaled((self.scale[0] * f, self.scale[1] * f, self.scale[2] * f))

    @property
    def top(self) -> AttachNode | None:
        return self.node("top")

    @property
    def bottom(self) -> AttachNode | None:
        return self.node("bottom")

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "title": self.title,
            "category": self.category,
            "tech": self.tech,
            "cost": self.cost,
            "mass": self.mass,
            "rescale": self.rescale,
            "scale": list(self.scale),
            "nodes": {k: v.to_dict() for k, v in self.nodes.items()},
            "stack": self.stack,
            "surface": self.surface,
            "allow_stack": self.allow_stack,
            "allow_surface": self.allow_surface,
            "accepts_stack": self.accepts_stack,
            "accepts_surface": self.accepts_surface,
            "bulkheads": list(self.bulkheads),
            "crew": self.crew,
            "crash_tolerance": self.crash_tolerance,
            "resources": {k: list(v) for k, v in self.resources.items()},
            "modules": list(self.modules),
            "engines": [e.to_dict() for e in self.engines],
            "decoupler": self.decoupler.to_dict() if self.decoupler else None,
            "parachute": self.parachute.to_dict() if self.parachute else None,
            "torque": list(self.torque) if self.torque else None,
            "min_crew": self.min_crew,
            "solar_rate": self.solar_rate,
            "antenna_range": self.antenna_range,
            "rcs_power": self.rcs_power,
            "kos_disk": self.kos_disk,
        }

    @staticmethod
    def from_dict(d: dict[str, Any]) -> Part:
        return Part(
            name=d["name"],
            title=d["title"],
            category=d["category"],
            tech=d["tech"],
            cost=d["cost"],
            mass=d["mass"],
            rescale=d["rescale"],
            scale=tuple(d["scale"]),  # type: ignore[arg-type]
            nodes={k: AttachNode.from_dict(v) for k, v in d["nodes"].items()},
            stack=d["stack"],
            surface=d["surface"],
            allow_stack=d["allow_stack"],
            allow_surface=d["allow_surface"],
            accepts_stack=d["accepts_stack"],
            accepts_surface=d["accepts_surface"],
            bulkheads=tuple(d["bulkheads"]),
            crew=d["crew"],
            crash_tolerance=d.get("crash_tolerance", 0.0),
            resources={k: (v[0], v[1]) for k, v in d["resources"].items()},
            modules=tuple(d["modules"]),
            engines=tuple(EngineMode.from_dict(e) for e in d["engines"]),
            decoupler=Decoupler.from_dict(d["decoupler"]) if d["decoupler"] else None,
            parachute=Parachute.from_dict(d["parachute"]) if d["parachute"] else None,
            torque=tuple(d["torque"]) if d["torque"] else None,  # type: ignore[arg-type]
            min_crew=d["min_crew"],
            solar_rate=d["solar_rate"],
            antenna_range=d["antenna_range"],
            rcs_power=d["rcs_power"],
            kos_disk=int(d.get("kos_disk", 0)),
        )


@dataclass(slots=True)
class Catalogue:
    """Every loadable part of one install, plus the resource densities needed for mass and Δv."""

    parts: dict[str, Part]
    density: dict[str, float]  # resource -> tonnes per unit
    ksp_version: str = ""
    verified: bool = True  # False when built without a KSP.log to say which parts load
    sources: dict[str, str] = field(default_factory=dict)  # part name -> config path
    warnings: list[str] = field(default_factory=list)

    def __contains__(self, name: str) -> bool:
        return name in self.parts

    def __getitem__(self, name: str) -> Part:
        return self.parts[name]

    def get(self, name: str) -> Part | None:
        return self.parts.get(name)

    def select(self, predicate) -> list[Part]:  # type: ignore[no-untyped-def]
        """Parts matching ``predicate(part)``, in catalogue order."""
        return [p for p in self.parts.values() if predicate(p)]

    def to_dict(self) -> dict[str, Any]:
        return {
            "format": 1,
            "ksp_version": self.ksp_version,
            "verified": self.verified,
            "density": self.density,
            "warnings": self.warnings,
            "sources": self.sources,
            "parts": {k: v.to_dict() for k, v in self.parts.items()},
        }

    @staticmethod
    def from_dict(d: dict[str, Any]) -> Catalogue:
        if d.get("format") != 1:
            raise ValueError(f"unsupported catalogue format {d.get('format')!r}")
        return Catalogue(
            parts={k: Part.from_dict(v) for k, v in d["parts"].items()},
            density={k: float(v) for k, v in d["density"].items()},
            ksp_version=d.get("ksp_version", ""),
            verified=bool(d.get("verified", False)),
            sources=dict(d.get("sources", {})),
            warnings=list(d.get("warnings", [])),
        )

    def save(self, path: Path) -> None:
        path.write_text(json.dumps(self.to_dict(), indent=1, sort_keys=True) + "\n", encoding="utf-8")

    @staticmethod
    def load(path: Path) -> Catalogue:
        return Catalogue.from_dict(json.loads(path.read_text(encoding="utf-8")))


def _curve(keys: list[tuple[float, float]], x: float) -> float:
    """Linear interpolation over an ``atmosphereCurve``; clamped outside its range."""
    if not keys:
        return 0.0
    keys = sorted(keys)
    if x <= keys[0][0]:
        return keys[0][1]
    for (x0, y0), (x1, y1) in zip(keys, keys[1:]):
        if x <= x1:
            return y0 if x1 == x0 else y0 + (y1 - y0) * (x - x0) / (x1 - x0)
    return keys[-1][1]


def _engine(module: Node, gimbal: float) -> EngineMode | None:
    keys: list[tuple[float, float]] = []
    curve = module.child("atmosphereCurve")
    if curve is not None:
        for line in curve.get_all("key"):
            nums = line.split()
            if len(nums) >= 2:
                try:
                    keys.append((float(nums[0]), float(nums[1])))
                except ValueError:
                    pass
    isp_vac = _curve(keys, 0.0)
    isp_sl = _curve(keys, 1.0)
    if isp_vac <= 0:
        return None
    thrust_vac = _float(module.get("maxThrust"))
    if thrust_vac <= 0:
        return None
    engine_type = module.get("EngineType", "LiquidFuel")
    propellants = []
    for p in module.children("PROPELLANT"):
        if _bool(p.get("ignoreForIsp")):
            continue  # IntakeAir: not carried, so not part of the Δv budget
        propellants.append((p.get("name", ""), _float(p.get("ratio"), 1.0)))
    if not propellants:
        return None
    return EngineMode(
        id=module.get("engineID", "default"),
        engine_type=engine_type,
        thrust_vac=thrust_vac,
        # KSP scales thrust with the Isp curve: thrust(p) = maxThrust * isp(p) / isp(0).
        thrust_sl=thrust_vac * isp_sl / isp_vac,
        isp_vac=isp_vac,
        isp_sl=isp_sl,
        propellants=tuple(propellants),
        gimbal=gimbal,
        throttleable=engine_type != "SolidBooster",
    )


def _part(node: Node, unloc) -> Part:  # type: ignore[no-untyped-def]
    modules = tuple(m.get("name", "") for m in node.children("MODULE"))
    lowered = {m.get("name", "").lower(): m for m in node.children("MODULE")}

    nodes: dict[str, AttachNode] = {}
    for key, value in node.values:
        if not key.startswith("node_"):
            continue
        nums = _floats(value)
        if len(nums) < 6:
            continue
        nodes[_node_id(key)] = AttachNode(
            id=_node_id(key),
            pos=(nums[0], nums[1], nums[2]),
            dir=(nums[3], nums[4], nums[5]),
            size=int(nums[6]) if len(nums) >= 7 else None,
        )

    # KSP's AttachRules: 0 Stack (may attach to another part's stack node), 1 SrfAttach (may
    # attach to another part's surface), 2 AllowStack (others may stack onto this one),
    # 3 AllowSrfAttach (others may attach to this one's surface), 4 AllowCollision. Checked against
    # 1,941 attachments in files the game wrote: this reading gives no contradiction, the
    # transposed one (0<->2, 1<->3) contradicts 949 of them.
    rules = [int(v) for v in _floats(node.get("attachRules"))]
    if len(rules) not in (5, 8):
        rules = [0, 0, 0, 0, 0]
    rules = [bool(v) for v in rules[:5]]

    resources: dict[str, tuple[float, float]] = {}
    for r in node.children("RESOURCE"):
        name = r.get("name")
        if not name:
            continue
        max_amount = _float(r.get("maxAmount"))
        resources[name] = (_float(r.get("amount"), max_amount), max_amount)

    gimbal = 0.0
    for m in node.children("MODULE"):
        if m.get("name", "").lower() in _GIMBAL_MODULES:
            gimbal = _float(m.get("gimbalRange"))
            break
    engines = tuple(
        e for e in (_engine(m, gimbal) for name, m in lowered.items() if name in _ENGINE_MODULES) if e
    )

    decoupler = None
    for name, m in lowered.items():
        if name in _DECOUPLER_MODULES:
            explosive = m.get("explosiveNodeID")
            decoupler = Decoupler(
                module=m.get("name", ""),
                explosive_node="" if explosive is None or explosive == "-" else explosive,
                omni=_bool(m.get("isOmniDecoupler")),
                ejection_force=_float(m.get("ejectionForce")),
                stage_offset=_int(node.get("stageOffset")),
                child_stage_offset=_int(node.get("childStageOffset")),
            )
            break
    else:
        for name, m in lowered.items():
            if name in _LAUNCH_CLAMP_MODULES:
                decoupler = Decoupler(
                    module=m.get("name", ""), explosive_node="", omni=False, ejection_force=0.0,
                    stage_offset=_int(node.get("stageOffset")),
                    child_stage_offset=_int(node.get("childStageOffset")),
                )
                break

    parachute = None
    for name, m in lowered.items():
        if name in _PARACHUTE_MODULES:
            parachute = Parachute(
                deploy_altitude=_float(m.get("deployAltitude"), 1000.0),
                semi_deploy_speed=_float(m.get("semiDeploymentSpeed"), 6.0),
                min_pressure=_float(m.get("minAirPressureToOpen"), 0.01),
                max_temp=_float(m.get("chuteMaxTemp"), 2500.0),
                drag=_float(m.get("fullyDeployedDrag")),
                semi_drag=_float(m.get("semiDeployedDrag")),
            )
            break

    torque = None
    for name, m in lowered.items():
        if name in _REACTION_WHEEL_MODULES:
            torque = (
                _float(m.get("PitchTorque")),
                _float(m.get("YawTorque")),
                _float(m.get("RollTorque")),
            )
            break

    min_crew = 0
    for name, m in lowered.items():
        if name in _COMMAND_MODULES:
            min_crew = _int(m.get("minimumCrew"))
            break

    solar_rate = 0.0
    for name, m in lowered.items():
        if name in _SOLAR_MODULES:
            solar_rate = _float(m.get("chargeRate"))
            break

    antenna_range = 0.0
    for name, m in lowered.items():
        if name in _ANTENNA_MODULES:
            # ModuleDataTransmitter stores range as the exponent of a multiplier
            # (antennaPower = 1e9 for the long-range dishes); packet size is the fallback.
            antenna_range = _float(m.get("antennaPower")) or _float(m.get("packetSize"))
            break

    rcs_power = 0.0
    for name, m in lowered.items():
        if name in _RCS_MODULES:
            rcs_power = _float(m.get("thrusterPower"))
            break

    # kOS's own default when a processor's config leaves diskSpace out (kOSProcessor.cs).
    kos_disk = 0
    for name, m in lowered.items():
        if name in _KOS_MODULES:
            kos_disk = _int(m.get("diskSpace"), 1024)
            break

    return Part(
        name=node.get("name", ""),
        title=unloc(node.get("title", "")),
        category=node.get("category", ""),
        tech=node.get("TechRequired", ""),
        cost=_float(node.get("cost")),
        mass=_float(node.get("mass")),
        rescale=_float(node.get("rescaleFactor"), 1.25) or 1.25,
        scale=_scale(node.get("scale")),
        nodes=nodes,
        stack=any(k != "attach" for k in nodes),
        surface="attach" in nodes,
        allow_stack=rules[0],
        allow_surface=rules[1],
        accepts_stack=rules[2],
        accepts_surface=rules[3],
        bulkheads=tuple(
            b.strip() for b in node.get("bulkheadProfiles", "").split(",") if b.strip()
        ),
        crew=_int(node.get("CrewCapacity")),
        crash_tolerance=_float(node.get("crashTolerance")),
        resources=resources,
        modules=modules,
        engines=engines,
        decoupler=decoupler,
        parachute=parachute,
        torque=torque,
        min_crew=min_crew,
        solar_rate=solar_rate,
        antenna_range=antenna_range,
        rcs_power=rcs_power,
        kos_disk=kos_disk,
    )


def _unlocaliser(table: dict[str, str]):  # type: ignore[no-untyped-def]
    def unloc(value: str) -> str:
        m = _AUTOLOC.match(value)
        return table.get(m.group(1), value) if m else value

    return unloc


def load(ksp_data: Path) -> Catalogue:
    """Build the catalogue from a copy of an install (see the README for what to copy).

    ``ksp_data`` holds ``GameData/`` and, ideally, ``KSP.log``.
    """
    gamedata = ksp_data / "GameData"
    if not gamedata.is_dir():
        raise FileNotFoundError(f"{gamedata} is not a directory")

    # One pass over the configs: localisation table, resource densities and PART nodes.
    strings: dict[str, str] = {}
    density: dict[str, float] = {}
    part_nodes: dict[tuple[str, str], Node] = {}  # (config path, part name) -> node
    for path in sorted(gamedata.rglob("*.cfg")):
        try:
            doc = parse(path.read_text(encoding="utf-8-sig", errors="replace"))
        except (OSError, ValueError) as exc:
            raise ValueError(f"{path}: {exc}") from exc
        rel = path.relative_to(gamedata).as_posix()
        for loc in doc.children("Localization"):
            for lang in loc.children("en-us"):
                strings.update((k, v) for k, v in lang.values if k.startswith("#autoLOC"))
        for d in doc.children("RESOURCE_DEFINITION"):
            name = d.get("name")
            if name:
                density[name] = _float(d.get("density"))
        for node in doc.children("PART"):
            name = node.get("name")
            if name:
                part_nodes.setdefault((rel, name), node)
    unloc = _unlocaliser(strings)

    log = ksp_data / "KSP.log"
    compiled: list[str] = []
    ksp_version = ""
    if log.is_file():
        text = log.read_text(encoding="utf-8-sig", errors="replace")
        compiled = _COMPILED.findall(text)
        m = _VERSION.search(text)
        ksp_version = m.group(1) if m else ""

    parts: dict[str, Part] = {}
    sources: dict[str, str] = {}
    warnings: list[str] = []
    if compiled:
        for entry in compiled:
            segments = entry.split("/")
            if len(segments) < 3:
                warnings.append(f"unrecognised compiled part path {entry!r}")
                continue
            rel = "/".join(segments[:-2] + [segments[-2] + ".cfg"])
            wanted = segments[-1]
            node = part_nodes.get((rel, wanted))
            if node is None:
                warnings.append(f"compiled part {entry!r} has no PART in {rel}")
                continue
            parts[wanted] = _part(node, unloc)
            sources[wanted] = rel
    else:
        for (rel, name), node in part_nodes.items():
            if "/zDeprecated/" in f"/{rel}" or name in parts:
                continue
            parts[name] = _part(node, unloc)
            sources[name] = rel
        warnings.append(
            "no KSP.log: every PART outside zDeprecated was taken; "
            "the list is not checked against what the game loads"
        )

    missing = sorted(n for p in parts.values() for n in p.resources if n not in density)
    if missing:
        warnings.append(f"no density for resources {missing}; their mass is counted as zero")

    return Catalogue(
        parts=parts,
        density=density,
        ksp_version=ksp_version,
        verified=bool(compiled),
        sources=sources,
        warnings=warnings,
    )
