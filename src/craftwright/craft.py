"""The craft model, its geometry, and the ``.craft`` reader, writer and checker.

A :class:`Craft` is the semantic view of a vessel: parts, how they are attached, where they sit,
when they fire. It is the only vocabulary the rest of the project uses; nothing above this module
sees a ConfigNode field. :func:`read` accepts any file the game has written and :func:`write`
produces a file in the 1.12.5 format.

Everything here about the format was measured against files written by KSP 1.12.x: the 1.12.5
``rocketDrone.craft`` and the 1.12.0 ``B1040.7.craft`` from MrGEFORCE/RocketRecoveryTutorial, and
the stock ``Ships`` tree of a 1.12.5 install. Where the older 1.2/1.6 stock files disagree, the
1.12 behaviour wins.

Attachment is written three times and all three must agree, or the game repairs the craft its own
way when it loads it:

* the parent's ``link`` to the child,
* the child's ``attN`` (stack) or ``srfN`` (surface) back to the parent,
* the parent's ``attN`` naming the child on the node it occupies.
"""

from __future__ import annotations

import math
import random
import re
from dataclasses import dataclass, field
from pathlib import Path

from .confignode import Node, dumps, parse
from .parts import AttachNode, Catalogue, Part

__all__ = [
    "CraftError",
    "CraftPart",
    "Craft",
    "Placement",
    "q_mul",
    "q_rot",
    "q_inv",
    "q_from_to",
    "craft_id",
    "split_id",
    "stack_child",
    "surface_child",
    "place",
    "placement_order",
    "finalize_staging",
    "assign_ignitions",
    "to_node",
    "write",
    "read",
    "check",
]

Vec3 = tuple[float, float, float]
Quat = tuple[float, float, float, float]

IDENTITY: Quat = (0.0, 0.0, 0.0, 1.0)
KSP_VERSION = "1.12.5"
_UID_MAX = 4_294_967_295

# KSP writes part names with their underscores turned into dots (`mk1pod_v2` -> `mk1pod.v2`),
# then appends `_<uid>`; the game resolves an id by splitting on the last underscore. So an id
# never contains an underscore before its uid, which is what lets the reader find the uid and the
# trailing node data of an `attN` line without knowing the part.
_ID = re.compile(r"^(?P<name>.+)_(?P<uid>\d+)$")

# Stock bulkhead diameters in metres; used to estimate where a part's skin is.
_BULKHEAD = {"size0": 0.625, "size1": 1.25, "size2": 2.5, "size3": 3.75}


class CraftError(ValueError):
    """The craft file is malformed, or a placement does not fit the catalogue."""


# ---------------------------------------------------------------------------------------------
# Vectors and quaternions (x, y, z, w as KSP writes them)


def q_mul(a: Quat, b: Quat) -> Quat:
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return (
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
        aw * bw - ax * bx - ay * by - az * bz,
    )


def q_inv(q: Quat) -> Quat:
    n = sum(c * c for c in q) or 1.0
    return (-q[0] / n, -q[1] / n, -q[2] / n, q[3] / n)


def q_rot(q: Quat, v: Vec3) -> Vec3:
    x, y, z, w = q
    vx, vy, vz = v
    tx, ty, tz = 2 * (y * vz - z * vy), 2 * (z * vx - x * vz), 2 * (x * vy - y * vx)
    return (
        vx + w * tx + (y * tz - z * ty),
        vy + w * ty + (z * tx - x * tz),
        vz + w * tz + (x * ty - y * tx),
    )


def q_norm(q: Quat) -> Quat:
    n = math.sqrt(sum(c * c for c in q)) or 1.0
    return (q[0] / n, q[1] / n, q[2] / n, q[3] / n)


def q_from_to(a: Vec3, b: Vec3, fallback_axis: Vec3 = (0.0, 0.0, 1.0)) -> Quat:
    """Shortest rotation taking direction ``a`` onto direction ``b``.

    For opposite directions the rotation is a half turn about ``fallback_axis`` (or about X when
    that axis is parallel to ``a``), so the result is deterministic.
    """
    la, lb = math.sqrt(sum(c * c for c in a)), math.sqrt(sum(c * c for c in b))
    if la < 1e-12 or lb < 1e-12:
        return IDENTITY
    ax, ay, az = a[0] / la, a[1] / la, a[2] / la
    bx, by, bz = b[0] / lb, b[1] / lb, b[2] / lb
    dot = ax * bx + ay * by + az * bz
    if dot < -0.999999:
        fx, fy, fz = fallback_axis
        cx, cy, cz = ay * fz - az * fy, az * fx - ax * fz, ax * fy - ay * fx
        n = math.sqrt(cx * cx + cy * cy + cz * cz)
        if n < 1e-9:
            cx, cy, cz = 1.0, 0.0, 0.0
        else:
            cx, cy, cz = cx / n, cy / n, cz / n
        return (cx, cy, cz, 0.0)
    cx, cy, cz = ay * bz - az * by, az * bx - ax * bz, ax * by - ay * bx
    return q_norm((cx, cy, cz, 1.0 + dot))


def _add(a: Vec3, b: Vec3) -> Vec3:
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


def _sub(a: Vec3, b: Vec3) -> Vec3:
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def _dot(a: Vec3, b: Vec3) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _cross(a: Vec3, b: Vec3) -> Vec3:
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])


def _unit(a: Vec3) -> Vec3 | None:
    n = math.sqrt(_dot(a, a))
    return (a[0] / n, a[1] / n, a[2] / n) if n > 1e-9 else None


def _perp(v: Vec3, axis: Vec3) -> Vec3 | None:
    """``v`` with its component along the unit vector ``axis`` removed, normalised."""
    k = _dot(v, axis)
    return _unit((v[0] - k * axis[0], v[1] - k * axis[1], v[2] - k * axis[2]))


def _q_basis(a: Vec3, b: Vec3) -> Quat:
    """The rotation that maps the axes onto the orthonormal vectors ``a``, ``b`` and ``a × b``."""
    c = _cross(a, b)
    m00, m01, m02 = a[0], b[0], c[0]
    m10, m11, m12 = a[1], b[1], c[1]
    m20, m21, m22 = a[2], b[2], c[2]
    trace = m00 + m11 + m22
    if trace > 0:
        s = math.sqrt(trace + 1.0) * 2
        return ((m21 - m12) / s, (m02 - m20) / s, (m10 - m01) / s, s / 4)
    if m00 > m11 and m00 > m22:
        s = math.sqrt(1.0 + m00 - m11 - m22) * 2
        return (s / 4, (m01 + m10) / s, (m02 + m20) / s, (m21 - m12) / s)
    if m11 > m22:
        s = math.sqrt(1.0 + m11 - m00 - m22) * 2
        return ((m01 + m10) / s, s / 4, (m12 + m21) / s, (m02 - m20) / s)
    s = math.sqrt(1.0 + m22 - m00 - m11) * 2
    return ((m02 + m20) / s, (m12 + m21) / s, s / 4, (m10 - m01) / s)


# ---------------------------------------------------------------------------------------------
# Model


@dataclass(slots=True)
class CraftPart:
    """One placed part.

    ``parent_node``/``child_node`` name the stack nodes that meet (``parent_node`` on the parent,
    ``child_node`` on this part). For a surface attachment both are ``None`` and ``collider`` names
    the parent's mesh collider when it is known. ``ignite`` is the stage that activates the part
    (``istg``) and ``drop`` the stage in which it leaves the root's vessel (``dstg``); ``-1`` means
    never. ``sep_index`` (``sepI``) is which separation the part belongs to.
    """

    name: str  # config name, e.g. "fuelTank"
    pos: Vec3 = (0.0, 0.0, 0.0)
    rot: Quat = IDENTITY
    parent: int | None = None  # index into Craft.parts
    attach: str = "root"  # root | stack | surface
    parent_node: str | None = None
    child_node: str | None = None
    collider: str | None = None
    ignite: int = -1
    drop: int = -1
    order: int = -1  # sidx: position within the stage, -1 = not staged
    sep_index: int = -1  # sepI
    symmetry: list[int] = field(default_factory=list)  # indices of the other copies
    uid: int = 0
    resources: dict[str, tuple[float, float]] | None = None  # None = prefab amounts
    boot_file: str | None = None  # kOS processor boot script

    def __post_init__(self) -> None:
        if self.attach not in ("root", "stack", "surface"):
            raise CraftError(f"{self.name}: attach must be root, stack or surface, not {self.attach!r}")

    @property
    def id(self) -> str:
        return craft_id(self.name, self.uid)

    def rel_rot(self, parent: CraftPart) -> Quat:
        """``attRot0``: this part's rotation in its parent's frame."""
        return q_norm(q_mul(q_inv(parent.rot), self.rot))

    def rel_pos(self, parent: CraftPart) -> Vec3:
        """``attPos0``: this part's position in its parent's frame."""
        return q_rot(q_inv(parent.rot), _sub(self.pos, parent.pos))


@dataclass(slots=True)
class Craft:
    name: str
    parts: list[CraftPart]
    description: str = ""
    facility: str = "VAB"  # VAB | SPH
    vessel_type: str = "Ship"
    flag: str = "Squad/Flags/default"
    ksp_version: str = KSP_VERSION
    persistent_id: int = 0
    notes: list[str] = field(default_factory=list)  # inconsistencies found while reading a file

    @property
    def root_index(self) -> int:
        roots = [i for i, p in enumerate(self.parts) if p.parent is None]
        if len(roots) != 1:
            raise CraftError(f"{self.name}: expected exactly one root part, found {len(roots)}")
        return roots[0]

    def children(self, index: int) -> list[int]:
        return [i for i, p in enumerate(self.parts) if p.parent == index]

    def subtree(self, index: int) -> list[int]:
        """Indices of ``index`` and everything attached below it."""
        out: list[int] = []
        todo = [index]
        while todo:
            i = todo.pop()
            out.append(i)
            todo.extend(self.children(i))
        return out

    def stage_count(self) -> int:
        """Number of stages the craft has: the highest stage number in use, plus one."""
        return max((p.ignite for p in self.parts if p.ignite >= 0), default=-1) + 1


@dataclass(slots=True)
class Placement:
    """A part and where it goes; the input to :func:`place`.

    ``name`` is the part's config name; ``id`` is this placement's own key (the part name unless
    given), which is what ``parent`` refers to. Several placements may share a ``name`` (four solar
    panels round a pod) as long as their ids differ. ``group`` names the staging group the part
    belongs to (an engine and the tank it drains share one); :func:`assign_ignitions` needs it
    only to tell which parts are staged together, so it may be left alone when staging by hand.

    A stack placement needs no node ids for the usual downward stack: the child hangs from the
    parent's ``bottom`` node by its own ``top`` node. Say otherwise for anything else (a parachute
    on top of a pod: ``parent_node="top", child_node="bottom"``).
    """

    name: str  # the part's config name
    attach: str = "stack"  # stack | surface
    parent: str | None = None  # id of the parent placement; None = the root
    id: str | None = None  # this placement's key; defaults to the part name
    parent_node: str | None = None
    child_node: str | None = None
    azimuth_deg: float = 0.0  # surface: around the parent's axis, 0 = +X
    height: float = 0.0  # surface: along the parent's axis
    radius: float | None = None  # surface: from the parent's axis; None = its bulkhead radius
    tilt_deg: float = 0.0  # surface: 0 = straight out of the side
    ignite: int = -1
    boot_file: str | None = None
    group: str = ""  # which stage this part belongs to; "" = not staged by group

    def __post_init__(self) -> None:
        if self.id is None:
            self.id = self.name


# ---------------------------------------------------------------------------------------------
# Geometry


def stack_child(
    parent_pos: Vec3, parent_rot: Quat, parent: Part, parent_node: str, child: Part, child_node: str
) -> tuple[Vec3, Quat]:
    """Position and rotation of ``child`` stacked onto ``parent``'s ``parent_node``.

    The two nodes meet face to face, so the child's node direction is turned against the parent's
    and the two node positions coincide::

        child.rot = parent.rot * from_to(child_node.dir, -parent_node.dir)
        child.pos = parent.pos + parent.rot * parent_node.pos - child.rot * child_node.pos

    Holds to under a millimetre on every stack attachment of the 1.12.x reference craft, with node
    positions multiplied by each part's ``rescaleFactor`` (a part with ``rescaleFactor = 0.5``
    writes its node at half the config value).
    """
    pn, cn = parent.node(parent_node), child.node(child_node)
    if pn is None:
        raise CraftError(f"{parent.name} has no node {parent_node!r}")
    if cn is None:
        raise CraftError(f"{child.name} has no node {child_node!r}")
    local = q_from_to(cn.dir, (-pn.dir[0], -pn.dir[1], -pn.dir[2]))
    rot = q_norm(q_mul(parent_rot, local))
    pos = _sub(_add(parent_pos, q_rot(parent_rot, pn.pos)), q_rot(rot, cn.pos))
    return pos, rot


def _skin_radius(part: Part) -> float:
    known = [_BULKHEAD[b] for b in part.bulkheads if b in _BULKHEAD]
    return max(known) / 2 if known else 0.0


def _surface_rotation(node: AttachNode, normal: Vec3) -> Quat:
    """Rotation that turns a part's ``attach`` node onto the parent's outward ``normal``.

    Two things are fixed: the node's direction, and the roll about it. The game points a Z-axis
    node (a booster, a radial tank, a solar panel) along the outward normal and an X- or Y-axis
    node (a wing, a fin, a decoupler) against it, then rolls the part so the side of it that was
    "up" when authored stays up. Measured on 378 surface attachments to cylindrical parents in
    files the game wrote: this reproduces the rotation to within 5 degrees for 67% of them, and
    for every rocket part tried (radial decouplers, solar panels, launch clamps, radial tanks,
    batteries, fins, antennas). The rest are parts whose roll the player chose.
    """
    d = _unit(node.dir)
    if d is None:
        return IDENTITY
    axis = max(range(3), key=lambda i: abs(d[i]))
    sign = 1.0 if axis == 2 else -1.0
    target = (normal[0] * sign, normal[1] * sign, normal[2] * sign)
    up, side = (0.0, 1.0, 0.0), (1.0, 0.0, 0.0)
    local_ref = _perp(up, d) or _perp(side, d)
    world_ref = _perp(up, target) or _perp(side, target)
    if local_ref is None or world_ref is None:
        return q_from_to(d, target, fallback_axis=(0.0, 1.0, 0.0))
    return q_norm(q_mul(_q_basis(target, world_ref), q_inv(_q_basis(d, local_ref))))


def surface_child(
    parent_pos: Vec3, parent_rot: Quat, parent: Part, child: Part,
    azimuth_deg: float, height: float, radius: float | None, tilt_deg: float,
) -> tuple[Vec3, Quat]:
    """Position and rotation of ``child`` attached to ``parent``'s side.

    The child's ``attach`` node is put on the parent's skin at ``height`` along the parent's axis
    and ``radius`` from it, oriented by :func:`_surface_rotation`. The game ray-casts against a
    named mesh collider, which no config file describes; measured on files it wrote, the contact
    radius is the parent's bulkhead radius to within 3 cm for most attachments (1.208-1.244 m on a
    2.5 m tank, 0.604-0.634 m on a 1.25 m tank) and up to 0.3 m off for parts that sit in a
    recess (RCS blocks, Sepratrons). On a cone or a fairing it is an estimate.
    """
    na = child.node("attach")
    if na is None:
        raise CraftError(f"{child.name} cannot be surface-attached: it has no attach node")
    r = _skin_radius(parent) if radius is None else radius
    a, t = math.radians(azimuth_deg), math.radians(tilt_deg)
    normal = (math.cos(t) * math.cos(a), math.sin(t), math.cos(t) * math.sin(a))
    rot = q_norm(q_mul(parent_rot, _surface_rotation(na, normal)))
    contact = (normal[0] * r, height + normal[1] * r, normal[2] * r)
    pos = _sub(_add(parent_pos, q_rot(parent_rot, contact)), q_rot(rot, na.pos))
    return pos, rot


def placement_order(placements: list[Placement]) -> list[Placement]:
    """The placements in the order :func:`place` builds them, so index ``i`` is ``craft.parts[i]``.

    The root first, then breadth-first: every child after its parent, siblings in list order.
    """
    out: list[Placement] = []
    todo = [p for p in placements if p.parent is None]
    while todo:
        p = todo.pop(0)
        out.append(p)
        todo.extend(c for c in placements if c.parent == p.id)
    return out


def place(name: str, placements: list[Placement], catalogue: Catalogue, *, seed: int = 0) -> Craft:
    """Turn placements into a :class:`Craft`: resolve names, position every part, link the tree.

    Exactly one placement has no parent; it is the root. Every other placement names its parent by
    the parent's ``id``. The craft is lifted so its lowest point sits one metre above the origin.
    Staging fields are left at their defaults; call :func:`finalize_staging` and
    :func:`assign_ignitions` afterwards.
    """
    by_id: dict[str, Placement] = {}
    for p in placements:
        assert p.id is not None
        if p.id in by_id:
            raise CraftError(f"two placements are both keyed {p.id!r}; ids must be unique")
        by_id[p.id] = p
    if sum(1 for p in placements if p.parent is None) != 1:
        raise CraftError("a craft needs exactly one root placement (one with no parent)")
    for p in placements:
        if p.name not in catalogue:
            raise CraftError(f"unknown part {p.name!r}: the game would drop it on load")
        if p.parent is not None and p.parent not in by_id:
            raise CraftError(f"{p.id}: parent {p.parent!r} is not one of the placements")

    rng = random.Random(seed)
    used: set[int] = set()

    def new_uid() -> int:
        while True:
            uid = rng.randint(1, _UID_MAX)
            if uid not in used:
                used.add(uid)
                return uid

    parts: list[CraftPart] = []
    index: dict[str, int] = {}

    def build(p: Placement) -> None:
        info = catalogue[p.name]
        if p.parent is None:
            parts.append(CraftPart(p.name, (0.0, 0.0, 0.0), IDENTITY, None, "root", ignite=p.ignite,
                                   uid=new_uid(), boot_file=p.boot_file))
        else:
            pi = index[p.parent]
            parent = parts[pi]
            pinfo = catalogue[parent.name]
            if p.attach == "stack":
                if not info.allow_stack:
                    raise CraftError(f"{p.name} cannot be stacked onto another part")
                if not pinfo.accepts_stack:
                    raise CraftError(f"{pinfo.name} does not take a part stacked on it")
                pnode = p.parent_node or "bottom"
                cnode = p.child_node or "top"
                if pnode not in pinfo.nodes:
                    raise CraftError(f"{pinfo.name} has no node {pnode!r}")
                if cnode not in info.nodes:
                    raise CraftError(f"{p.name} has no node {cnode!r}")
                pos, rot = stack_child(parent.pos, parent.rot, pinfo, pnode, info, cnode)
                parts.append(CraftPart(p.name, pos, rot, pi, "stack", pnode, cnode, ignite=p.ignite,
                                       uid=new_uid(), boot_file=p.boot_file))
            elif p.attach == "surface":
                if not info.allow_surface:
                    raise CraftError(f"{p.name} cannot be attached to another part's surface")
                if not pinfo.accepts_surface:
                    raise CraftError(f"{pinfo.name} does not take parts on its surface")
                pos, rot = surface_child(parent.pos, parent.rot, pinfo, info, p.azimuth_deg,
                                         p.height, p.radius, p.tilt_deg)
                parts.append(CraftPart(p.name, pos, rot, pi, "surface", ignite=p.ignite,
                                       uid=new_uid(), boot_file=p.boot_file))
            else:
                raise CraftError(f"{p.name}: attach must be stack or surface, not {p.attach!r}")
        assert p.id is not None
        index[p.id] = len(parts) - 1

    for p in placement_order(placements):
        build(p)
    if len(parts) != len(placements):
        missing = sorted(set(by_id) - set(index))
        raise CraftError(f"placements do not form one tree; never placed: {missing}")

    # Copies that share a name, a parent and an attachment are one symmetry group.
    groups: dict[tuple, list[int]] = {}
    for i, cp in enumerate(parts):
        if cp.parent is not None:
            groups.setdefault((cp.name, cp.parent, cp.attach, cp.parent_node), []).append(i)
    for members in groups.values():
        if len(members) > 1:
            for i in members:
                parts[i].symmetry = [j for j in members if j != i]

    lowest = math.inf
    for cp in parts:
        info = catalogue[cp.name]
        ys = [cp.pos[1] + info.node(k).pos[1] for k in info.nodes if info.node(k) is not None] or [cp.pos[1]]  # type: ignore[union-attr]
        lowest = min(lowest, min(ys))
    lift = 1.0 - lowest
    for cp in parts:
        cp.pos = (cp.pos[0], cp.pos[1] + lift, cp.pos[2])

    return Craft(name, parts, persistent_id=rng.randint(1, _UID_MAX))


# ---------------------------------------------------------------------------------------------
# Staging


def finalize_staging(craft: Craft, catalogue: Catalogue) -> None:
    """Fill in ``drop`` (dstg) and ``sep_index`` (sepI) from the tree.

    Both are structural; the game derives them the same way and rewrites them on save.

    * ``drop`` = the part's own ``stageOffset`` if it separates, plus the ``childStageOffset`` of
      every separating part between it and the root. With stock decouplers (offsets 1 and 1) that
      is the number of separators on the way down, counting the part itself. The root is 0.
    * ``sep_index`` = the index of the nearest separating part on the way down, counting the part
      itself; the root is -1.

    Both formulas reproduce every part of the two 1.12.x reference craft (74 of 74).
    """
    memo: dict[int, tuple[int, int]] = {}

    def walk(i: int) -> tuple[int, int]:
        if i in memo:
            return memo[i]
        p = craft.parts[i]
        info = catalogue.get(p.name)
        own = info.decoupler if info else None
        if p.parent is None:
            memo[i] = (0, -1)
        else:
            parent_drop, parent_sep = walk(p.parent)
            pinfo = catalogue.get(craft.parts[p.parent].name)
            above = pinfo.decoupler if pinfo else None
            drop = parent_drop + (own.stage_offset if own else 0) + (above.child_stage_offset if above else 0)
            memo[i] = (drop, parent_sep + 1 if own else parent_sep)
        return memo[i]

    for i, p in enumerate(craft.parts):
        p.drop, p.sep_index = walk(i)


def assign_ignitions(craft: Craft, events: list[list[int]]) -> None:
    """Number the stages from a flight-ordered list of events.

    ``events`` lists, in the order they happen, the part indices each spacebar press activates
    (engines igniting, a decoupler firing, a parachute deploying). KSP numbers stages backwards:
    the launch stage is the highest number and stage 0 fires last, so event ``i`` of ``n`` gets
    stage ``n - 1 - i``. A part named by more than one event keeps the first. Parts in no event
    are not staged (``ignite = -1``).
    """
    for p in craft.parts:
        p.ignite, p.order = -1, -1
    n = len(events)
    for i, members in enumerate(events):
        for position, index in enumerate(members):
            p = craft.parts[index]
            if p.ignite == -1:
                p.ignite, p.order = n - 1 - i, position


# ---------------------------------------------------------------------------------------------
# Writing


def _num(x: float) -> str:
    """A float as KSP writes it: up to 9 significant digits, exponent only when very small."""
    if x == int(x) and abs(x) < 1e15:
        return str(int(x))
    return f"{x:.9G}"


def _vec(v: Vec3) -> str:
    return ",".join(_num(c) for c in v)


def _bar(v: Vec3) -> str:
    return "|".join(_num(c) for c in v)


def _quat(q: Quat) -> str:
    return ",".join(_num(c) for c in q)


def craft_id(name: str, uid: int) -> str:
    """The id a craft file gives a part: the config name with dots for underscores, then the uid."""
    return f"{name.replace('_', '.')}_{uid}"


def split_id(part_id: str) -> tuple[str, int]:
    """``mk1pod.v2_4294466236`` -> ``("mk1pod_v2", 4294466236)``."""
    m = _ID.match(part_id)
    if not m:
        return part_id.replace(".", "_"), 0
    return m.group("name").replace(".", "_"), int(m.group("uid"))


def _node(catalogue: Catalogue, part: CraftPart, node_id: str) -> AttachNode:
    info = catalogue.get(part.name)
    node = info.node(node_id) if info else None
    if node is None:
        raise CraftError(f"{part.id}: cannot write it, {part.name} has no node {node_id!r} in the catalogue")
    return node


def _attn(node: AttachNode, other_id: str) -> str:
    """An ``attN`` line in the 1.10+ form.

    ``node,otherPart_px|py|pz_dx|dy|dz_px0|py0|pz0_dx0|dy0|dz0``: the node's position and
    direction in the writing part's own space, then the same before the last edit. Every line of
    the 1.12.x reference craft carries its node's config values times ``scale`` times
    ``rescaleFactor`` (within 0.1 mm for every compiled stock part) and repeats them unchanged in
    the "original" half.
    """
    p, d = _bar(node.pos), _bar(node.dir)
    return f"{node.id},{other_id}_{p}_{d}_{p}_{d}"


def _size(craft: Craft, catalogue: Catalogue) -> Vec3:
    xs, ys, zs = [], [], []
    for p in craft.parts:
        info = catalogue[p.name]
        r = max(_skin_radius(info), 0.05)
        xs += [p.pos[0] - r, p.pos[0] + r]
        zs += [p.pos[2] - r, p.pos[2] + r]
        nodes = [info.node(k) for k in info.nodes]
        ys += [p.pos[1] + n.pos[1] for n in nodes if n is not None] or [p.pos[1]]
    return (max(xs) - min(xs), max(ys) - min(ys), max(zs) - min(zs))


def to_node(craft: Craft, catalogue: Catalogue) -> Node:
    """The craft as a ConfigNode tree.

    Every part must be in the catalogue: the node positions and directions in the attachment
    lines come from it, and the game would drop an unknown part anyway.
    """
    for p in craft.parts:
        if p.name not in catalogue:
            raise CraftError(f"{p.id}: {p.name!r} is not in the catalogue; the game would drop it on load")
    doc = Node("")
    doc.add("ship", craft.name)
    doc.add("version", craft.ksp_version)
    doc.add("description", craft.description.replace("\n", " ").replace("//", "/"))
    doc.add("type", craft.facility)
    doc.add("size", _vec(_size(craft, catalogue)))
    doc.add("steamPublishedFileId", "0")
    doc.add("persistentId", str(craft.persistent_id or 1))
    doc.add("rot", "0,0,0,1")
    doc.add("missionFlag", craft.flag)
    doc.add("vesselType", craft.vessel_type)
    doc.add("OverrideDefault", "False,False,False,False")
    doc.add("OverrideActionControl", "0,0,0,0")
    doc.add("OverrideAxisControl", "0,0,0,0")
    doc.add("OverrideGroupNames", ",,,")
    for i in range(len(craft.parts)):
        doc.nodes.append(_part_node(craft, i, catalogue))
    return doc


def _part_node(craft: Craft, i: int, catalogue: Catalogue) -> Node:
    p = craft.parts[i]
    n = Node("PART")
    n.add("part", p.id)
    n.add("partName", "Part")
    n.add("persistentId", str(p.uid))
    n.add("pos", _vec(p.pos))
    n.add("attPos", "0,0,0")
    if p.parent is None:
        # The root's attPos0/attRot0 are its world position and rotation.
        n.add("attPos0", _vec(p.pos))
        n.add("rot", _quat(p.rot))
        n.add("attRot", "0,0,0,1")
        n.add("attRot0", _quat(p.rot))
    else:
        parent = craft.parts[p.parent]
        n.add("attPos0", _vec(p.rel_pos(parent)))
        n.add("rot", _quat(p.rot))
        n.add("attRot", "0,0,0,1")
        n.add("attRot0", _quat(p.rel_rot(parent)))
    n.add("mir", "1,1,1")
    n.add("symMethod", "Radial")
    n.add("autostrutMode", "Off")
    n.add("rigidAttachment", "False")
    n.add("istg", str(p.ignite))
    n.add("resPri", "0")
    n.add("dstg", str(max(p.drop, 0)))
    n.add("sidx", str(p.order))
    n.add("sqor", str(p.ignite))
    n.add("sepI", str(p.sep_index))
    n.add("attm", "1" if p.attach == "surface" else "0")
    n.add("sameVesselCollision", "False")
    n.add("modCost", "0")
    n.add("modMass", "0")
    n.add("modSize", "0,0,0")
    children = craft.children(i)
    for c in children:
        n.add("link", craft.parts[c].id)
    for s in p.symmetry:
        n.add("sym", craft.parts[s].id)
    if p.parent is not None:
        parent_id = craft.parts[p.parent].id
        if p.attach == "stack" and p.child_node:
            n.add("attN", _attn(_node(catalogue, p, p.child_node), parent_id))
        elif p.attach == "surface":
            # With a collider name, the 1.10+ six-field form; without one, the two-field form
            # the game wrote up to 1.6. Whether 1.12.5 still reads the short form is unverified.
            if p.collider:
                na = _node(catalogue, p, "attach")
                n.add("srfN", f"srfAttach,{parent_id},{p.collider},{_bar(na.pos)},{_bar(na.dir)},{_bar(na.pos)}")
            else:
                n.add("srfN", f"srfAttach,{parent_id}")
    for c in children:
        child = craft.parts[c]
        if child.attach == "stack" and child.parent_node:
            n.add("attN", _attn(_node(catalogue, p, child.parent_node), child.id))
    n.nodes.append(Node("EVENTS"))
    n.nodes.append(Node("ACTIONS"))
    n.nodes.append(Node("PARTDATA"))
    if p.boot_file is not None:
        m = Node("MODULE")
        m.add("name", "kOSProcessor")
        m.add("isEnabled", "True")
        m.add("bootFile", p.boot_file)
        m.add("stagingEnabled", "True")
        m.add("activated", "True")
        n.nodes.append(m)
    for name, (amount, max_amount) in (p.resources or {}).items():
        r = Node("RESOURCE")
        r.add("name", name)
        r.add("amount", _num(amount))
        r.add("maxAmount", _num(max_amount))
        r.add("flowState", "True")
        r.add("isTweakable", "True")
        r.add("hideFlow", "False")
        r.add("isVisible", "True")
        r.add("flowMode", "Both")
        n.nodes.append(r)
    return n


def write(craft: Craft, path: Path, catalogue: Catalogue) -> Path:
    """Write ``craft`` as a ``.craft`` file and return the path."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(dumps(to_node(craft, catalogue)), encoding="utf-8", newline="\n")
    return path


# ---------------------------------------------------------------------------------------------
# Reading


def _vec3(s: str | None) -> Vec3:
    if not s:
        return (0.0, 0.0, 0.0)
    nums = [float(x) for x in s.split(",") if x.strip()]
    if len(nums) != 3:
        raise CraftError(f"expected three numbers, got {s!r}")
    return (nums[0], nums[1], nums[2])


def _quat4(s: str | None) -> Quat:
    if not s:
        return IDENTITY
    nums = [float(x) for x in s.split(",") if x.strip()]
    if len(nums) != 4:
        raise CraftError(f"expected a quaternion, got {s!r}")
    return (nums[0], nums[1], nums[2], nums[3])


def _int(s: str | None, default: int = -1) -> int:
    try:
        return int(float(s)) if s is not None else default
    except ValueError:
        return default


def _float(s: str | None) -> float:
    try:
        return float(s) if s is not None else 0.0
    except ValueError:
        return 0.0


def _attach_ref(line: str) -> tuple[str, str]:
    """The node and the other part's id from an ``attN`` line in either file generation.

    Up to 1.6: ``top,otherPart`` or ``top,otherPart_0|0.9375|0``. From 1.10:
    ``top,otherPart_px|py|pz_dx|dy|dz_px0|py0|pz0_dx0|dy0|dz0``. A node with nothing on it reads
    ``top,Null_0_...``. Because an id holds no underscore, every trailing group that contains a
    ``|`` is node data and the id is whatever precedes them.
    """
    node, _, rest = line.partition(",")
    rest = rest.strip()
    if rest.startswith("Null_"):
        return node, ""
    tokens = rest.split("_")
    while len(tokens) > 1 and "|" in tokens[-1]:
        tokens.pop()
    return node, "_".join(tokens)


def read(text: str) -> Craft:
    """Parse a ``.craft`` file written by the game into a :class:`Craft`.

    ``link`` lines decide who is whose child; the child's own ``attN``/``srfN`` line then says on
    which node. Module state and other editor bookkeeping are dropped (the game rebuilds them from
    the part prefabs), except a kOS processor's boot file. Inconsistencies in the file are
    recorded in :attr:`Craft.notes` rather than raised.
    """
    doc = parse(text)
    blocks = doc.children("PART")
    if not blocks:
        raise CraftError("no PART blocks")
    index: dict[str, int] = {}
    for n in blocks:
        part_id = n.get("part")
        if not part_id:
            raise CraftError("a PART block has no part id")
        if part_id in index:
            raise CraftError(f"duplicate part id {part_id!r}")
        index[part_id] = len(index)

    parts: list[CraftPart] = []
    notes: list[str] = []
    taken: set[int] = set()
    for n in blocks:
        name, uid = split_id(n.get("part", ""))
        if uid == 0 or uid in taken:  # an id without a uid, or a repeated one: give it a fresh one
            uid = max(taken, default=0) + 1
            notes.append(f"{n.get('part')}: no unique uid in the file, using {uid}")
        taken.add(uid)
        p = CraftPart(name, _vec3(n.get("pos")), _quat4(n.get("rot")), uid=uid)
        p.ignite = _int(n.get("istg"))
        p.drop = _int(n.get("dstg"))
        p.order = _int(n.get("sidx"))
        p.sep_index = _int(n.get("sepI"))
        for m in n.children("MODULE"):
            if m.get("name") == "kOSProcessor":
                b = m.get("bootFile")
                p.boot_file = None if b in (None, "", "None") else b
        res = {}
        for r in n.children("RESOURCE"):
            if r.get("name"):
                res[r.get("name", "")] = (_float(r.get("amount")), _float(r.get("maxAmount")))
        p.resources = res or None
        p.symmetry = [index[s] for s in n.get_all("sym") if s in index]
        parts.append(p)

    # Parent from the parent's `link` lines.
    parent: dict[int, int] = {}
    for i, n in enumerate(blocks):
        for child_id in n.get_all("link"):
            c = index.get(child_id)
            if c is None:
                notes.append(f"{blocks[i].get('part')}: link to unknown part {child_id!r}")
            elif c in parent:
                notes.append(f"{child_id}: linked from two parts")
            else:
                parent[c] = i
    for c, i in parent.items():
        parts[c].parent = i

    # The child's own record says which of its nodes meets the parent.
    for i, n in enumerate(blocks):
        if i not in parent:
            continue
        own_id = n.get("part", "")
        parent_id = blocks[parent[i]].get("part", "")
        for line in n.get_all("attN"):
            node, other = _attach_ref(line)
            if other == parent_id:
                parts[i].attach, parts[i].child_node = "stack", node
                break
        else:
            for line in n.get_all("srfN"):
                f = line.split(",")
                if len(f) >= 2 and f[1].strip() == parent_id:
                    parts[i].attach = "surface"
                    parts[i].collider = f[2].strip() if len(f) > 2 and f[2].strip() else None
                    break
            else:
                named = [o for o in (_attach_ref(l)[1] for l in n.get_all("attN")) if o]
                named += [l.split(",")[1].strip() for l in n.get_all("srfN") if len(l.split(",")) >= 2]
                detail = f" (its own lines name {', '.join(named)})" if named else ""
                notes.append(f"{own_id}: linked from {parent_id} but has no attN/srfN line naming it{detail}")

    # Every part but the root is linked from exactly one other part. More than one part with no
    # incoming link means the tree is broken, whichever of them was meant to be the root.
    unlinked = [i for i in range(len(blocks)) if i not in parent]
    if len(unlinked) > 1:
        for i in unlinked:
            notes.append(f"{blocks[i].get('part')}: no part links to it ({len(unlinked)} parts have no parent)")

    # The parent's record says which of its nodes the child occupies. The two node names differ
    # (a pod's ``bottom`` sits on a rover's ``front``), so the child id alone identifies the line.
    # A parent can hold several stack children, one per line, so every line is considered.
    for i, n in enumerate(blocks):
        for line in n.get_all("attN"):
            node, other = _attach_ref(line)
            c = index.get(other)
            if c is not None and parent.get(c) == i and parts[c].parent_node is None:
                parts[c].parent_node = node

    return Craft(
        name=doc.get("ship", "") or "",
        parts=parts,
        description=doc.get("description", "") or "",
        facility=doc.get("type", "VAB") or "VAB",
        vessel_type=doc.get("vesselType", "Ship") or "Ship",
        flag=doc.get("missionFlag", "") or "",
        ksp_version=doc.get("version", "") or "",
        persistent_id=_int(doc.get("persistentId"), 0),
        notes=notes,
    )


# ---------------------------------------------------------------------------------------------
# Checking


def check(craft: Craft, catalogue: Catalogue | None = None) -> list[str]:
    """Problems that would make the game load something other than this craft.

    Empty means the file is consistent. A craft that passes here can still look wrong in the VAB
    (a surface attachment a few centimetres off, a part the game repositions), but one that fails
    here will.
    """
    problems: list[str] = list(craft.notes)
    count = len(craft.parts)
    ids = [p.id for p in craft.parts]
    if len(set(ids)) != len(ids):
        problems.append("part ids are not unique")
    if len({p.uid for p in craft.parts}) != count:
        problems.append("part uids are not unique")
    if sum(1 for p in craft.parts if p.parent is None) != 1:
        problems.append(f"expected one root part, found {sum(1 for p in craft.parts if p.parent is None)}")
    if not craft.name.strip():
        problems.append("the craft has no name")
    if re.search(r"[\r\n{}]|\s//", craft.name):
        problems.append(f"craft name {craft.name!r} contains characters the format cannot carry")

    for i, p in enumerate(craft.parts):
        if catalogue is not None and p.name not in catalogue:
            problems.append(f"{p.id}: unknown part {p.name!r}; the game drops it on load")
        if p.parent is not None and not 0 <= p.parent < count:
            problems.append(f"{p.id}: parent index {p.parent} is out of range")
        if p.parent == i:
            problems.append(f"{p.id}: a part cannot be its own parent")
        for s in p.symmetry:
            if not 0 <= s < count:
                problems.append(f"{p.id}: symmetry partner {s} is out of range")
            elif s == i:
                problems.append(f"{p.id}: lists itself as its own symmetry partner")
        if not all(math.isfinite(c) for c in p.pos + p.rot):
            problems.append(f"{p.id}: position or rotation is not finite")
            continue
        length = math.sqrt(sum(c * c for c in p.rot))
        if abs(length - 1.0) > 1e-4:
            problems.append(f"{p.id}: rotation is not a unit quaternion (length {length:.6f})")
        if p.attach == "stack":
            if p.parent is None:
                problems.append(f"{p.id}: stack-attached but has no parent")
                continue
            if not p.parent_node or not p.child_node:
                problems.append(f"{p.id}: stack attachment is missing a node id")
                continue
            if catalogue is None or not 0 <= p.parent < count:
                continue
            info, pinfo = catalogue.get(p.name), catalogue.get(craft.parts[p.parent].name)
            if info is not None and info.node(p.child_node) is None:
                problems.append(f"{p.id}: {p.name} has no node {p.child_node!r}")
            if pinfo is not None and pinfo.node(p.parent_node) is None:
                problems.append(f"{p.id}: {pinfo.name} has no node {p.parent_node!r}")
            if info is not None and not info.allow_stack:
                problems.append(f"{p.id}: {p.name} cannot be stacked onto another part")
            if pinfo is not None and not pinfo.accepts_stack:
                problems.append(f"{p.id}: {pinfo.name} does not take a part stacked on it")
            if info is not None and pinfo is not None:
                try:
                    pos, _ = stack_child(craft.parts[p.parent].pos, craft.parts[p.parent].rot, pinfo,
                                         p.parent_node, info, p.child_node)
                except CraftError as exc:
                    problems.append(f"{p.id}: {exc}")
                    continue
                err = max(abs(a - b) for a, b in zip(pos, p.pos))
                if err > 1e-3:
                    problems.append(
                        f"{p.id}: position is {err * 1000:.1f} mm from where {p.parent_node}/{p.child_node} "
                        "put it; the nodes would not meet"
                    )
        elif p.attach == "surface":
            if p.parent is None:
                problems.append(f"{p.id}: surface-attached but has no parent")
            elif catalogue is not None:
                info = catalogue.get(p.name)
                if info is not None and not info.allow_surface:
                    problems.append(f"{p.id}: {p.name} cannot be attached to another part's surface")
                pinfo = catalogue.get(craft.parts[p.parent].name)
                if pinfo is not None and not pinfo.accepts_surface:
                    problems.append(f"{p.id}: {pinfo.name} does not take parts on its surface")

    # Every part must reach the root without a loop.
    done: set[int] = set()
    for i in range(count):
        chain: list[int] = []
        j: int | None = i
        while j is not None and j not in done and j not in chain:
            chain.append(j)
            parent = craft.parts[j].parent
            j = parent if parent is not None and 0 <= parent < count else None
        if j is not None and j in chain:
            problems.append(f"{craft.parts[j].id}: attachment loop")
        done.update(chain)

    stages = sorted({p.ignite for p in craft.parts if p.ignite >= 0})
    if stages and stages != list(range(stages[-1] + 1)):
        problems.append(f"stages are not contiguous from 0: {stages}")
    if catalogue is not None and not any(
        p.ignite >= 0 and (info := catalogue.get(p.name)) is not None and info.is_engine
        for p in craft.parts
    ):
        problems.append("no engine is staged: nothing would lift off")
    return problems
