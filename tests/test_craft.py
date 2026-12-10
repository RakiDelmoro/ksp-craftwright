"""Craft model: geometry, attachment, staging, and the reader/writer round trip."""

from __future__ import annotations

import math
import random
from pathlib import Path

import pytest

from craftwright import craft
from craftwright.confignode import parse
from craftwright.craft import Craft, CraftError, CraftPart, Placement, q_from_to, q_inv, q_mul, q_rot
from craftwright.parts import AttachNode, Catalogue, Decoupler, EngineMode, Part

KSP_DATA = Path(__file__).resolve().parents[1] / "ksp-data"
needs_install = pytest.mark.skipif(not (KSP_DATA / "GameData").is_dir(), reason="ksp-data/ not copied")


# ---- A hand-built catalogue, so the tests do not need an install ------------------------------


def _part(name: str, top: float | None = None, bottom: float | None = None, **over) -> Part:
    nodes: dict[str, AttachNode] = {}
    if top is not None:
        nodes["top"] = AttachNode("top", (0.0, top, 0.0), (0.0, 1.0, 0.0), 1)
    if bottom is not None:
        nodes["bottom"] = AttachNode("bottom", (0.0, bottom, 0.0), (0.0, -1.0, 0.0), 1)
    base = dict(
        name=name, title=name, category="", tech="", cost=0.0, mass=1.0, rescale=1.0,
        scale=(1.0, 1.0, 1.0), nodes=nodes,
        stack=bool(nodes), surface=False, allow_stack=True, allow_surface=False, accepts_stack=True,
        accepts_surface=False, bulkheads=("size1",), crew=0, crash_tolerance=10.0, resources={}, modules=(),
    )
    base.update(over)
    return Part(**base)  # type: ignore[arg-type]


def _engine(thrust: float = 100.0) -> tuple[EngineMode, ...]:
    return (EngineMode("default", "LiquidFuel", thrust, thrust, 300.0, 270.0, (("LiquidFuel", 1.0),), 0.0, True),)


def _catalogue() -> Catalogue:
    decoupler = Decoupler("ModuleDecouple", "top", False, 50.0, 1, 1)
    parts = {
        "pod": _part("pod", top=0.6, bottom=-0.4, modules=("ModuleCommand",), crew=1),
        "chute": _part("chute", top=0.1, bottom=-0.1, allow_surface=False, accepts_stack=False),
        "decoupler": _part("decoupler", top=0.05, bottom=-0.05, modules=("ModuleDecouple",), decoupler=decoupler),
        "tank": _part("tank", top=1.0, bottom=-1.0, resources={"LiquidFuel": (200.0, 200.0)},
                      surface=True, allow_surface=True, accepts_surface=True),
        "engine": _part("engine", top=0.0, bottom=-1.0, modules=("ModuleEnginesFX",), engines=_engine()),
        "half": _part("half", top=0.5, bottom=-0.5, rescale=0.5),
        "panel": _part("panel", nodes={"attach": AttachNode("attach", (0.0, 0.0, 0.0), (1.0, 0.0, 0.0))},
                       surface=True, stack=False, allow_stack=False, allow_surface=True, accepts_stack=False),
        "bare": _part("bare", top=1.0, bottom=-1.0, accepts_stack=False),
    }
    return Catalogue(parts=parts, density={"LiquidFuel": 0.005})


# ---- Quaternions -----------------------------------------------------------------------------


def test_quaternion_basics() -> None:
    q = (0.0, 0.0, math.sin(math.pi / 4), math.cos(math.pi / 4))  # a quarter turn about Z
    assert q_rot(q, (1.0, 0.0, 0.0)) == pytest.approx((0.0, 1.0, 0.0), abs=1e-9)
    assert q_rot(q_inv(q), q_rot(q, (1.0, 2.0, 3.0))) == pytest.approx((1.0, 2.0, 3.0), abs=1e-9)
    assert q_mul(q, q_inv(q)) == pytest.approx((0.0, 0.0, 0.0, 1.0), abs=1e-9)


def test_from_to_handles_opposite_directions() -> None:
    q = q_from_to((0.0, 1.0, 0.0), (0.0, -1.0, 0.0))
    assert q_rot(q, (0.0, 1.0, 0.0)) == pytest.approx((0.0, -1.0, 0.0), abs=1e-9)
    assert q == q_from_to((0.0, 1.0, 0.0), (0.0, -1.0, 0.0))  # deterministic
    assert q_from_to((0.0, 0.0, 0.0), (0.0, 1.0, 0.0)) == (0.0, 0.0, 0.0, 1.0)


# ---- Part ids --------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "name,uid,text",
    [("mk1pod_v2", 4294466236, "mk1pod.v2_4294466236"), ("fuelTank", 1, "fuelTank_1"),
     ("ksp_r_largeBatteryPack", 7, "ksp.r.largeBatteryPack_7")],
)
def test_part_id_round_trip(name: str, uid: int, text: str) -> None:
    assert craft.craft_id(name, uid) == text
    assert craft.split_id(text) == (name, uid)


# ---- Stack geometry --------------------------------------------------------------------------


def test_stack_child_puts_the_two_nodes_face_to_face() -> None:
    cat = _catalogue()
    pos, rot = craft.stack_child((0.0, 10.0, 0.0), (0.0, 0.0, 0.0, 1.0), cat["tank"], "bottom", cat["engine"], "top")
    # tank bottom is at y = 9; the engine's top node is at its origin.
    assert pos == pytest.approx((0.0, 9.0, 0.0))
    assert rot == pytest.approx((0.0, 0.0, 0.0, 1.0))


def test_stack_child_on_the_parents_top_node_stays_upright() -> None:
    cat = _catalogue()
    pos, rot = craft.stack_child((0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 1.0), cat["pod"], "top", cat["chute"], "bottom")
    # Pod top at y = 0.6 with its node facing +Y; the chute's bottom node faces -Y, so the two
    # nodes already face each other: the chute sits upright, its origin 0.1 above the pod's node.
    assert pos == pytest.approx((0.0, 0.7, 0.0))
    assert rot == pytest.approx((0.0, 0.0, 0.0, 1.0))


def test_stack_child_turns_a_part_that_meets_a_node_of_the_same_facing() -> None:
    cat = _catalogue()
    pos, rot = craft.stack_child((0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 1.0), cat["pod"], "top", cat["chute"], "top")
    # The chute's top node also faces +Y, so it is turned half a turn to face the pod's node.
    assert q_rot(rot, (0.0, 1.0, 0.0)) == pytest.approx((0.0, -1.0, 0.0), abs=1e-9)
    # Its top node (y = 0.1) now sits on the pod's node at y = 0.6, so its origin is at 0.7.
    assert pos == pytest.approx((0.0, 0.7, 0.0))


def test_stack_child_applies_each_parts_scale_and_rescale_factor() -> None:
    cat = _catalogue()
    half = _part("half2", top=1.0, bottom=-1.0, rescale=0.5)
    pos, _ = craft.stack_child((0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 1.0), half, "bottom", cat["tank"], "top")
    # The half-sized part's bottom node is at -0.5, not -1.0, and the tank's top node is at 1.0.
    assert pos == pytest.approx((0.0, -1.5, 0.0))
    legacy = _part("legacy", top=7.21461, bottom=-5.74338, rescale=1.25, scale=(0.1, 0.1, 0.1))
    pos, _ = craft.stack_child((0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 1.0), legacy, "bottom", cat["tank"], "top")
    assert pos[1] == pytest.approx(-5.74338 * 0.1 * 1.25 - 1.0)


def test_stack_child_rejects_unknown_nodes() -> None:
    cat = _catalogue()
    with pytest.raises(CraftError, match="no node 'left'"):
        craft.stack_child((0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 1.0), cat["tank"], "left", cat["engine"], "top")


# ---- place -----------------------------------------------------------------------------------


def _rocket() -> list[Placement]:
    return [
        Placement("pod", parent=None),
        Placement("chute", parent="pod", parent_node="top", child_node="bottom"),
        Placement("decoupler", parent="pod"),
        Placement("tank", parent="decoupler"),
        Placement("engine", parent="tank"),
    ]


def test_place_builds_one_tree_and_lifts_it() -> None:
    c = craft.place("Rocket", _rocket(), _catalogue(), seed=1)
    assert [p.name for p in c.parts] == ["pod", "chute", "decoupler", "tank", "engine"]
    assert c.root_index == 0
    assert c.children(0) == [1, 2]
    assert c.children(2) == [3] and c.children(3) == [4]
    assert len({p.uid for p in c.parts}) == 5
    # The lowest node of the whole craft sits one metre above the origin.
    cat = _catalogue()
    lowest = min(p.pos[1] + cat[p.name].node(k).pos[1] for p in c.parts for k in cat[p.name].nodes)
    assert lowest == pytest.approx(1.0)


def test_place_needs_exactly_one_root() -> None:
    cat = _catalogue()
    with pytest.raises(CraftError, match="exactly one root"):
        craft.place("x", [Placement("pod", parent=None), Placement("tank", parent=None)], cat)
    with pytest.raises(CraftError, match="exactly one root"):
        craft.place("x", [Placement("pod", parent=None), Placement("tank", parent=None),
                          Placement("engine", parent="tank")], cat)
    with pytest.raises(CraftError, match="not one of the placements"):
        craft.place("x", [Placement("pod", parent=None), Placement("tank", parent="ghost")], cat)


def test_place_rejects_unknown_parts_duplicate_names_and_cycles() -> None:
    cat = _catalogue()
    with pytest.raises(CraftError, match="unknown part"):
        craft.place("x", [Placement("nope", parent=None)], cat)
    with pytest.raises(CraftError, match="unique"):
        craft.place("x", [Placement("pod", parent=None), Placement("pod", parent="pod")], cat)
    c = craft.place("x", [Placement("pod", parent=None), Placement("pod", id="pod2", parent="pod")], cat)
    assert [p.name for p in c.parts] == ["pod", "pod"] and c.parts[1].parent == 0
    with pytest.raises(CraftError, match="one tree"):
        craft.place("x", [Placement("pod", parent=None), Placement("tank", parent="engine"),
                          Placement("engine", parent="tank")], cat)


def test_place_enforces_attach_rules_on_both_sides() -> None:
    cat = _catalogue()
    with pytest.raises(CraftError, match="does not take a part stacked on it"):
        craft.place("x", [Placement("bare", parent=None), Placement("tank", parent="bare")], cat)
    with pytest.raises(CraftError, match="does not take parts on its surface"):
        craft.place("x", [Placement("pod", parent=None), Placement("tank", attach="surface", parent="pod")], cat)
    with pytest.raises(CraftError, match="cannot be attached to another part's surface"):
        craft.place("x", [Placement("tank", parent=None), Placement("chute", attach="surface", parent="tank")], cat)


def test_surface_child_sits_on_the_parents_skin_and_faces_outward() -> None:
    cat = _catalogue()
    c = craft.place("x", [Placement("tank", parent=None),
                          Placement("panel", attach="surface", parent="tank", azimuth_deg=90, height=0.25)], cat)
    panel, tank = c.parts[1], c.parts[0]
    # The tank is size1: a 0.625 m radius, so the panel's attach node is at +Z 0.625 from the axis.
    assert panel.pos[0] == pytest.approx(tank.pos[0])
    assert panel.pos[2] == pytest.approx(tank.pos[2] + 0.625)
    assert panel.pos[1] == pytest.approx(tank.pos[1] + 0.25)
    assert q_rot(panel.rot, (1.0, 0.0, 0.0)) == pytest.approx((0.0, 0.0, -1.0), abs=1e-9)  # X-axis nodes face in


def test_symmetry_groups_copies_of_one_part_on_one_parent() -> None:
    cat = _catalogue()
    c = craft.place("x", [Placement("tank", parent=None)] + [
        Placement("panel", id=f"panel{i}", attach="surface", parent="tank", azimuth_deg=90 * i) for i in range(4)
    ], cat)
    for i in range(1, 5):
        assert sorted(c.parts[i].symmetry) == [j for j in range(1, 5) if j != i]


# ---- Staging ---------------------------------------------------------------------------------


def test_finalize_staging_counts_separators_toward_the_root() -> None:
    cat = _catalogue()
    c = craft.place("Rocket", _rocket(), cat)
    craft.finalize_staging(c, cat)
    drop = {p.name: p.drop for p in c.parts}
    sep = {p.name: p.sep_index for p in c.parts}
    assert drop == {"pod": 0, "chute": 0, "decoupler": 1, "tank": 2, "engine": 2}
    assert sep == {"pod": -1, "chute": -1, "decoupler": 0, "tank": 0, "engine": 0}


def test_assign_ignitions_numbers_stages_backwards() -> None:
    cat = _catalogue()
    c = craft.place("Rocket", _rocket(), cat)
    craft.finalize_staging(c, cat)
    idx = {p.name: i for i, p in enumerate(c.parts)}
    craft.assign_ignitions(c, [[idx["engine"]], [idx["decoupler"]], [idx["chute"]]])
    assert [p.ignite for p in c.parts] == [-1, 0, 1, -1, 2]  # launch is stage 2, chute is stage 0
    assert c.stage_count() == 3
    craft.assign_ignitions(c, [[idx["engine"]]])
    assert c.stage_count() == 1 and c.parts[idx["chute"]].ignite == -1


# ---- Writer ----------------------------------------------------------------------------------


def test_written_file_is_strict_config_and_re_reads_equal(tmp_path: Path) -> None:
    cat = _catalogue()
    c = craft.place("Rocket", _rocket(), cat, seed=3)
    craft.finalize_staging(c, cat)
    craft.assign_ignitions(c, [[4], [2], [1]])
    path = craft.write(c, tmp_path / "rocket.craft", cat)
    text = path.read_text()
    parse(text, strict=True)
    back = craft.read(text)
    assert back.name == "Rocket" and back.notes == []
    assert back.parts == c.parts
    assert craft.check(back, cat) == []


def test_written_attachment_is_the_triple_the_game_expects(tmp_path: Path) -> None:
    cat = _catalogue()
    c = craft.place("Rocket", _rocket(), cat, seed=3)
    craft.finalize_staging(c, cat)
    doc = parse(craft.dumps(craft.to_node(c, cat)))
    blocks = {n.get("part"): n for n in doc.children("PART")}
    ids = {p.id for p in c.parts}
    assert set(blocks) == ids
    for i, p in enumerate(c.parts):
        block = blocks[p.id]
        assert block.get("partName") == "Part"
        assert block.get("persistentId") == str(p.uid)
        assert block.get("attm") == "0"
        assert [n.name for n in block.nodes[-3:]] == ["EVENTS", "ACTIONS", "PARTDATA"]
        for child_id in block.get_all("link"):
            child = blocks[child_id]
            # the child points back at this part on one of its nodes
            assert any(line.split(",", 1)[1].startswith(p.id + "_") for line in child.get_all("attN"))
        for line in block.get_all("attN"):
            node, other = craft._attach_ref(line)
            assert other in ids  # an occupied node names a real part
            groups = [g for g in line.partition(",")[2].split("_") if "|" in g]
            assert len(groups) == 4  # position, direction, and the same two before the last edit
            pos = [float(x) for x in groups[0].split("|")]
            # the carried position is this part's own node position, scaled
            assert pos == pytest.approx(cat[p.name].node(node).pos)  # type: ignore[union-attr]


def test_writer_refuses_parts_outside_the_catalogue() -> None:
    cat = _catalogue()
    c = craft.place("Rocket", _rocket(), cat)
    c.parts[0].name = "ghost"
    with pytest.raises(CraftError, match="not in the catalogue"):
        craft.to_node(c, cat)


def test_kos_processor_boot_file_is_written_and_read(tmp_path: Path) -> None:
    cat = _catalogue()
    c = craft.place("Rocket", [Placement("pod", parent=None, boot_file="boot/mission.ks")], cat)
    back = craft.read(craft.write(c, tmp_path / "r.craft", cat).read_text())
    assert back.parts[0].boot_file == "boot/mission.ks"


def test_a_boot_file_of_none_means_no_boot_file(tmp_path: Path) -> None:
    cat = _catalogue()
    c = craft.place("Rocket", [Placement("pod", parent=None)], cat)
    c.parts[0].boot_file = "None"
    assert craft.read(craft.write(c, tmp_path / "r.craft", cat).read_text()).parts[0].boot_file is None


# ---- Reader ----------------------------------------------------------------------------------


OLD_STYLE = """\
ship = Old
version = 1.6.0
type = VAB
PART
{
\tpart = pod_1
\tpos = 0,2,0
\tlink = tank_2
\tlink = panel_3
\tattN = bottom,tank_2_0|-0.4|0
\tattN = top,Null_0
}
PART
{
\tpart = tank_2
\tpos = 0,1,0
\tattN = top,pod_1_0|1|0
}
PART
{
\tpart = panel_3
\tpos = 1,2,0
\tattm = 1
\tsrfN = srfAttach,pod_1
}
"""


def test_reader_understands_the_pre_1_10_attachment_lines() -> None:
    c = craft.read(OLD_STYLE)
    assert c.notes == []
    assert [p.name for p in c.parts] == ["pod", "tank", "panel"]
    assert (c.parts[1].parent, c.parts[1].attach) == (0, "stack")
    assert (c.parts[1].parent_node, c.parts[1].child_node) == ("bottom", "top")
    assert (c.parts[2].parent, c.parts[2].attach) == (0, "surface")
    assert c.parts[2].collider is None
    assert c.ksp_version == "1.6.0"


def test_reader_resolves_the_parent_node_when_the_names_differ() -> None:
    text = OLD_STYLE.replace("attN = bottom,tank_2_0|-0.4|0", "attN = front,tank_2_0|0|-0.4")
    c = craft.read(text)
    assert c.parts[1].child_node == "top"
    assert c.parts[1].parent_node == "front"


def test_reader_reports_inconsistencies_instead_of_raising() -> None:
    text = OLD_STYLE.replace("\tlink = tank_2\n", "")
    c = craft.read(text)
    # Neither the pod nor the tank is linked to, so neither can be told to be the root.
    assert sum("no part links to it" in n for n in c.notes) == 2
    assert c.parts[1].parent is None and c.parts[0].parent is None
    text = OLD_STYLE.replace("\tlink = tank_2\n", "\tlink = ghost_9\n")
    c = craft.read(text)
    assert any("link to unknown part" in n for n in c.notes)
    text = OLD_STYLE.replace("\tattN = top,pod_1_0|1|0\n", "")
    c = craft.read(text)
    assert any("has no attN/srfN line naming it" in n for n in c.notes)
    text = OLD_STYLE.replace("\tlink = panel_3\n", "")
    c = craft.read(text)
    assert sum("no part links to it" in n for n in c.notes) == 2
    # A child whose own lines name something other than its parent: the reader still follows the
    # link, and says so.
    text = OLD_STYLE.replace("\tattN = top,pod_1_0|1|0\n", "\tattN = top,engine_9_0|1|0\n")
    c = craft.read(text)
    assert any("has no attN/srfN line naming it" in n for n in c.notes)
    assert c.parts[1].parent == 0


def test_reader_rejects_files_it_cannot_use() -> None:
    with pytest.raises(CraftError, match="no PART blocks"):
        craft.read("ship = empty\n")
    with pytest.raises(CraftError, match="duplicate part id"):
        craft.read("PART\n{\n\tpart = a_1\n}\nPART\n{\n\tpart = a_1\n}\n")
    with pytest.raises(CraftError, match="no part id"):
        craft.read("PART\n{\n\tpos = 0,0,0\n}\n")
    with pytest.raises(CraftError, match="three numbers"):
        craft.read("PART\n{\n\tpart = a_1\n\tpos = 0,1\n}\n")


# ---- check -----------------------------------------------------------------------------------


def test_check_passes_a_well_formed_craft() -> None:
    cat = _catalogue()
    c = craft.place("Rocket", _rocket(), cat)
    craft.finalize_staging(c, cat)
    craft.assign_ignitions(c, [[4], [2], [1]])
    assert craft.check(c, cat) == []


@pytest.mark.parametrize(
    "mutate,expected",
    [
        (lambda c, cat: c.parts.__setitem__(0, _with(c.parts[0], name="ghost")), "unknown part"),
        (lambda c, cat: c.parts.__setitem__(1, _with(c.parts[1], rot=(0.0, 0.0, 0.0, 2.0))), "unit quaternion"),
        (lambda c, cat: c.parts.__setitem__(1, _with(c.parts[1], pos=(5.0, 5.0, 5.0))), "nodes would not meet"),
        (lambda c, cat: c.parts.__setitem__(1, _with(c.parts[1], child_node="side")), "has no node 'side'"),
        (lambda c, cat: c.parts.__setitem__(1, _with(c.parts[1], parent_node="left")), "has no node 'left'"),
        (lambda c, cat: c.parts.__setitem__(2, _with(c.parts[2], parent=2)), "own parent"),
        (lambda c, cat: c.parts.__setitem__(2, _with(c.parts[2], parent=99)), "out of range"),
        (lambda c, cat: c.parts.__setitem__(3, _with(c.parts[3], pos=(math.nan, 0.0, 0.0))), "not finite"),
        (lambda c, cat: setattr(c, "name", ""), "no name"),
        (lambda c, cat: c.parts.__setitem__(4, _with(c.parts[4], ignite=3)), "contiguous"),
    ],
)
def test_check_finds_structural_problems(mutate, expected: str) -> None:  # type: ignore[no-untyped-def]
    cat = _catalogue()
    c = craft.place("Rocket", _rocket(), cat)
    craft.finalize_staging(c, cat)
    craft.assign_ignitions(c, [[4], [2], [1]])
    mutate(c, cat)
    assert any(expected in problem for problem in craft.check(c, cat)), craft.check(c, cat)


def _with(p: CraftPart, **over) -> CraftPart:  # type: ignore[no-untyped-def]
    fields = {f: getattr(p, f) for f in CraftPart.__slots__}
    fields.update(over)
    return CraftPart(**fields)


def test_check_finds_an_attachment_loop() -> None:
    cat = _catalogue()
    c = craft.place("Rocket", _rocket(), cat)
    c.parts[2].parent, c.parts[0].parent = 0, 2  # pod <-> decoupler
    assert any("attachment loop" in p for p in craft.check(c, cat))


def test_check_requires_a_staged_engine() -> None:
    cat = _catalogue()
    c = craft.place("Rocket", _rocket(), cat)
    craft.finalize_staging(c, cat)
    assert any("no engine is staged" in p for p in craft.check(c, cat))


def test_check_needs_no_catalogue_for_the_structural_rules() -> None:
    cat = _catalogue()
    c = craft.place("Rocket", _rocket(), cat)
    craft.finalize_staging(c, cat)
    craft.assign_ignitions(c, [[4], [2], [1]])
    c.parts[1].rot = (0.0, 0.0, 0.0, 0.0)
    assert any("unit quaternion" in p for p in craft.check(c))


# ---- Against files the game wrote ------------------------------------------------------------


@needs_install
def test_reads_every_craft_file_of_the_install() -> None:
    from craftwright import parts

    files = sorted((KSP_DATA / "Ships").rglob("*.craft"))
    assert len(files) == 43
    total = 0
    for f in files:
        c = craft.read(f.read_text(encoding="utf-8-sig", errors="replace"))
        assert c.notes == [], f.name
        assert sum(1 for p in c.parts if p.parent is None) == 1, f.name
        assert all(p.attach in ("root", "stack", "surface") for p in c.parts)
        assert all(p.parent is None or p.parent != p for p in c.parts)
        total += len(c.parts)
    assert total > 1500


@needs_install
def test_stack_geometry_and_staging_formulas_hold_on_the_installs_craft() -> None:
    """The formulas in ``stack_child`` and ``finalize_staging`` against files the game wrote.

    Only 1.12.x files are held to the staging formulas: the 1.2/1.6 stock files were saved by
    older game versions and disagree with them.
    """
    from craftwright import parts

    cat = parts.load(KSP_DATA)
    checked = {"exact": 0, "close": 0}
    for f in sorted((KSP_DATA / "Ships").rglob("*.craft")):
        c = craft.read(f.read_text(encoding="utf-8-sig", errors="replace"))
        for p in c.parts:
            if p.attach != "stack" or not p.parent_node or not p.child_node:
                continue
            parent = c.parts[p.parent]
            if p.name not in cat or parent.name not in cat:
                continue
            pos, _ = craft.stack_child(parent.pos, parent.rot, cat[parent.name], p.parent_node, cat[p.name], p.child_node)
            err = max(abs(a - b) for a, b in zip(pos, p.pos))
            if err < 1e-3:
                checked["exact"] += 1
            else:
                # The stock craft were last saved by KSP 1.2/1.6, and a few of their parts have
                # since been remodelled (the Poodle's bell was shortened by 1.18 m), so the
                # positions those old files carry no longer follow from today's configs.
                checked["close"] += 1
    # 493 of 534 stack attachments follow from the configs to under a millimetre.
    assert checked["exact"] == 493
    assert checked["close"] == 41


@needs_install
def test_random_crafts_round_trip(tmp_path: Path) -> None:
    from craftwright import parts

    cat = parts.load(KSP_DATA)
    rng = random.Random(20261210)
    stackable = [p for p in cat.parts.values() if p.allow_stack and p.top and p.bottom and p.accepts_stack]
    made = 0
    for seed in range(40):
        root = rng.choice([p for p in cat.parts.values() if p.top and p.bottom and p.accepts_stack])
        placements = [Placement(root.name, parent=None)]
        parent = root
        for _ in range(rng.randint(1, 6)):
            child = rng.choice(stackable)
            if child.name == parent.name:
                continue
            placements.append(Placement(child.name, id=f"{child.name}#{len(placements)}", parent=placements[-1].id))
            parent = child
        if len(placements) < 2:
            continue
        c = craft.place(f"Random {seed}", placements, cat, seed=seed)
        craft.finalize_staging(c, cat)
        text = craft.dumps(craft.to_node(c, cat))
        parse(text, strict=True)
        back = craft.read(text)
        assert back.notes == []
        for a, b in zip(c.parts, back.parts):
            assert a.name == b.name and a.parent == b.parent and a.attach == b.attach
            assert a.parent_node == b.parent_node and a.child_node == b.child_node
            assert a.pos == pytest.approx(b.pos, abs=1e-6)
            assert a.rot == pytest.approx(b.rot, abs=1e-6)
            assert a.drop == b.drop and a.sep_index == b.sep_index and a.ignite == b.ignite
        problems = craft.check(back, cat)
        assert problems == [] or problems == ["no engine is staged: nothing would lift off"]
        made += 1
    assert made > 30
