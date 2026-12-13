"""The craft preview: which model and texture files a part uses, and the geometry the page draws.

The fixture is a tiny KSP folder written on disk in the game's own file formats (part configs,
``.mu`` models, texture files), read by the production catalogue loader and the production
preview.
"""

from __future__ import annotations

import json
import struct
import threading
import time
import urllib.error
import urllib.request
import zlib
from http.server import ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable, Iterator

import pytest

from craftwright import parts, preview, web
from craftwright.craft import Craft, CraftPart
from conftest import CHUTE, RESOURCES, Scripted, _PARTS, plan_for
from test_models import _f, _i, material, mesh, model, node, textures


# ---- A tiny KSP folder ------------------------------------------------------------------------


def fan(count: int, y: float = 0.0) -> tuple[list[float], list[int]]:
    """``count`` separate triangles in the plane z = 0, each with its own three vertices."""
    positions, indices = [], []
    for i in range(count):
        positions += [float(i), y, 0.0, float(i) + 1.0, y, 0.0, float(i), y + 1.0, 0.0]
        indices += [3 * i, 3 * i + 1, 3 * i + 2]
    return positions, indices


def stripes(count: int) -> bytes:
    """``count`` triangles as one mesh with unit texture coordinates."""
    positions, indices = fan(count)
    uvs = []
    for i in range(count):
        uvs += [0.0, 0.0, 1.0, 0.0, 0.0, 1.0]
    return mesh(positions, uvs=uvs, normals=[0.0, 0.0, 1.0] * (3 * count), groups=(indices,))


def _part_config(name: str, body: str = "", **fields: str) -> str:
    lines = f"PART\n{{\n\tname = {name}\n\ttitle = {name.title()}\n\tmass = 1\n\tcost = 100\n\trescaleFactor = 1\n"
    lines += "\tattachRules = 1,0,1,1,0\n\tbulkheadProfiles = size1\n"
    lines += "\tnode_stack_top = 0, 1, 0, 0, 1, 0, 1\n\tnode_stack_bottom = 0, -1, 0, 0, -1, 0, 1\n"
    for key, value in fields.items():
        lines += f"\t{key} = {value}\n"
    return lines + body + "}\n"


def _materials(*specs: tuple[str, str, int | None]) -> bytes:
    """A materials entry: (name, shader, main texture index or None) per material."""
    out = _i(10, len(specs))
    for name, shader, texture in specs:
        props = [("_Color", 0, _f(0.5, 0.5, 0.5, 1.0))]
        if texture is not None:
            props.append(("_MainTex", 4, _i(texture) + _f(1, 1, 0, 0)))
        out += material(name, shader, props)
    return out


def _tank_model(texture: str = "tank.dds") -> bytes:
    """A tank: one quad, two metres tall, whose single material uses the texture named."""
    quad = mesh([-0.5, -1, 0, 0.5, -1, 0, 0.5, 1, 0, -0.5, 1, 0], uvs=[0, 0, 1, 0, 1, 1, 0, 1],
                 normals=[0, 0, 1] * 4, groups=([0, 1, 2, 0, 2, 3],))
    mats = _materials(("hull", "KSP/Diffuse", 0))
    return model(node("tank", children=[node("body", mesh=quad, materials=(0,))],
                      entries=mats + textures(texture), end=False))


def _pod_model() -> bytes:
    """A pod whose objects are told apart by their triangle counts."""
    mats = _materials(("hull", "KSP/Diffuse", 0), ("glass", "KSP/Alpha/Translucent", None),
                      ("screen", "KSP/Alpha/Cutoff", 1), ("fx", "KSP/Particles/Alpha Blended", None))
    children = [
        node("body", mesh=stripes(5), materials=(0,)),
        node("glass", mesh=stripes(1), materials=(1,)),
        node("screen", mesh=stripes(1), materials=(2,)),
        node("canopy", mesh=stripes(2), materials=(0,)),
        node("shroud", mesh=stripes(3), materials=(0,)),
        node("variantOff", mesh=stripes(4), materials=(0,)),
        node("icon", mesh=stripes(5), materials=(0,), tag="Icon_Only"),
        node("fx", mesh=stripes(6), materials=(3,)),
    ]
    return model(node("pod", children=children, entries=mats + textures("hull.dds", "screen.dds"), end=False))


POD_MODULES = """\
\tMODULE
\t{
\t\tname = ModuleParachute
\t\tcanopyName = canopy
\t}
\tMODULE
\t{
\t\tname = ModuleJettison
\t\tbottomNodeName = bottom
\t\tjettisonName = shroud
\t}
\tMODULE
\t{
\t\tname = ModulePartVariants
\t\tbaseVariant = on
\t\tVARIANT
\t\t{
\t\t\tname = on
\t\t\tGAMEOBJECTS
\t\t\t{
\t\t\t\tvariantOff = False
\t\t\t}
\t\t}
\t\tVARIANT
\t\t{
\t\t\tname = off
\t\t}
\t}
"""


@pytest.fixture()
def ksp(tmp_path: Path) -> Path:
    """A KSP folder with a tank (MODEL node) and a pod (mesh line). Returns the folder."""
    folder = tmp_path / "KSP"
    parts_dir = folder / "GameData" / "Squad" / "Parts"
    parts_dir.mkdir(parents=True)
    (parts_dir / "tank.cfg").write_text(_part_config(
        "tank", "\tMODEL\n\t{\n\t\tmodel = Squad/Parts/model\n\t}\n"), encoding="utf-8")
    (parts_dir / "model.mu").write_bytes(_tank_model())
    (parts_dir / "tank.dds").write_bytes(b"DDS tank texture")
    # The pod uses the old `mesh` line and lives in a folder of its own, as the game's parts do.
    (parts_dir / "pod").mkdir()
    (parts_dir / "pod" / "pod.cfg").write_text(_part_config("pod", POD_MODULES, mesh="capsule.mu"), encoding="utf-8")
    (parts_dir / "pod" / "capsule.mu").write_bytes(_pod_model())
    return folder


def _parts_dir(ksp: Path) -> Path:
    return ksp / "GameData" / "Squad" / "Parts"


def previewer(folder: Path) -> preview.Preview:
    return preview.Preview(folder, parts.load(folder))


def rocket(*parts_: CraftPart) -> Craft:
    return Craft("Test", list(parts_))


def unpack(data: bytes) -> tuple[dict[str, Any], int]:
    """The header of a packed model and where its buffers start."""
    assert data[:4] == b"CWM1", "the packed model starts with its magic"
    (length,) = struct.unpack("<I", data[4:8])
    assert length % 4 == 0
    return json.loads(data[8:8 + length]), 8 + length


def floats(data: bytes, base: int, offset: int, count: int) -> list[float]:
    return list(struct.unpack_from(f"<{count}f", data, base + offset))


# ---- Which models a craft shows ----------------------------------------------------------------


def test_a_craft_is_listed_with_each_parts_place_models_and_bounds(ksp: Path) -> None:
    pv = previewer(ksp)
    craft = rocket(
        CraftPart("tank"),
        CraftPart("pod", pos=(0.0, 2.0, 0.0), parent=0, attach="stack", parent_node="top", child_node="bottom"),
        CraftPart("tank", pos=(0.0, 4.0, 0.0), parent=1, attach="stack", parent_node="top", child_node="bottom"),
    )
    view = pv.view(craft)

    assert [(p["name"], p["title"], p["pos"]) for p in view["parts"]] == [
        ("tank", "Tank", [0.0, 0.0, 0.0]), ("pod", "Pod", [0.0, 2.0, 0.0]), ("tank", "Tank", [0.0, 4.0, 0.0])]
    assert all(len(p["models"]) == 1 for p in view["parts"])
    assert view["parts"][0]["models"] == view["parts"][2]["models"]  # one model, drawn twice
    assert view["missing"] == []
    assert view["triangles"] == 2 * 2 + 7  # two tank quads, the pod's body, glass and screen
    assert view["folder"] == str((ksp / "GameData").resolve())


def test_the_bounds_span_every_part_as_it_is_placed(ksp: Path) -> None:
    pv = previewer(ksp)
    quarter = (0.0, 0.0, 0.7071068, 0.7071068)  # a quarter turn about the up axis, like a part on a side
    view = pv.view(rocket(
        CraftPart("tank"),
        CraftPart("tank", pos=(0.0, 2.0, 0.0), parent=0, attach="stack", parent_node="top", child_node="bottom"),
        CraftPart("tank", pos=(3.0, 0.0, 0.0), rot=quarter, parent=0, attach="surface"),
    ))
    assert view["triangles"] == 6
    # Each tank is 1 wide and 2 tall about its place; the turned one is 2 wide and 1 tall.
    assert view["bounds"]["min"] == pytest.approx([-0.5, -1.0, 0.0])
    assert view["bounds"]["max"] == pytest.approx([4.0, 3.0, 0.0])


def test_what_the_game_would_not_show_is_left_out(ksp: Path) -> None:
    pv = previewer(ksp)
    header, _ = unpack(pv.model(pv.view(rocket(CraftPart("pod")))["parts"][0]["models"][0]))
    # The stowed canopy, the shroud with nothing below the pod, the variant's switched-off object
    # and the editor-only icon are not drawn; the effect mesh is not the part.
    assert header["triangles"] == 7
    assert len(header["draws"]) == 3


def test_an_engine_shroud_is_drawn_once_something_is_stacked_below_it(ksp: Path) -> None:
    pv = previewer(ksp)
    below = CraftPart("tank", pos=(0.0, -2.0, 0.0), parent=0, attach="stack", parent_node="bottom", child_node="top")
    view = pv.view(rocket(CraftPart("pod"), below))
    header, _ = unpack(pv.model(view["parts"][0]["models"][0]))
    assert header["triangles"] == 10  # the shroud's three triangles are back
    # The two pods are one model each: the one with a part below it is not the one without.
    assert view["parts"][0]["models"] != pv.view(rocket(CraftPart("pod")))["parts"][0]["models"]


# ---- One packed model -------------------------------------------------------------------------


def test_a_packed_model_holds_its_geometry_in_the_parts_own_space(ksp: Path) -> None:
    pv = previewer(ksp)
    model_id = pv.view(rocket(CraftPart("tank")))["parts"][0]["models"][0]
    data = pv.model(model_id)
    header, base = unpack(data)

    assert header["triangles"] == 2
    assert header["bounds"] == {"min": [-0.5, -1.0, 0.0], "max": [0.5, 1.0, 0.0]}
    (mesh_info,) = header["meshes"]
    assert mesh_info["count"] == 4
    assert floats(data, base, mesh_info["positions"], 12) == pytest.approx(
        [-0.5, -1, 0, 0.5, -1, 0, 0.5, 1, 0, -0.5, 1, 0])
    assert floats(data, base, mesh_info["normals"], 12) == pytest.approx([0, 0, 1] * 4)
    assert floats(data, base, mesh_info["uvs"], 8) == pytest.approx([0, 0, 1, 0, 1, 1, 0, 1])
    ((offset, count),) = mesh_info["groups"]
    assert struct.unpack_from(f"<{count}i", data, base + offset) == (0, 1, 2, 0, 2, 3)
    (draw,) = header["draws"]
    assert draw["mesh"] == 0 and draw["group"] == 0
    assert draw["matrix"] == [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0]
    assert draw["material"]["shader"] == "KSP/Diffuse" and draw["material"]["texture"] == 0
    assert draw["material"]["cutout"] is False and draw["material"]["blend"] is False
    assert base % 4 == 0 and len(data) % 4 == 0


def test_the_page_is_told_how_each_material_treats_transparency(ksp: Path) -> None:
    pv = previewer(ksp)
    model_id = pv.view(rocket(CraftPart("pod")))["parts"][0]["models"][0]
    header, _ = unpack(pv.model(model_id))
    assert [(d["material"]["shader"], d["material"]["cutout"], d["material"]["blend"]) for d in header["draws"]] == [
        ("KSP/Diffuse", False, False),
        ("KSP/Alpha/Translucent", False, True),
        ("KSP/Alpha/Cutoff", True, False),
    ]


def test_a_triangle_that_names_a_vertex_the_mesh_lacks_is_left_out(ksp: Path) -> None:
    (ksp / "GameData" / "Squad" / "Parts" / "model.mu").write_bytes(model(node(
        "tank", children=[node("body", materials=(0, 0), mesh=mesh(
            [0, 0, 0, 1, 0, 0, 0, 1, 0], groups=([0, 1, 2], [0, 1, 9], [0, 1, 2, 2, 1, -1])))],
        entries=_materials(("hull", "KSP/Diffuse", None)), end=False)))
    pv = previewer(ksp)
    data = pv.model(pv.view(rocket(CraftPart("tank")))["parts"][0]["models"][0])
    header, base = unpack(data)
    assert header["triangles"] == 2  # the two good triangles of the third group; the bad ones are gone
    mesh_info = header["meshes"][0]
    assert [count for _, count in mesh_info["groups"]] == [3, 0, 3]
    assert struct.unpack_from("<3i", data, base + mesh_info["groups"][2][0]) == (0, 1, 2)


# ---- Textures ---------------------------------------------------------------------------------


def test_a_texture_is_served_as_the_file_it_is(ksp: Path) -> None:
    pv = previewer(ksp)
    (texture_id,) = _texture_ids(pv)
    assert pv.texture(texture_id) == (b"DDS tank texture", "application/octet-stream")


def _texture_ids(pv: preview.Preview) -> list[int]:
    header, _ = unpack(pv.model(pv.view(rocket(CraftPart("tank")))["parts"][0]["models"][0]))
    return sorted({d["material"]["texture"] for d in header["draws"]})


def test_a_tga_texture_is_served_as_a_png_with_its_top_row_first(ksp: Path) -> None:
    parts_dir = ksp / "GameData" / "Squad" / "Parts"
    # An uncompressed 2x2 TGA stored bottom-up (bit 5 of the flags clear), in BGRA order:
    # bottom row red then green, top row blue then white.
    pixels = bytes([0, 0, 255, 255, 0, 255, 0, 255, 255, 0, 0, 255, 255, 255, 255, 255])
    header = struct.pack("<BBBHHBHHHHBB", 0, 0, 2, 0, 0, 0, 0, 0, 2, 2, 32, 8)
    (parts_dir / "tank.dds").unlink()
    (parts_dir / "tank.tga").write_bytes(header + pixels)
    pv = previewer(ksp)
    (texture_id,) = _texture_ids(pv)
    data, kind = pv.texture(texture_id)
    assert kind == "image/png"
    assert data[:8] == b"\x89PNG\r\n\x1a\n"
    width, height, depth, colour = struct.unpack(">IIBB", data[16:26])
    assert (width, height, depth, colour) == (2, 2, 8, 6)  # 8 bits per channel, with alpha
    raw = zlib.decompress(b"".join(
        data[pos + 8:pos + 8 + struct.unpack(">I", data[pos:pos + 4])[0]]
        for pos in range(8, len(data)) if data[pos + 4:pos + 8] == b"IDAT"))
    assert [tuple(raw[y * 9 + 1 + x * 4:y * 9 + 5 + x * 4]) for y in range(2) for x in range(2)] == [
        (0, 0, 255, 255), (255, 255, 255, 255),  # the top row: blue, white
        (255, 0, 0, 255), (0, 255, 0, 255),      # the bottom row: red, green
    ]


def test_a_part_without_its_texture_is_still_drawn(ksp: Path) -> None:
    (ksp / "GameData" / "Squad" / "Parts" / "tank.dds").unlink()
    pv = previewer(ksp)
    view = pv.view(rocket(CraftPart("tank")))
    assert view["missing"] == [] and view["triangles"] == 2
    header, _ = unpack(pv.model(view["parts"][0]["models"][0]))
    assert header["draws"][0]["material"]["texture"] is None


# ---- What cannot be read ----------------------------------------------------------------------


def test_a_part_with_no_model_file_is_reported_not_guessed_at(ksp: Path) -> None:
    (ksp / "GameData" / "Squad" / "Parts" / "model.mu").unlink()
    pv = previewer(ksp)
    view = pv.view(rocket(CraftPart("tank"), CraftPart("pod", pos=(0.0, 2.0, 0.0), parent=0)))
    assert view["missing"] == ["tank"] and view["parts"][0]["models"] == []
    assert view["parts"][1]["models"]  # the pod is unaffected
    assert view["triangles"] == 7


def _write_log(ksp: Path, *loaded: str, tank: str = "Squad/Parts/tank/tank") -> None:
    """A KSP.log that compiled the tank and the pod and loaded the models named (GameData paths)."""
    (ksp / "KSP.log").write_text(
        "".join(f"Load(Model): {model}\n" for model in loaded)
        + f"PartLoader: Compiling Part '{tank}'\nPartLoader: Compiling Part 'Squad/Parts/pod/pod/pod'\n",
        encoding="utf-8")


def _tank_out_of_the_log(ksp: Path) -> Path:
    """Moves the tank into a folder of its own and writes a log that compiles both parts but never
    loaded the tank's model. Returns the tank's folder."""
    parts_dir = _parts_dir(ksp)
    (parts_dir / "tank.cfg").unlink()
    (parts_dir / "tank").mkdir()
    (parts_dir / "tank" / "tank.cfg").write_text(
        _part_config("tank", "\tMODEL\n\t{\n\t\tmodel = Squad/Parts/tank/model\n\t}\n"), encoding="utf-8")
    (parts_dir / "model.mu").rename(parts_dir / "tank" / "model.mu")
    _write_log(ksp, "Squad/Parts/pod/capsule", tank="Squad/Parts/tank/tank/tank")
    return parts_dir / "tank"


def test_a_model_the_log_does_not_list_is_not_used_even_when_the_file_is_there(ksp: Path) -> None:
    _tank_out_of_the_log(ksp)
    catalogue = parts.load(ksp)
    assert "tank" in catalogue  # the part is compiled; only its model was never loaded
    pv = preview.Preview(ksp, catalogue)
    view = pv.view(rocket(CraftPart("tank"), CraftPart("pod", pos=(0.0, 2.0, 0.0), parent=0)))
    assert view["missing"] == ["tank"] and view["parts"][0]["models"] == []
    assert view["triangles"] == 7  # the pod, which the log does list


def test_a_model_the_log_does_not_list_is_never_asked_for(ksp: Path) -> None:
    _tank_out_of_the_log(ksp).joinpath("model.mu").unlink()
    pv = previewer(ksp)
    craft = rocket(CraftPart("tank"))
    assert pv.wanted(craft) == {"models": [], "textures": []}
    pv.supply("GameData/Squad/Parts/tank/model.mu", _tank_model())
    assert pv.view(craft)["missing"] == ["tank"]  # handed over or not, the game never loaded it


def test_a_model_file_that_is_not_a_model_leaves_its_part_out(ksp: Path) -> None:
    (ksp / "GameData" / "Squad" / "Parts" / "model.mu").write_bytes(b"this is not a model")
    pv = previewer(ksp)
    assert pv.view(rocket(CraftPart("tank")))["missing"] == ["tank"]


def test_a_part_with_no_model_to_name_is_reported(ksp: Path) -> None:
    # In a folder of its own, with no model file of any of the names the game falls back to.
    own = ksp / "GameData" / "Squad" / "Parts" / "ball"
    own.mkdir()
    (own / "ball.cfg").write_text(_part_config("ball"), encoding="utf-8")
    pv = previewer(ksp)
    view = pv.view(rocket(CraftPart("ball")))
    assert view["missing"] == ["ball"] and view["triangles"] == 0 and view["bounds"] is None


def test_there_is_no_model_or_texture_with_an_id_that_was_never_handed_out(ksp: Path) -> None:
    pv = previewer(ksp)
    pv.view(rocket(CraftPart("tank")))
    with pytest.raises(preview.PreviewError, match="there is no model 1"):
        pv.model(1)
    with pytest.raises(preview.PreviewError, match="there is no texture 1"):
        pv.texture(1)


# ---- Which model a part is drawn from -------------------------------------------------------


def test_a_part_is_drawn_from_a_model_named_like_the_part_when_its_mesh_line_is_not_there(ksp: Path) -> None:
    (ksp / "GameData" / "Squad" / "Parts" / "pod" / "capsule.mu").rename(
        ksp / "GameData" / "Squad" / "Parts" / "pod" / "pod.mu")
    pv = previewer(ksp)
    view = pv.view(rocket(CraftPart("pod")))
    assert view["missing"] == [] and view["triangles"] == 7


def test_a_part_is_drawn_from_the_only_model_the_log_loaded_from_its_folder(ksp: Path) -> None:
    # As the stock intake does: the mesh line names a model the game never loaded, and the log
    # shows one other model from that folder.
    (ksp / "GameData" / "Squad" / "Parts" / "pod" / "capsule.mu").rename(
        ksp / "GameData" / "Squad" / "Parts" / "pod" / "intake.mu")
    _write_log(ksp, "Squad/Parts/model", "Squad/Parts/pod/intake")
    pv = previewer(ksp)
    view = pv.view(rocket(CraftPart("pod")))
    assert view["missing"] == [] and view["triangles"] == 7


# ---- Files the page hands over ----------------------------------------------------------------


def test_wanted_names_the_model_files_a_craft_needs_that_are_not_there(ksp: Path) -> None:
    parts_dir = _parts_dir(ksp)
    (parts_dir / "model.mu").unlink()
    (parts_dir / "pod" / "capsule.mu").unlink()
    pv = previewer(ksp)
    craft = rocket(
        CraftPart("tank"),
        CraftPart("pod", pos=(0.0, 2.0, 0.0), parent=0, attach="stack", parent_node="top", child_node="bottom"),
        CraftPart("tank", pos=(0.0, 4.0, 0.0), parent=1, attach="stack", parent_node="top", child_node="bottom"),
        CraftPart("pod", pos=(0.0, 6.0, 0.0), parent=2, attach="stack", parent_node="top", child_node="bottom"),
    )
    # Each file once, in the order the parts need them; no texture, for no model can be read yet.
    assert pv.wanted(craft) == {
        "models": ["GameData/Squad/Parts/model.mu", "GameData/Squad/Parts/pod/capsule.mu"], "textures": []}
    assert pv.view(craft)["missing"] == ["tank", "pod"]


def test_a_model_the_page_hands_over_is_drawn_and_no_longer_asked_for(ksp: Path) -> None:
    parts_dir = _parts_dir(ksp)
    data = (parts_dir / "model.mu").read_bytes()
    (parts_dir / "model.mu").unlink()
    pv = previewer(ksp)
    craft = rocket(CraftPart("tank"))
    assert pv.view(craft)["missing"] == ["tank"]
    assert pv.supply("GameData/Squad/Parts/model.mu", data) is True
    assert not (parts_dir / "model.mu").exists()  # kept in memory, never written to the KSP folder
    view = pv.view(craft)
    assert view["missing"] == [] and view["triangles"] == 2
    assert pv.wanted(craft)["models"] == []


def test_a_texture_the_page_hands_over_is_drawn_and_no_longer_asked_for(ksp: Path) -> None:
    parts_dir = _parts_dir(ksp)
    (parts_dir / "tank.dds").unlink()
    pv = previewer(ksp)
    craft = rocket(CraftPart("tank"))
    assert pv.wanted(craft) == {
        "models": [],
        "textures": [f"GameData/Squad/Parts/tank{suffix}" for suffix in (".dds", ".png", ".tga", ".jpg", ".jpeg")]}
    assert pv.supply("GameData/Squad/Parts/tank.png", b"PNG from the page") is True
    assert not (parts_dir / "tank.png").exists()
    assert "GameData/Squad/Parts/tank.png" not in pv.wanted(craft)["textures"]
    header, _ = unpack(pv.model(pv.view(craft)["parts"][0]["models"][0]))
    (texture_id,) = {d["material"]["texture"] for d in header["draws"]}
    assert pv.texture(texture_id) == (b"PNG from the page", "image/png")


def test_ids_from_an_earlier_view_are_gone_once_a_file_changes(ksp: Path) -> None:
    pv = previewer(ksp)
    (model_id,) = pv.view(rocket(CraftPart("tank")))["parts"][0]["models"]
    assert pv.model(model_id)[:4] == b"CWM1"
    assert pv.supply("GameData/Squad/Parts/model.mu", _pod_model()) is True
    with pytest.raises(preview.PreviewError, match=f"there is no model {model_id}"):
        pv.model(model_id)
    # The page must ask for the craft again; the file it handed over is what is drawn from now on.
    # The pod's model is in the tank's place. The tank's config hides nothing, so every object of
    # that model is drawn but its editor icon and its effect mesh.
    view = pv.view(rocket(CraftPart("tank")))
    assert view["triangles"] == 5 + 1 + 1 + 2 + 3 + 4  # body, glass, screen, canopy, shroud, switched-off variant
    (new_id,) = view["parts"][0]["models"]
    assert pv.supply("GameData/Squad/Parts/model.mu", _pod_model()) is False  # the same bytes: nothing changed
    assert pv.model(new_id)[:4] == b"CWM1"


@pytest.mark.parametrize("path", [
    "gamedata/Squad/model.mu",                # the first segment must be exactly GameData
    "Squad/Parts/model.mu",                   # not under GameData at all
    "/GameData/Squad/model.mu",               # an empty segment
    "GameData/Squad//model.mu",
    "GameData/Squad/./model.mu",
    "GameData/Squad/../model.mu",
    "GameData\\Squad\\model.mu",              # a backslash is not a separator
    "GameData/Squad/model.cfg",               # not a model or texture
    "GameData/Squad/model",
    "GameData/Squad/model.mbm",
    "",
])
def test_supply_refuses_a_path_that_is_not_a_model_or_texture_under_gamedata(ksp: Path, path: str) -> None:
    pv = previewer(ksp)
    with pytest.raises(preview.PreviewError, match="not a model or texture file under GameData"):
        pv.supply(path, b"data")
    assert pv.wanted(rocket(CraftPart("tank"))) == {"models": [], "textures": []}


def test_supply_refuses_what_is_not_bytes_and_what_is_not_text(ksp: Path) -> None:
    pv = previewer(ksp)
    with pytest.raises(preview.PreviewError, match="must be text"):
        pv.supply(b"GameData/Squad/model.mu", b"data")  # type: ignore[arg-type]
    with pytest.raises(preview.PreviewError, match="was not supplied as bytes"):
        pv.supply("GameData/Squad/model.mu", "data")  # type: ignore[arg-type]


def test_supply_takes_any_of_the_texture_formats_the_game_reads(ksp: Path) -> None:
    pv = previewer(ksp)
    for name in ("a.dds", "b.png", "c.tga", "d.jpg", "e.jpeg", "f.DDS", "g.Mu"):
        assert pv.supply(f"GameData/Squad/{name}", b"data") is True


def test_a_supplied_file_is_matched_without_regard_to_case(ksp: Path) -> None:
    # A KSP folder on Windows does not tell its files apart by case.
    parts_dir = _parts_dir(ksp)
    data = (parts_dir / "model.mu").read_bytes()
    (parts_dir / "model.mu").unlink()
    pv = previewer(ksp)
    craft = rocket(CraftPart("tank"))
    assert pv.view(craft)["missing"] == ["tank"]
    pv.supply("GameData/squad/parts/MODEL.MU", data)
    assert pv.view(craft)["missing"] == []


def test_supply_refuses_a_file_larger_than_one_file_may_be(ksp: Path) -> None:
    pv = previewer(ksp)
    too_big = b"\x00" * (preview.MAX_FILE_BYTES + 1)
    with pytest.raises(preview.PreviewError, match=f"is {len(too_big)} bytes; at most {preview.MAX_FILE_BYTES} are taken"):
        pv.supply("GameData/Squad/huge.mu", too_big)
    assert pv.supply("GameData/Squad/huge.mu", too_big[:-1]) is True  # exactly at the limit


def test_supply_refuses_files_that_would_fill_the_memory_it_may_use(
    ksp: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The real limit is half a gigabyte; the limit's logic is checked with a small one.
    monkeypatch.setattr(preview, "MAX_FILE_BYTES", 100)
    monkeypatch.setattr(preview, "MAX_TOTAL_BYTES", 250)
    pv = previewer(ksp)
    assert pv.supply("GameData/Squad/one0.mu", b"\x00" * 60) is True
    assert pv.supply("GameData/Squad/one1.mu", b"\x00" * 100) is True
    assert pv.supply("GameData/Squad/one2.mu", b"\x00" * 90) is True  # 250 bytes: the limit itself
    with pytest.raises(preview.PreviewError, match="would bring the supplied files to 251 bytes; at most 250 are kept"):
        pv.supply("GameData/Squad/one_more.mu", b"\x00")
    # A file that replaces another frees the old one: 60 bytes out and 100 in would be 290.
    with pytest.raises(preview.PreviewError, match="would bring the supplied files to 290 bytes"):
        pv.supply("GameData/Squad/one0.mu", b"\x01" * 100)
    assert pv.supply("GameData/Squad/one0.mu", b"\x01" * 60) is True  # as big as the file it replaces
    assert pv.supply("GameData/Squad/one0.mu", b"\x01" * 60) is False  # the same bytes again: nothing changed


# ---- The page's endpoints ---------------------------------------------------------------------

_CHUTE_PARTS = ("pod", "chute", "shield", "panel", "antenna", "engine1", "tank1")  # what the CHUTE design uses


@pytest.fixture()
def game_ksp(tmp_path: Path) -> Path:
    """A KSP folder holding the synthetic install's parts (see ``conftest``), a model for each part
    the CHUTE design uses, one texture, and the log the game would write for them."""
    folder = tmp_path / "KSP"
    squad = folder / "GameData" / "Squad"
    (squad / "Parts").mkdir(parents=True)
    for name, text in _PARTS.items():
        (squad / "Parts" / f"{name}.cfg").write_text(text, encoding="utf-8")
    (squad / "Resources.cfg").write_text(RESOURCES, encoding="utf-8")
    for name in _CHUTE_PARTS:
        (squad / "Parts" / f"{name}.mu").write_bytes(_tank_model())
    (squad / "Parts" / "tank.dds").write_bytes(b"DDS texture")
    (folder / "KSP.log").write_text(
        "".join(f"Load(Model): Squad/Parts/{name}\n" for name in _CHUTE_PARTS)
        + "".join(f"PartLoader: Compiling Part 'Squad/Parts/{name}/{name}'\n" for name in _PARTS),
        encoding="utf-8")
    return folder


@pytest.fixture()
def serve() -> Iterator[Callable[[web.App], str]]:
    """``serve(app)`` starts the app on a free local port and returns its address."""
    servers: list[ThreadingHTTPServer] = []

    def start(app: web.App) -> str:
        httpd = ThreadingHTTPServer(("127.0.0.1", 0), type("_H", (web._Handler,), {"app": app}))
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
        servers.append(httpd)
        return f"http://127.0.0.1:{httpd.server_address[1]}"

    yield start
    for httpd in servers:
        httpd.shutdown()
        httpd.server_close()


def _get(url: str) -> tuple[int, bytes, str]:
    """What a GET answers: its status, its body and its content type."""
    try:
        with urllib.request.urlopen(url) as response:
            return response.status, response.read(), response.headers.get("content-type", "")
    except urllib.error.HTTPError as error:
        return error.code, error.read(), error.headers.get("content-type", "")


def _post(url: str, body: Any) -> tuple[int, dict[str, Any]]:
    request = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"content-type": "application/json"})
    try:
        with urllib.request.urlopen(request) as response:
            return response.status, json.loads(response.read())
    except urllib.error.HTTPError as error:
        return error.code, json.loads(error.read())


def _app(folder: Path, tmp_path: Path) -> web.App:
    """An app that reads its parts from ``folder`` and whose LLM scripts the CHUTE design."""
    return web.App(web.Paths(folder, tmp_path / "out", folder), client=Scripted(plan_for(CHUTE)), model_list=lambda: [])


def _design(base: str) -> dict[str, Any]:
    """Generate the CHUTE design through the page's own actions and return the finished job."""
    assert _post(base + "/api/generate", {"mission": "lko_chute", "crew": 1}) == (200, {"started": True})
    deadline = time.monotonic() + 10
    while True:
        job = json.loads(_get(base + "/api/job")[1])
        if job["state"] != "running" or time.monotonic() > deadline:
            break
        time.sleep(0.02)
    assert job["state"] == "done", job
    return job


def test_the_page_gets_the_craft_its_models_and_its_textures(
    game_ksp: Path, tmp_path: Path, serve: Callable[[web.App], str]
) -> None:
    base = serve(_app(game_ksp, tmp_path))
    assert _get(base + "/api/craft")[:2] == (400, b'{"error": "generate a craft first"}')

    job = _design(base)
    status, body, kind = _get(base + "/api/craft")
    view = json.loads(body)
    assert status == 200 and kind.startswith("application/json")
    assert view["name"] == job["result"]["name"] == "Test Rocket"
    assert view["craft_path"] == job["result"]["craft_path"]
    assert [p["name"] for p in view["parts"]].count("tank1") == 3
    assert len(view["parts"]) == job["result"]["parts"]
    assert view["missing"] == []
    assert view["triangles"] == 2 * len(view["parts"])  # every model is one quad
    assert len({model for p in view["parts"] for model in p["models"]}) == len(_CHUTE_PARTS)  # one per kind of part

    serial = view["serial"]
    (model_id,) = view["parts"][0]["models"]
    status, data, kind = _get(f"{base}/api/craft/model?serial={serial}&id={model_id}")
    assert (status, kind, data[:4]) == (200, "application/octet-stream", b"CWM1")
    header, _ = unpack(data)
    assert header["triangles"] == 2

    (texture_id,) = {d["material"]["texture"] for d in header["draws"]}
    assert _get(f"{base}/api/craft/texture?serial={serial}&id={texture_id}") == (
        200, b"DDS texture", "application/octet-stream")


def test_the_page_is_told_what_it_asked_for_wrong(
    game_ksp: Path, tmp_path: Path, serve: Callable[[web.App], str]
) -> None:
    base = serve(_app(game_ksp, tmp_path))
    _design(base)
    view = json.loads(_get(base + "/api/craft")[1])
    serial, (model_id,) = view["serial"], view["parts"][0]["models"]
    for path, error in [
        (f"/api/craft/model?serial={serial + 1}&id={model_id}", "the craft's models are no longer loaded; ask for the craft again"),
        (f"/api/craft/model?serial={serial}&id=99", "there is no model 99"),
        (f"/api/craft/model?serial={serial}", "the request has no id"),
        (f"/api/craft/model?id={model_id}", "the request has no serial"),
        (f"/api/craft/model?serial={serial}&id=1.5", "the model id must be a whole number, not '1.5'"),
        (f"/api/craft/texture?serial={serial}&id=99", "there is no texture 99"),
        (f"/api/craft/texture?serial={serial}&id=abc", "the texture id must be a whole number, not 'abc'"),
    ]:
        status, body, kind = _get(base + path)
        assert (status, kind, json.loads(body)) == (400, "application/json; charset=utf-8", {"error": error}), path


def test_a_craft_whose_parts_have_no_model_files_is_listed_as_missing(
    install: Callable[[], Path], tmp_path: Path, serve: Callable[[web.App], str]
) -> None:
    # The synthetic install is a copy of a game's configs: it has the parts but none of the models.
    base = serve(_app(install(), tmp_path))
    _design(base)
    status, body, _ = _get(base + "/api/craft")
    view = json.loads(body)
    assert status == 200
    assert view["triangles"] == 0 and view["bounds"] is None
    assert set(view["missing"]) == set(_CHUTE_PARTS)  # each kind of part once
    assert all(p["models"] == [] for p in view["parts"])


def _upload(url: str, data: bytes) -> tuple[int, dict[str, Any]]:
    """What POST ``url`` with raw ``data`` answers."""
    request = urllib.request.Request(url, data=data, headers={"content-type": "application/octet-stream"})
    try:
        with urllib.request.urlopen(request) as response:
            return response.status, json.loads(response.read())
    except urllib.error.HTTPError as error:
        return error.code, json.loads(error.read())


def test_the_page_hands_over_the_files_the_server_cannot_read(
    install: Callable[[], Path], tmp_path: Path, serve: Callable[[web.App], str]
) -> None:
    # The copied install has the configs and no models: what the container can see of a KSP folder.
    base = serve(_app(install(), tmp_path))
    _design(base)
    view = json.loads(_get(base + "/api/craft")[1])
    # In the order the craft's parts come: pod, chute, shield, the panels and the antenna, then
    # the tanks and the engine under them.
    assert view["wanted"] == {
        "models": [f"GameData/Squad/Parts/{name}.mu"
                   for name in ("pod", "chute", "shield", "panel", "antenna", "tank1", "engine1")],
        "textures": []}
    old_serial = view["serial"]

    model = _tank_model(texture="tank.png")
    assert _upload(f"{base}/api/craft/file?path=GameData/Squad/Parts/pod.mu", model) == (200, {"stored": True})
    # The same bytes under another name is another file: each part has a model of its own.
    assert _upload(f"{base}/api/craft/file?path=GameData/Squad/Parts/chute.mu", model) == (200, {"stored": True})
    assert _upload(f"{base}/api/craft/file?path=GameData/Squad/Parts/tank.png", b"PNG bytes") == (200, {"stored": True})

    view = json.loads(_get(base + "/api/craft")[1])
    assert view["serial"] != old_serial  # the ids of the earlier view name nothing now
    assert set(view["missing"]) == {"shield", "panel", "antenna", "tank1", "engine1"}  # the two parts handed over are drawn
    assert view["wanted"]["models"] == [f"GameData/Squad/Parts/{name}.mu"
                                        for name in ("shield", "panel", "antenna", "tank1", "engine1")]
    for name in ("pod", "chute"):
        (model_id,) = next(p for p in view["parts"] if p["name"] == name)["models"]
        status, data, _ = _get(f"{base}/api/craft/model?serial={view['serial']}&id={model_id}")
        assert (status, data[:4]) == (200, b"CWM1")
        header, _ = unpack(data)
        (texture_id,) = {d["material"]["texture"] for d in header["draws"]}
        assert _get(f"{base}/api/craft/texture?serial={view['serial']}&id={texture_id}") == (200, b"PNG bytes", "image/png")
    assert not (install() / "GameData" / "Squad" / "Parts" / "pod.mu").exists()  # nothing was written to the KSP folder


def test_the_page_is_told_what_it_handed_over_wrong(
    install: Callable[[], Path], tmp_path: Path, serve: Callable[[web.App], str]
) -> None:
    base = serve(_app(install(), tmp_path))
    _design(base)
    for query, data, error in [
        ("path=GameData/Squad/Parts/pod.cfg", b"x", "'GameData/Squad/Parts/pod.cfg' is not a model or texture file under GameData"),
        ("path=Squad/Parts/pod.mu", b"x", "'Squad/Parts/pod.mu' is not a model or texture file under GameData"),
        ("", b"x", "the request has no path"),
    ]:
        assert _upload(f"{base}/api/craft/file?{query}", data) == (400, {"error": error}), query
    assert _get(base + "/api/craft")[:1] == (200,)  # nothing was stored
    assert _upload(f"{base}/api/craft/file?path=GameData/Squad/Parts/pod.mu", _tank_model()) == (200, {"stored": True})


def test_a_file_larger_than_one_file_may_be_is_refused_without_being_read(
    install: Callable[[], Path], tmp_path: Path, serve: Callable[[web.App], str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(preview, "MAX_FILE_BYTES", 1000)
    base = serve(_app(install(), tmp_path))
    _design(base)
    assert _upload(f"{base}/api/craft/file?path=GameData/Squad/Parts/pod.mu", b"x" * 1000) == (200, {"stored": True})
    assert _upload(f"{base}/api/craft/file?path=GameData/Squad/Parts/chute.mu", b"x" * 1001) == (
        400, {"error": "the file is 1001 bytes; at most 1000 are taken"})
    assert "GameData/Squad/Parts/chute.mu" in json.loads(_get(base + "/api/craft")[1])["wanted"]["models"]


def test_files_can_only_be_handed_over_once_there_is_a_craft(
    install: Callable[[], Path], tmp_path: Path, serve: Callable[[web.App], str]
) -> None:
    base = serve(_app(install(), tmp_path))
    assert _upload(f"{base}/api/craft/file?path=GameData/Squad/Parts/pod.mu", _tank_model()) == (
        400, {"error": "generate a craft first"})
