"""The game's ``.mu`` model reader: what it reads out of a file, and what it refuses."""

from __future__ import annotations

import struct

import pytest

from craftwright.models import ModelError, read_mu


# ---- Writing model files, the way the game does -----------------------------------------------


def _s(text: str) -> bytes:
    raw = text.encode()
    assert len(raw) < 128
    return bytes([len(raw)]) + raw


def _f(*values: float) -> bytes:
    return struct.pack(f"<{len(values)}f", *values)


def _i(*values: int) -> bytes:
    return struct.pack(f"<{len(values)}i", *values)


def mesh(positions, *, uvs=None, normals=None, groups=(), weights=None, bones=0, poses=None, colors=None) -> bytes:
    """One mesh entry: ``positions`` are xyz per vertex, ``groups`` the vertex indices per submesh."""
    count = len(positions) // 3
    out = _i(13, count, len(groups)) + _i(14) + _f(*positions)
    if uvs is not None:
        out += _i(15) + _f(*uvs)
    if normals is not None:
        out += _i(17) + _f(*normals)
    for group in groups:
        out += _i(19, len(group)) + _i(*group)
    if weights is not None:
        out += _i(20) + weights
    if bones:
        out += _i(21, bones) + (bytes(64 * bones) if poses is None else poses)
    if colors is not None:
        out += _i(32) + colors
    return out + _i(22)


def node(name, *, pos=(0.0, 0.0, 0.0), rot=(0.0, 0.0, 0.0, 1.0), scale=(1.0, 1.0, 1.0), mesh=None,
         materials=(), tag="", children=(), entries=b"", version=4, end=True) -> bytes:
    """One object: its transform, then the entries it holds, then its children, then its end marker.

    The root object is the exception: the file ends with it and it has no end marker, which is
    what ``end=False`` writes.
    """
    out = _s(name) + _f(*pos) + _f(*rot) + _f(*scale) + (_f(1.0) if version < 3 else b"")
    if mesh is not None:
        out += _i(7) + mesh
    if materials:
        out += _i(8) + (b"\x01\x01" if version > 0 else b"") + _i(len(materials), *materials)
    if tag:
        out += _i(24) + _s(tag) + _i(0)
    out += entries + b"".join(_i(0) + child for child in children)
    return out + (_i(1) if end else b"")


def material(name: str, shader: str, props) -> bytes:
    """A version 4 material: ``props`` are (name, kind, bytes)."""
    return _s(name) + _s(shader) + _i(len(props)) + b"".join(_s(n) + _i(kind) + data for n, kind, data in props)


def textures(*paths: str) -> bytes:
    return _i(12, len(paths)) + b"".join(_s(p) + _i(0) for p in paths)


def model(root: bytes, version: int = 4) -> bytes:
    """A whole ``.mu`` file whose root object is ``root`` (written with ``end=False``)."""
    return _i(76543, version) + _s("model") + root


# ---- Reading ----------------------------------------------------------------------------------


def test_a_model_reads_back_what_was_written() -> None:
    triangle = mesh([0, 0, 0, 1, 0, 0, 0, 1, 0], uvs=[0, 0, 1, 0, 0, 1], normals=[0, 0, 1] * 3,
                    groups=([0, 1, 2], [0, 2, 1]))
    mats = _i(10, 2) + material("hull", "KSP/Diffuse", [
        ("_Color", 0, _f(0.2, 0.4, 0.6, 1)),
        ("_MainTex", 4, _i(1) + _f(2, 2, 0.5, 0.25)),
        ("_Shininess", 2, _f(0.3)),
        ("_NormalMap", 4, _i(0) + _f(1, 1, 0, 0)),
    ]) + material("glass", "KSP/Alpha/Translucent", [])
    hull = node("hull", pos=(0, 2, 0), rot=(0, 0, 0.7071068, 0.7071068), mesh=triangle, materials=(0, 1),
                tag="Icon_Only")
    root = node("root", children=[hull, node("empty")], entries=mats + textures("Parts/hull.dds", "Parts/glass.png"),
                end=False)

    m = read_mu(model(root))
    assert (m.name, m.version) == ("model", 4)
    assert [c.name for c in m.root.children] == ["hull", "empty"]
    assert m.root.children[1].mesh is None and m.root.children[1].materials == ()
    read = m.root.children[0]
    assert (read.position, read.tag) == ((0.0, 2.0, 0.0), "Icon_Only")
    assert read.rotation == pytest.approx((0.0, 0.0, 0.7071068, 0.7071068)) and read.scale == (1.0, 1.0, 1.0)
    assert read.materials == (0, 1)
    assert read.mesh is not None and read.mesh.vertex_count == 3
    assert list(read.mesh.positions) == pytest.approx([0, 0, 0, 1, 0, 0, 0, 1, 0])
    assert list(read.mesh.uvs) == pytest.approx([0, 0, 1, 0, 0, 1])
    assert list(read.mesh.normals) == pytest.approx([0, 0, 1] * 3)
    assert [list(g) for g in read.mesh.groups] == [[0, 1, 2], [0, 2, 1]]
    assert m.textures == ["Parts/hull.dds", "Parts/glass.png"]
    assert [(x.name, x.shader) for x in m.materials] == [("hull", "KSP/Diffuse"), ("glass", "KSP/Alpha/Translucent")]
    assert m.materials[0].color == pytest.approx((0.2, 0.4, 0.6, 1.0))
    assert m.materials[0].texture == 1  # the main texture, not the normal map
    assert m.materials[0].uv_scale == pytest.approx((2.0, 2.0)) and m.materials[0].uv_offset == pytest.approx((0.5, 0.25))
    assert m.materials[1].color == (1.0, 1.0, 1.0, 1.0) and m.materials[1].texture is None


def test_a_skinned_mesh_keeps_its_bones_weights_and_bind_poses() -> None:
    weights = struct.pack("<4i4f", 1, 0, 0, 0, 0.75, 0.25, 0.0, 0.0) + struct.pack("<4i4f", 0, 0, 0, 0, 1.0, 0.0, 0.0, 0.0)
    poses = bytes(range(64)) + bytes(range(64, 128))
    body = mesh([0, 0, 0, 1, 0, 0], groups=([0, 1, 0],), weights=weights, bones=2, poses=poses)
    skin = _i(9, 1, 0) + _f(0, 0, 0, 1, 1, 1) + _i(0) + b"\x00" + _i(2) + _s("hip") + _s("knee") + body
    m = read_mu(model(node("root", children=[node("body", entries=skin)], end=False)))

    body_node = m.root.children[0]
    assert body_node.skinned is True and body_node.bones == ("hip", "knee")
    assert body_node.mesh is not None and body_node.mesh.weights == weights and body_node.mesh.poses == poses
    assert [list(g) for g in body_node.mesh.groups] == [[0, 1, 0]]


def test_a_collider_is_read_past_and_draws_nothing() -> None:
    box = _i(6) + _f(1, 1, 1, 0, 0, 0)  # size, centre; the trigger flag belongs to the version 2 collider
    m = read_mu(model(node("root", children=[node("solid", entries=box)], end=False)))
    assert m.root.children[0].mesh is None and m.root.children[0].materials == ()


# ---- Refusing ---------------------------------------------------------------------------------


def test_a_file_that_is_not_a_model_is_refused() -> None:
    with pytest.raises(ModelError, match="not a KSP model file"):
        read_mu(_i(1234, 4) + _s("model"))


def test_a_version_the_reader_does_not_know_is_refused() -> None:
    with pytest.raises(ModelError, match="version 6"):
        read_mu(model(node("root", end=False), version=6))


def test_an_unknown_entry_stops_the_reader_where_it_is() -> None:
    with pytest.raises(ModelError, match="unknown entry 99 .* in 'root'"):
        read_mu(model(node("root", entries=_i(99), end=False)))


def test_a_file_that_stops_inside_a_field_is_refused() -> None:
    with pytest.raises(ModelError, match="the file ends inside a field at byte 19"):
        read_mu(model(node("root", end=False))[:20])


def test_a_file_that_ends_inside_a_child_is_refused() -> None:
    with pytest.raises(ModelError, match="the file ends inside 'hull', before its end marker"):
        read_mu(model(node("root", children=[node("hull")], end=False))[:-4])


def test_bytes_after_the_model_are_refused() -> None:
    # The root object has no end marker, so the reader can only tell it has reached the end of the
    # model by the file ending; anything after it is read as another entry of the root, and fails.
    with pytest.raises(ModelError):
        read_mu(model(node("root", end=False)) + b"\x00\x00\x00\x00")


def test_an_end_marker_with_no_object_to_end_is_refused() -> None:
    with pytest.raises(ModelError, match="has no object to end"):
        read_mu(model(node("root", entries=_i(1), end=False)))


def test_an_unknown_material_property_type_is_refused() -> None:
    bad = _i(10, 1) + material("m", "KSP/Diffuse", [("_Color", 7, _f(1, 1, 1, 1))])
    with pytest.raises(ModelError, match="unknown material property type 7"):
        read_mu(model(node("root", entries=bad, end=False)))


def test_an_unknown_shader_number_in_an_old_material_is_refused() -> None:
    bad = _i(10, 1) + _s("m") + _i(16)
    with pytest.raises(ModelError, match="unknown material shader type 16"):
        read_mu(model(node("root", entries=bad, end=False), version=3))


def test_a_model_that_nests_too_deep_is_refused() -> None:
    deep = node("leaf")
    for level in range(70):
        deep = node(f"n{level}", children=[deep])
    with pytest.raises(ModelError, match="nests deeper than 64"):
        read_mu(model(deep))


def test_a_material_written_before_version_4_reads_back() -> None:
    # Shader 2 is "KSP/Specular": a texture (index, coordinate scale, coordinate offset), then a
    # colour, then a number.
    old = _i(10, 1) + _s("hull") + _i(2) + _i(0) + _f(2, 2, 0.5, 0.25) + _f(0.1, 0.2, 0.3, 1.0) + _f(0.5)
    m = read_mu(model(node("root", entries=old + textures("hull.dds"), end=False), version=3))
    assert m.materials[0].name == "hull" and m.materials[0].shader == "KSP/Specular"
    assert m.materials[0].texture == 0
    assert m.materials[0].uv_scale == pytest.approx((2.0, 2.0)) and m.materials[0].uv_offset == pytest.approx((0.5, 0.25))
    assert m.materials[0].color == pytest.approx((0.1, 0.2, 0.3, 1.0))


@pytest.mark.parametrize("version", [0, 1, 2, 3, 4, 5])
def test_every_version_of_the_format_reads_to_the_end(version: int) -> None:
    # Versions 0 to 2 write a fourth scale number on every object and, in version 0, no shadow
    # flags on a renderer; before version 4 a material is a shader number and fixed fields.
    quad = mesh([0, 0, 0, 1, 0, 0, 0, 1, 0], groups=([0, 1, 2],))
    hull = (material("hull", "KSP/Diffuse", [("_MainTex", 4, _i(0) + _f(1, 1, 0, 0))]) if version >= 4
            else _s("hull") + _i(1) + _i(0) + _f(1, 1, 0, 0))  # shader 1 is "KSP/Diffuse": one texture
    body = node("body", mesh=quad, materials=(0,), version=version)
    root = node("root", scale=(1.0, 2.0, 3.0), children=[body], entries=_i(10, 1) + hull,
                version=version, end=False)
    m = read_mu(model(root, version=version))
    assert m.version == version and m.root.scale == (1.0, 2.0, 3.0)
    assert m.root.children[0].materials == (0,) and m.root.children[0].mesh.vertex_count == 3
    assert m.materials[0].shader == "KSP/Diffuse" and m.materials[0].texture == 0


def test_an_animation_is_read_past_and_the_model_still_ends_where_it_should() -> None:
    curve = _s("curve") + _s("path") + _i(8) + _i(0, 2) + bytes(40)  # two keys of 20 bytes
    clip = _s("clip") + bytes(24) + _i(1) + _i(1) + curve
    animation = _i(2, 1) + clip + _s("clip.anim") + b"\x00"
    quad = mesh([0, 0, 0, 1, 0, 0, 0, 1, 0], groups=([0, 1, 2],))
    m = read_mu(model(node("root", children=[node("body", mesh=quad, materials=(0,))],
                              entries=animation + _i(10, 1) + material("hull", "KSP/Diffuse", []), end=False)))
    assert m.root.children[0].mesh is not None
