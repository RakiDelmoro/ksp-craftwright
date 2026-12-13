"""Part models for the craft preview: the game's ``.mu`` files, read exactly.

The layout is the one ``io_object_mu`` (taniwha) reads. A reader that is wrong about one field
loses its place, so every entry type is either read to the byte or rejected, and a file that does
not end exactly where the reader stops is an error, never a half-read model.

Only what a picture needs is kept: the renderable meshes (positions, normals, texture
coordinates, triangles), which material each submesh uses, each material's shader, colour and
main texture, and for a skinned mesh its bones with their weights and bind poses. Colliders,
animations, lights, cameras and particles are read past.

Coordinates are the game's own (left-handed, Y up).
"""

from __future__ import annotations

import struct
import sys
from array import array
from dataclasses import dataclass, field

__all__ = ["Material", "Mesh", "Model", "ModelError", "Node", "read_mu"]

_MAGIC = 76543
_MAX_VERSION = 5
_MAX_DEPTH = 64

# Entry types of an object.
_CHILD_START = 0
_CHILD_END = 1
_ANIMATION = 2
_MESH_COLLIDER = 3
_SPHERE_COLLIDER = 4
_CAPSULE_COLLIDER = 5
_BOX_COLLIDER = 6
_MESH_FILTER = 7
_MESH_RENDERER = 8
_SKINNED_RENDERER = 9
_MATERIALS = 10
_TEXTURES = 12
_MESH_START = 13
_MESH_VERTS = 14
_MESH_UV = 15
_MESH_UV2 = 16
_MESH_NORMALS = 17
_MESH_TANGENTS = 18
_MESH_TRIANGLES = 19
_MESH_BONE_WEIGHTS = 20
_MESH_BIND_POSES = 21
_MESH_END = 22
_LIGHT = 23
_TAG_AND_LAYER = 24
_MESH_COLLIDER2 = 25
_SPHERE_COLLIDER2 = 26
_CAPSULE_COLLIDER2 = 27
_BOX_COLLIDER2 = 28
_WHEEL_COLLIDER = 29
_CAMERA = 30
_PARTICLES = 31
_VERTEX_COLORS = 32

# Entry types of a mesh.
_MESH_ENTRIES = frozenset({_MESH_VERTS, _MESH_UV, _MESH_UV2, _MESH_NORMALS, _MESH_TANGENTS,
                           _MESH_TRIANGLES, _MESH_BONE_WEIGHTS, _MESH_BIND_POSES, _VERTEX_COLORS})

# Sizes in bytes of the entries that carry no mesh.
_CAMERA_SIZE = 41
_LIGHT_SIZE = 32
_LIGHT_SPOT_SIZE = 4  # a light has a spot angle from version 2 on
_WHEEL_SIZE = 76
_PARTICLES_SIZE = 290
_KEY_SIZE = 20  # an animation key: time, value, two tangents, a mode

_SHADERS = (
    "", "KSP/Diffuse", "KSP/Specular", "KSP/Bumped", "KSP/Bumped Specular", "KSP/Emissive/Diffuse",
    "KSP/Emissive/Specular", "KSP/Emissive/Bumped Specular", "KSP/Alpha/Cutoff", "KSP/Alpha/Cutoff Bumped",
    "KSP/Alpha/Translucent", "KSP/Alpha/Translucent Specular", "KSP/Alpha/Unlit Transparent", "KSP/Unlit",
    "KSP/Particles/Alpha Blended", "KSP/Particles/Additive",
)
# What a material written before version 4 holds after its name and shader type: t a texture
# (its index, then the scale and offset of its coordinates), c a colour, f a number.
_OLD_MATERIALS = {
    1: "t", 2: "tcf", 3: "tt", 4: "ttcf", 5: "ttc", 6: "tcftc", 7: "ttcftc", 8: "tf", 9: "ttf", 10: "t",
    11: "tfcf", 12: "tc", 13: "tc", 14: "tcf", 15: "tcf",
}


class ModelError(ValueError):
    """The file is not a model this reader understands; the message says where it stopped."""


@dataclass(slots=True)
class Mesh:
    """One mesh: per-vertex data and, per submesh, the triangle indices."""

    positions: array = field(default_factory=lambda: array("f"))  # x, y, z per vertex
    normals: array = field(default_factory=lambda: array("f"))  # x, y, z per vertex
    uvs: array = field(default_factory=lambda: array("f"))  # u, v per vertex
    groups: list[array] = field(default_factory=list)  # vertex indices, one array per submesh
    weights: bytes = b""  # a skinned mesh: four bone indices and four weights per vertex
    poses: bytes = b""  # a skinned mesh: one 4x4 bind pose per bone, row-major

    @property
    def vertex_count(self) -> int:
        return len(self.positions) // 3


@dataclass(slots=True)
class Node:
    """One object of the model tree."""

    name: str
    position: tuple[float, float, float]
    rotation: tuple[float, float, float, float]  # x, y, z, w
    scale: tuple[float, float, float]
    mesh: Mesh | None = None
    materials: tuple[int, ...] = ()  # one material index per submesh, from the mesh renderer
    tag: str = ""  # the Unity tag; "Icon_Only" marks what only the editor icon shows
    skinned: bool = False  # a skinned mesh: its vertices follow the bones named in ``bones``
    bones: tuple[str, ...] = ()
    children: list["Node"] = field(default_factory=list)


@dataclass(slots=True)
class Material:
    """One material: its shader, its main colour and its main texture."""

    name: str
    shader: str
    color: tuple[float, float, float, float] = (1.0, 1.0, 1.0, 1.0)
    texture: int | None = None  # index into Model.textures
    uv_scale: tuple[float, float] = (1.0, 1.0)
    uv_offset: tuple[float, float] = (0.0, 0.0)


@dataclass(slots=True)
class Model:
    """A parsed ``.mu`` file."""

    name: str
    version: int
    root: Node
    materials: list[Material] = field(default_factory=list)
    textures: list[str] = field(default_factory=list)

    def drawable(self) -> list[tuple[Node, list[tuple[Mesh, int]]]]:
        """Every node that has a mesh and a renderer, with ``(mesh, material index)`` per submesh.

        A node without a renderer is a collider or a marker: the game draws nothing for it.
        """
        out: list[tuple[Node, list[tuple[Mesh, int]]]] = []
        todo = [self.root]
        while todo:
            node = todo.pop(0)
            todo.extend(node.children)
            if node.mesh is None or not node.materials:
                continue
            out.append((node, [(node.mesh, node.materials[min(i, len(node.materials) - 1)])
                              for i in range(len(node.mesh.groups))]))
        return out


class _Reader:
    __slots__ = ("_data", "pos", "size")

    def __init__(self, data: bytes) -> None:
        self._data = data
        self.pos = 0
        self.size = len(data)

    def take(self, count: int) -> bytes:
        end = self.pos + count
        if count < 0 or end > self.size:
            raise ModelError(f"the file ends inside a field at byte {self.pos}")
        chunk = self._data[self.pos:end]
        self.pos = end
        return chunk

    def byte(self) -> int:
        return self.take(1)[0]

    def int(self) -> int:
        return struct.unpack("<i", self.take(4))[0]

    def ints(self, count: int) -> tuple[int, ...]:
        return struct.unpack(f"<{count}i", self.take(4 * count)) if count else ()

    def floats(self, count: int) -> tuple[float, ...]:
        return struct.unpack(f"<{count}f", self.take(4 * count)) if count else ()

    def float_array(self, count: int) -> array:
        values = array("f")
        values.frombytes(self.take(4 * count))
        if sys.byteorder == "big":
            values.byteswap()
        return values

    def int_array(self, count: int) -> array:
        values = array("i")
        values.frombytes(self.take(4 * count))
        if sys.byteorder == "big":
            values.byteswap()
        return values

    def string(self) -> str:
        length = 0
        shift = 0
        while True:
            byte = self.byte()
            length |= (byte & 0x7F) << shift
            if byte < 0x80:
                break
            shift += 7
            if shift > 28:
                raise ModelError(f"a string length at byte {self.pos} is not a number this file can hold")
        return self.take(length).decode("utf-8", "replace")


def _mesh(r: _Reader) -> Mesh:
    if r.int() != _MESH_START:
        raise ModelError(f"a mesh does not start where one was expected, at byte {r.pos - 4}")
    count = r.int()
    r.int()  # the number of submeshes; the triangle entries are the submeshes
    mesh = Mesh()
    while True:
        kind = r.int()
        if kind == _MESH_END:
            return mesh
        if kind not in _MESH_ENTRIES:
            raise ModelError(f"unknown mesh entry {kind} at byte {r.pos - 4}")
        if kind == _MESH_VERTS:
            mesh.positions = r.float_array(3 * count)
        elif kind == _MESH_UV:
            mesh.uvs = r.float_array(2 * count)
        elif kind == _MESH_UV2:
            r.take(8 * count)
        elif kind == _MESH_NORMALS:
            mesh.normals = r.float_array(3 * count)
        elif kind == _MESH_TANGENTS:
            r.take(16 * count)
        elif kind == _MESH_TRIANGLES:
            mesh.groups.append(r.int_array(r.int()))
        elif kind == _MESH_BONE_WEIGHTS:
            mesh.weights = r.take(32 * count)
        elif kind == _MESH_BIND_POSES:
            mesh.poses = r.take(64 * r.int())
        else:  # vertex colours
            r.take(4 * count)


def _material(r: _Reader, version: int) -> Material:
    material = Material(r.string(), "")
    if version >= 4:  # a shader name, then typed properties
        material.shader = r.string()
        for _ in range(r.int()):
            name, kind = r.string(), r.int()
            if kind == 0:  # a colour; only the part's own tint is kept
                color = r.floats(4)
                if name == "_Color":
                    material.color = color
            elif kind == 1:  # a vector
                r.take(16)
            elif kind in (2, 3):  # a number
                r.take(4)
            elif kind == 4:  # a texture: its index, then the scale and offset of its coordinates
                index, scale, offset = r.int(), r.floats(2), r.floats(2)
                if name == "_MainTex":
                    material.texture, material.uv_scale, material.uv_offset = index, scale, offset
            else:
                raise ModelError(f"unknown material property type {kind} at byte {r.pos - 4}")
        return material
    kind = r.int()  # a shader number, then what that shader always holds
    if kind not in _OLD_MATERIALS:
        raise ModelError(f"unknown material shader type {kind} at byte {r.pos - 4}")
    material.shader = _SHADERS[kind]
    for field_kind in _OLD_MATERIALS[kind]:
        if field_kind == "t":
            index, scale, offset = r.int(), r.floats(2), r.floats(2)
            if material.texture is None:
                material.texture, material.uv_scale, material.uv_offset = index, scale, offset
        elif field_kind == "c":
            material.color = r.floats(4)
        else:
            r.take(4)
    return material


def _animation(r: _Reader) -> None:
    for _ in range(r.int()):
        r.string()
        r.take(24)  # the bounds of the clip
        r.int()
        for _ in range(r.int()):
            r.string()
            r.string()
            kind = r.int()
            wrap = r.ints(2)
            # Some exports write no key count; the second wrap mode value is the count instead.
            keys = wrap[1] if kind == 8 else r.int()
            r.take(_KEY_SIZE * keys)
    r.string()
    r.byte()


def _object(r: _Reader, model: Model, depth: int) -> Node:
    if depth > _MAX_DEPTH:
        raise ModelError(f"the model nests deeper than {_MAX_DEPTH} objects")
    node = Node(r.string(), r.floats(3), r.floats(4), r.floats(3))
    if model.version < 3:
        r.take(4)  # a fourth scale number, which versions 0 to 2 write and nothing uses
    while True:
        if r.pos >= r.size:
            if depth:
                raise ModelError(f"the file ends inside {node.name!r}, before its end marker")
            return node
        kind = r.int()
        if kind == _CHILD_START:
            node.children.append(_object(r, model, depth + 1))
        elif kind == _CHILD_END:
            if not depth:
                raise ModelError(f"an end marker at byte {r.pos - 4} has no object to end")
            return node
        elif kind == _TAG_AND_LAYER:
            node.tag = r.string()
            r.int()
        elif kind == _MESH_FILTER:
            node.mesh = _mesh(r)
        elif kind == _MESH_RENDERER:
            if model.version > 0:
                r.take(2)  # casts and receives shadows
            node.materials = r.ints(r.int())
        elif kind == _SKINNED_RENDERER:
            r.ints(r.int())
            r.take(24)  # centre and size
            r.int()
            r.byte()
            node.bones = tuple(r.string() for _ in range(r.int()))
            node.mesh = _mesh(r)
            node.skinned = True
        elif kind in (_MESH_COLLIDER, _MESH_COLLIDER2):
            if kind == _MESH_COLLIDER2:
                r.byte()  # is a trigger
            r.byte()  # convex
            _mesh(r)
        elif kind in (_SPHERE_COLLIDER, _SPHERE_COLLIDER2):
            if kind == _SPHERE_COLLIDER2:
                r.byte()  # is a trigger
            r.take(16)  # radius, centre
        elif kind in (_CAPSULE_COLLIDER, _CAPSULE_COLLIDER2):
            if kind == _CAPSULE_COLLIDER2:
                r.byte()  # is a trigger
            r.take(24)  # radius, height, direction, centre
        elif kind in (_BOX_COLLIDER, _BOX_COLLIDER2):
            if kind == _BOX_COLLIDER2:
                r.byte()  # is a trigger
            r.take(24)  # size, centre
        elif kind == _WHEEL_COLLIDER:
            r.take(_WHEEL_SIZE)
        elif kind == _ANIMATION:
            _animation(r)
        elif kind == _CAMERA:
            r.take(_CAMERA_SIZE)
        elif kind == _PARTICLES:
            r.take(_PARTICLES_SIZE)
        elif kind == _LIGHT:
            r.take(_LIGHT_SIZE)
            if model.version > 1:
                r.take(_LIGHT_SPOT_SIZE)
        elif kind == _MATERIALS:
            model.materials.extend(_material(r, model.version) for _ in range(r.int()))
        elif kind == _TEXTURES:
            for _ in range(r.int()):
                model.textures.append(r.string())
                r.int()  # what the texture is for: colour or normal map
        else:
            raise ModelError(f"unknown entry {kind} at byte {r.pos - 4} in {node.name!r}")


def read_mu(data: bytes) -> Model:
    """Parse a ``.mu`` file, or raise :class:`ModelError` saying where it could not follow."""
    r = _Reader(data)
    magic, version = r.int(), r.int()
    if magic != _MAGIC:
        raise ModelError("not a KSP model file: its first number is not 76543")
    if not 0 <= version <= _MAX_VERSION:
        raise ModelError(f"model file version {version} is not one this reader knows (0 to {_MAX_VERSION})")
    model = Model(r.string(), version, Node("", (0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 1.0), (1.0, 1.0, 1.0)))
    model.root = _object(r, model, 0)
    if r.pos != r.size:
        raise ModelError(f"{r.size - r.pos} bytes are left over after the model: it was not read whole")
    return model
