"""The craft as the page draws it: which model each part shows, and the geometry to draw.

A part's look comes from files in the KSP folder and never from this program. Its config says
which ``.mu`` model (or models) it uses and how it places them; the model's materials name its
textures; and ``KSP.log`` says which models the game loaded. This module finds those files,
turns each model into geometry in the part's own space, and hands the page a table: every placed
part with the position and rotation the craft file gives it, and the models and textures they
need.

Nothing here decides what a part looks like when a file is missing: such a part is reported, not
guessed at.

A file this program cannot open itself can be handed over by the page, which reads the player's
own KSP folder in the browser: :meth:`Preview.wanted` names the files a craft still needs and
:meth:`Preview.supply` stores them, in memory only.

A packed model is what the page fetches, all little-endian::

    "CWM1"          4 bytes
    header length   uint32, a multiple of 4
    header          JSON: triangles, bounds, meshes, draws
    buffers         float32 and int32 arrays, each 4-byte aligned

Every offset in the header counts from the first byte after the header. A mesh is its own
vertices (positions, normals, texture coordinates) and, per submesh, the vertex indices. A draw
is one submesh with the 4x4 matrix (column-major) that places it in the part's space and the
material it is drawn with; the page applies each part's place in the craft.
"""

from __future__ import annotations

import itertools
import json
import math
import re
import struct
import threading
import zlib
from array import array
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any

from .confignode import Node, parse
from .craft import Craft, Quat, Vec3, q_mul, q_norm, q_rot
from .models import Material, Mesh, Model, ModelError
from .models import Node as ModelNode
from .models import read_mu
from .parts import Catalogue, Part

__all__ = ["MAX_FILE_BYTES", "MAX_TOTAL_BYTES", "Preview", "PreviewError"]

_MAGIC = b"CWM1"
_MODEL_SUFFIX = ".mu"
# What a texture file may be called on disk, in the order the game looks for it.
_TEXTURE_SUFFIXES = (".dds", ".png", ".tga", ".jpg", ".jpeg")
# What a model may call a texture; an .mbm is the game's own format and is not served, but the
# same picture is nearly always there as a .dds with the same name.
_NAMED_SUFFIXES = (*_TEXTURE_SUFFIXES, ".mbm")
_IMAGE_TYPES = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg"}
# How many vertices one part's models may bring to the page. The game's biggest parts are far
# below it; a file over the limit is a sign the reader is looking at something that is not a model.
_MAX_VERTICES = 2_000_000
# What the page may hand over: one model or texture file, and all of them together. A craft's
# parts need a few dozen megabytes; the limits only stop a page from filling this program's memory.
MAX_FILE_BYTES = 64 * 1024 * 1024
MAX_TOTAL_BYTES = 512 * 1024 * 1024
_SUPPLIED_SUFFIXES = frozenset({_MODEL_SUFFIX, *_TEXTURE_SUFFIXES})
_LOADED_MODEL = re.compile(r"Load\(Model\): (\S+)")
_IDENTITY = (1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0)

Mat4 = tuple[float, ...]  # 16 numbers, column-major


class PreviewError(ValueError):
    """The craft to draw, or one of its models or textures, cannot be read."""


@dataclass(frozen=True, slots=True)
class _Ref:
    """One model file a part uses, and how its config places it."""

    path: Path
    root: Mat4 | None  # the MODEL node's transform; None when the model keeps its own root transform
    textures: tuple[tuple[str, str], ...]  # material name -> texture path
    hidden: frozenset[str]  # model objects the game would not show


def _supplied_key(path: str) -> str:
    """The key a file handed over by the page is stored under: its path, checked, and matched
    without regard to case (a KSP folder on Windows does not distinguish)."""
    if not isinstance(path, str):
        raise PreviewError("the path of a supplied file must be text")
    segments = path.split("/")
    if (len(segments) < 2 or segments[0] != "GameData" or "\\" in path
            or any(s in ("", ".", "..") for s in segments)
            or PurePosixPath(segments[-1]).suffix.lower() not in _SUPPLIED_SUFFIXES):
        raise PreviewError(f"{path!r} is not a model or texture file under GameData")
    return path.casefold()


def _numbers(value: str | None) -> list[float]:
    if not value:
        return []
    out = []
    for chunk in value.replace(",", " ").split():
        try:
            out.append(float(chunk))
        except ValueError:
            return []
    return out


def _vector(value: str | None, default: Vec3) -> Vec3:
    nums = _numbers(value)
    if len(nums) == 1:
        return (nums[0], nums[0], nums[0])
    return (nums[0], nums[1], nums[2]) if len(nums) >= 3 else default


def _euler(degrees: Vec3) -> Quat:
    """A config ``rotation`` as a quaternion: Unity's Euler angles, about Z, then X, then Y."""
    half = [math.radians(a) / 2 for a in degrees]
    qx = (math.sin(half[0]), 0.0, 0.0, math.cos(half[0]))
    qy = (0.0, math.sin(half[1]), 0.0, math.cos(half[1]))
    qz = (0.0, 0.0, math.sin(half[2]), math.cos(half[2]))
    return q_norm(q_mul(q_mul(qy, qx), qz))


def _scaled(factor: float) -> Mat4:
    return (factor, 0.0, 0.0, 0.0, 0.0, factor, 0.0, 0.0, 0.0, 0.0, factor, 0.0, 0.0, 0.0, 0.0, 1.0)


def _trs(position: Vec3, rotation: Quat, scale: Vec3) -> Mat4:
    """Translation, rotation and scale as one matrix: the child is scaled, turned, then moved."""
    x, y, z, w = rotation
    n = math.sqrt(x * x + y * y + z * z + w * w) or 1.0
    x, y, z, w = x / n, y / n, z / n, w / n
    return (
        (1 - 2 * (y * y + z * z)) * scale[0], 2 * (x * y + z * w) * scale[0], 2 * (x * z - y * w) * scale[0], 0.0,
        2 * (x * y - z * w) * scale[1], (1 - 2 * (x * x + z * z)) * scale[1], 2 * (y * z + x * w) * scale[1], 0.0,
        2 * (x * z + y * w) * scale[2], 2 * (y * z - x * w) * scale[2], (1 - 2 * (x * x + y * y)) * scale[2], 0.0,
        position[0], position[1], position[2], 1.0,
    )


def _mul(a: Mat4, b: Mat4) -> Mat4:
    """The product ``a · b`` of two column-major matrices."""
    return tuple(
        sum(a[r + 4 * k] * b[k + 4 * c] for k in range(4))
        for c in range(4) for r in range(4)
    )  # type: ignore[return-value]


def _strip_suffix(name: str, suffixes: tuple[str, ...]) -> str:
    lowered = name.lower()
    for suffix in suffixes:
        if lowered.endswith(suffix):
            return name[: -len(suffix)]
    return name


def _valid_triangles(indices: array, count: int) -> array:
    """The indices, without any triangle that names a vertex the mesh does not have."""
    if not len(indices):
        return indices
    if min(indices) >= 0 and max(indices) < count:
        return indices
    kept = array("i")
    for t in range(0, len(indices) - 2, 3):
        a, b, c = indices[t], indices[t + 1], indices[t + 2]
        if 0 <= a < count and 0 <= b < count and 0 <= c < count:
            kept.extend((a, b, c))
    return kept


def _skin(mesh: Mesh, skins: list[Mat4], own: Mat4) -> tuple[array, array]:
    """A skinned mesh at rest: each vertex carried by its bones, ``weight · bone · bind pose``.

    A vertex no bone claims stays where its own object puts it.
    """
    count = mesh.vertex_count
    src_p, src_n = mesh.positions, mesh.normals
    out_p = array("f", bytes(12 * count))
    out_n = array("f", bytes(12 * count))
    # Per vertex: bone index, weight, four times. The two kinds of number share the same bytes.
    bones = struct.unpack(f"<{4 * count}i", mesh.weights)
    weights = struct.unpack(f"<{4 * count}f", mesh.weights)
    for i in range(count):
        x, y, z = src_p[3 * i], src_p[3 * i + 1], src_p[3 * i + 2]
        nx, ny, nz = src_n[3 * i], src_n[3 * i + 1], src_n[3 * i + 2]
        px = py = pz = qx = qy = qz = total = 0.0
        for k in range(4 * i, 4 * i + 4):
            weight = weights[k]
            bone = bones[k]
            if weight <= 0.0 or not 0 <= bone < len(skins):
                continue
            s = skins[bone]
            px += weight * (s[0] * x + s[4] * y + s[8] * z + s[12])
            py += weight * (s[1] * x + s[5] * y + s[9] * z + s[13])
            pz += weight * (s[2] * x + s[6] * y + s[10] * z + s[14])
            qx += weight * (s[0] * nx + s[4] * ny + s[8] * nz)
            qy += weight * (s[1] * nx + s[5] * ny + s[9] * nz)
            qz += weight * (s[2] * nx + s[6] * ny + s[10] * nz)
            total += weight
        if total > 1e-6:
            px, py, pz = px / total, py / total, pz / total
            qx, qy, qz = qx / total, qy / total, qz / total
        else:
            px = own[0] * x + own[4] * y + own[8] * z + own[12]
            py = own[1] * x + own[5] * y + own[9] * z + own[13]
            pz = own[2] * x + own[6] * y + own[10] * z + own[14]
            qx = own[0] * nx + own[4] * ny + own[8] * nz
            qy = own[1] * nx + own[5] * ny + own[9] * nz
            qz = own[2] * nx + own[6] * ny + own[10] * nz
        length = math.sqrt(qx * qx + qy * qy + qz * qz) or 1.0
        out_p[3 * i], out_p[3 * i + 1], out_p[3 * i + 2] = px, py, pz
        out_n[3 * i], out_n[3 * i + 1], out_n[3 * i + 2] = qx / length, qy / length, qz / length
    return out_p, out_n


def _png(width: int, height: int, rows: bytes, channels: int) -> bytes:
    """A PNG of raw pixel rows, the top row first, 3 or 4 bytes per pixel."""
    stride = width * channels
    raw = bytearray((stride + 1) * height)
    for y in range(height):
        raw[y * (stride + 1) + 1:(y + 1) * (stride + 1)] = rows[y * stride:(y + 1) * stride]

    def chunk(kind: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)

    header = struct.pack(">IIBBBBB", width, height, 8, 2 if channels == 3 else 6, 0, 0, 0)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) + chunk(b"IDAT", zlib.compress(bytes(raw), 6)) + chunk(b"IEND", b"")


def _reversed_rows(rows: bytes, stride: int, height: int) -> bytes:
    return b"".join(rows[y * stride:(y + 1) * stride] for y in range(height - 1, -1, -1))


def _tga_png(data: bytes) -> bytes:
    """A ``.tga`` texture as a PNG: uncompressed or run-length encoded, colour or grey."""
    if len(data) < 18:
        raise PreviewError("the file is not a TGA texture")
    ident, cmap, kind, _o, cmap_length, cmap_depth, _x, _y, width, height, depth, flags = struct.unpack_from(
        "<BBBHHBHHHHBB", data, 0)
    channels = depth // 8
    if kind not in (2, 3, 10, 11) or channels not in (1, 3, 4) or not width or not height:
        raise PreviewError(f"TGA type {kind} at {depth} bits is not a texture this program reads")
    pos = 18 + ident + (cmap_length * ((cmap_depth + 7) // 8) if cmap else 0)
    count = width * height
    pixels = bytearray(count * channels)
    if kind in (2, 3):
        if len(data) - pos < len(pixels):
            raise PreviewError("the TGA texture ends early")
        pixels[:] = data[pos:pos + len(pixels)]
    else:
        done = 0
        while done < count:
            if pos >= len(data):
                raise PreviewError("the TGA texture ends early")
            head = data[pos]
            pos += 1
            run = (head & 0x7F) + 1
            if head & 0x80:
                pixels[done * channels:(done + run) * channels] = data[pos:pos + channels] * run
                pos += channels
            else:
                pixels[done * channels:(done + run) * channels] = data[pos:pos + run * channels]
                pos += run * channels
            done += run
    if channels == 1:
        rgb = bytearray(count * 3)
        rgb[0::3] = pixels
        rgb[1::3] = pixels
        rgb[2::3] = pixels
        pixels, channels = rgb, 3
    else:  # TGA keeps blue first
        for i in range(0, len(pixels), channels):
            pixels[i], pixels[i + 2] = pixels[i + 2], pixels[i]
    stride = width * channels
    rows = bytes(pixels)
    if not flags & 0x20:  # the origin is at the bottom-left unless bit 5 says otherwise
        rows = _reversed_rows(rows, stride, height)
    return _png(width, height, rows, channels)


class Preview:
    """The models and textures the parts of one craft need, read from one KSP folder.

    ``folder`` holds ``GameData`` and ``KSP.log``. Files are read on demand and kept, so a second
    craft with the same parts is drawn without reading them again. A file that is not in the
    folder, because the program cannot open the player's own KSP folder, can be supplied by the
    page instead (:meth:`wanted`, :meth:`supply`).
    """

    def __init__(self, folder: Path, catalogue: Catalogue) -> None:
        self._root = (folder / "GameData").resolve()
        self._catalogue = catalogue
        self._loaded, self._by_folder = self._read_log(folder / "KSP.log")
        self._nodes: dict[str, Node | None] = {}  # part name -> its PART node in its config
        self._lock = threading.Lock()
        self._models: list[bytes] = []
        self._model_ids: dict[tuple[_Ref, float], int] = {}
        self._part_models: dict[tuple[str, float, frozenset[str]], tuple[int, ...] | None] = {}
        self._model_facts: dict[int, tuple[list[float], list[float], int]] = {}  # id -> (low, high, triangles)
        self._model_textures: dict[int, tuple[Path, ...]] = {}  # id -> the texture files its materials named
        self._textures: list[Path] = []
        self._texture_ids: dict[Path, int] = {}
        self._supplied: dict[str, bytes] = {}  # key -> what the page handed over
        self._supplied_bytes = 0

    # -- what the page asks for ----------------------------------------------------------

    def view(self, craft: Craft) -> dict[str, Any]:
        """The craft as the page draws it: each part's place, and the ids of its models."""
        with self._lock:
            return self._view(craft)

    def model(self, model_id: int) -> bytes:
        """One part's models packed for the page (see the module docstring)."""
        with self._lock:
            if not 0 <= model_id < len(self._models):
                raise PreviewError(f"there is no model {model_id}")
            return self._models[model_id]

    def texture(self, texture_id: int) -> tuple[bytes, str]:
        """One texture file as the page reads it: PNG, JPEG and DDS as they are, TGA as PNG."""
        with self._lock:
            if not 0 <= texture_id < len(self._textures):
                raise PreviewError(f"there is no texture {texture_id}")
            path = self._textures[texture_id]
            data = self._read(path)
        if data is None:
            raise PreviewError(f"{path.name} could not be read")
        suffix = path.suffix.lower()
        if suffix == ".tga":
            return _tga_png(data), "image/png"
        return data, _IMAGE_TYPES.get(suffix, "application/octet-stream")

    # -- which files a part uses ---------------------------------------------------------

    @staticmethod
    def _read_log(log: Path) -> tuple[set[str] | None, dict[str, list[str]]]:
        """The models the game says it loaded, and those of each folder.

        ``None`` for the set means there is no log: then any model file a config names is taken.
        """
        try:
            text = log.read_text(encoding="utf-8-sig", errors="replace")
        except OSError:
            return None, {}
        by_folder: dict[str, list[str]] = {}
        for path in dict.fromkeys(_LOADED_MODEL.findall(text)):
            by_folder.setdefault(PurePosixPath(path).parent.as_posix(), []).append(path)
        return {p for paths in by_folder.values() for p in paths}, by_folder

    def supply(self, path: str, data: bytes) -> bool:
        """Store one model or texture file the page read from the player's own KSP folder.

        ``path`` is where the file is under that folder (``GameData/<folders>/<name>``) and
        ``data`` is what it holds. The file is kept in memory only, for as long as this program
        runs, and is read exactly as the file on disk would be. Returns whether the files this
        preview draws from changed; they are then packed again, so a page holding ids from an
        earlier :meth:`view` must ask for the craft again.
        """
        key = _supplied_key(path)
        if not isinstance(data, (bytes, bytearray, memoryview)):
            raise PreviewError(f"{path} was not supplied as bytes")
        data = bytes(data)
        if len(data) > MAX_FILE_BYTES:
            raise PreviewError(f"{path} is {len(data)} bytes; at most {MAX_FILE_BYTES} are taken")
        with self._lock:
            old = self._supplied.get(key)
            if old == data:
                return False
            total = self._supplied_bytes - len(old or b"") + len(data)
            if total > MAX_TOTAL_BYTES:
                raise PreviewError(
                    f"{path} would bring the supplied files to {total} bytes; at most {MAX_TOTAL_BYTES} are kept")
            self._supplied[key] = data
            self._supplied_bytes = total
            self._reset()
            return True

    def wanted(self, craft: Craft) -> dict[str, list[str]]:
        """The files the craft's parts would be drawn with that cannot be read yet.

        Models are the ones the parts' configs and ``KSP.log`` name. Textures are the files the
        models that can be read name for materials that have no texture file at all yet. Each is
        ``GameData/...``, in the order they are first needed; the page hands them over with
        :meth:`supply`.
        """
        with self._lock:
            return self._wanted(craft)

    def _reset(self) -> None:
        """Forget what was packed: a file that arrived changes what the parts are drawn with."""
        self._models.clear()
        self._model_ids.clear()
        self._part_models.clear()
        self._model_facts.clear()
        self._model_textures.clear()
        self._textures.clear()
        self._texture_ids.clear()

    def _rel(self, path: Path) -> str | None:
        """``path`` as the page names it (``GameData/...``), or None when it is not a plain path under GameData."""
        try:
            relative = path.relative_to(self._root)
        except ValueError:
            return None
        if not relative.parts or any(part in (".", "..") for part in relative.parts):
            return None
        return f"GameData/{relative.as_posix()}"

    def _key(self, path: Path) -> str:
        """The key ``path`` is stored under when the page supplies it, or "" when it cannot be one."""
        return (self._rel(path) or "").casefold()

    def _available(self, path: Path) -> bool:
        """Whether the file at ``path`` can be read: the page supplied it, or it is on disk."""
        return self._key(path) in self._supplied or self._inside(path)

    def _read(self, path: Path) -> bytes | None:
        data = self._supplied.get(self._key(path))
        if data is not None:
            return data
        if not self._inside(path):
            return None
        try:
            return path.read_bytes()
        except OSError:
            return None

    def _inside(self, path: Path) -> bool:
        """Whether ``path`` is a file under ``GameData``: a config cannot point outside it."""
        try:
            path.resolve().relative_to(self._root)
        except (OSError, ValueError):
            return False
        return path.is_file()

    def _node(self, name: str) -> Node | None:
        if name not in self._nodes:
            self._nodes[name] = None
            source = self._catalogue.sources.get(name)
            if source:
                try:
                    doc = parse((self._root / source).read_text(encoding="utf-8-sig", errors="replace"))
                except (OSError, ValueError):
                    return None
                self._nodes[name] = next((n for n in doc.children("PART") if n.get("name") == name), None)
        return self._nodes[name]

    @staticmethod
    def _hidden(node: Node, attached: frozenset[str]) -> frozenset[str]:
        """The model objects the game would not show: what the part's base variant switches off,
        an engine shroud with nothing attached below it, and a parachute's canopy (stowed)."""
        hidden: set[str] = set()
        for module in node.children("MODULE"):
            name = module.get("name")
            if name == "ModulePartVariants":
                variants = module.children("VARIANT")
                if variants:
                    base = module.get("baseVariant")
                    chosen = next((v for v in variants if v.get("name") == base), variants[0])
                    objects = chosen.child("GAMEOBJECTS")
                    if objects is not None:
                        hidden.update(key for key, value in objects.values if value.strip().lower() == "false")
            elif name == "ModuleJettison":
                if (module.get("bottomNodeName") or "bottom").strip() not in attached:
                    hidden.update(n.strip() for n in (module.get("jettisonName") or "").split(",") if n.strip())
            elif name == "ModuleParachute":
                hidden.add((module.get("canopyName") or "canopy").strip())
        return frozenset(hidden)

    def _resolve(self, name: str, attached: frozenset[str]) -> list[_Ref]:
        """The model files part ``name`` shows, as its config and the game's log describe them.

        Whether each file can be read is not asked here: a file that is missing is one the page
        may be able to hand over.
        """
        node = self._node(name)
        source = self._catalogue.sources.get(name)
        if node is None or not source:
            return []
        folder = PurePosixPath(source).parent.as_posix()
        hidden = self._hidden(node, attached)

        def model(stem: str) -> Path | None:
            """The model file at ``stem`` (a GameData path without its suffix), when the game loaded it."""
            path = self._root / f"{stem}{_MODEL_SUFFIX}"
            if self._rel(path) is None:
                return None  # a config cannot point outside GameData
            if self._loaded is not None and PurePosixPath(stem).as_posix() not in self._loaded:
                return None
            return path

        refs = []
        for entry in node.children("MODEL"):
            stem = entry.get("model")
            if not stem:
                continue
            path = model(_strip_suffix(stem.strip().replace("\\", "/"), (".mu", ".dae")))
            if path is None:
                continue
            position = _vector(entry.get("position"), (0.0, 0.0, 0.0))
            rotation = _vector(entry.get("rotation"), (0.0, 0.0, 0.0))
            scale = _vector(entry.get("scale"), (1.0, 1.0, 1.0))
            overrides = tuple(
                (key.strip(), value.strip())
                for line in entry.get_all("texture")
                if "," in line
                for key, value in [line.split(",", 1)]
            )
            refs.append(_Ref(path, _trs(position, _euler(rotation), scale), overrides, hidden))
        if refs:
            return refs

        # No MODEL node: the old `mesh` line, then the names the game falls back to. The first one
        # that can be read is the model; failing that, the first one the game says it loaded, which
        # is the file to ask the page for. When the log shows the game loading something else from
        # this folder, and only that, it is the model.
        candidates = []
        mesh = node.get("mesh")
        if mesh:
            stem = _strip_suffix(mesh.strip().replace("\\", "/"), (".mu", ".dae"))
            candidates.append(stem if "/" in stem else f"{folder}/{stem}")
        candidates += [f"{folder}/{name}", f"{folder}/model"]
        paths = [path for path in (model(stem) for stem in candidates) if path is not None]
        chosen = next((path for path in paths if self._available(path)), None) or next(iter(paths), None)
        if chosen is None:
            loaded_here = self._by_folder.get(folder, [])
            if len(loaded_here) == 1:
                chosen = model(loaded_here[0])
        return [_Ref(chosen, None, (), hidden)] if chosen is not None else []

    def _refs(self, name: str, attached: frozenset[str]) -> list[_Ref]:
        """The model files part ``name`` shows that can be read."""
        return [ref for ref in self._resolve(name, attached) if self._available(ref.path)]

    # -- one part's models ---------------------------------------------------------------

    @staticmethod
    def _attached(craft: Craft, index: int) -> frozenset[str]:
        """The nodes of part ``index`` that have a part stacked on them: what decides which shrouds show."""
        return frozenset(
            child.parent_node for child in craft.parts
            if child.parent == index and child.attach == "stack" and child.parent_node
        )

    def _part_ids(self, name: str, info: Part, attached: frozenset[str]) -> tuple[int, ...]:
        """The ids of the models part ``name`` is drawn with, packed on first use."""
        key = (name, info.rescale, attached)
        if key not in self._part_models:
            self._part_models[key] = self._pack_part(name, info.rescale, attached)
        return self._part_models[key] or ()

    def _wanted(self, craft: Craft) -> dict[str, list[str]]:
        """The files :meth:`wanted` names: see there."""
        models: list[str] = []
        textures: list[str] = []
        seen_models: set[str] = set()
        seen_textures: set[str] = set()
        for index, placed in enumerate(craft.parts):
            info = self._catalogue.get(placed.name)
            if info is None:
                continue
            attached = self._attached(craft, index)
            ids = self._part_ids(placed.name, info, attached)
            for ref in self._resolve(placed.name, attached):
                name = self._rel(ref.path)
                if name is None or self._available(ref.path) or name.casefold() in seen_models:
                    continue
                seen_models.add(name.casefold())
                models.append(name)
            for model_id in ids:  # only a model that can be read says which textures it uses
                for path in self._model_textures.get(model_id, ()):
                    name = self._rel(path)
                    if (name is None or self._available(path) or name.casefold() in seen_textures
                            or PurePosixPath(name).suffix.lower() not in _TEXTURE_SUFFIXES):
                        continue
                    seen_textures.add(name.casefold())
                    textures.append(name)
        return {"models": models, "textures": textures}

    def _view(self, craft: Craft) -> dict[str, Any]:
        low, high = [math.inf] * 3, [-math.inf] * 3
        parts: list[dict[str, Any]] = []
        missing: list[str] = []
        triangles = 0
        for index, placed in enumerate(craft.parts):
            info = self._catalogue.get(placed.name)
            models: tuple[int, ...] = self._part_ids(placed.name, info, self._attached(craft, index)) if info else ()
            if not models and placed.name not in missing:
                missing.append(placed.name)
            for model_id in models:
                model_low, model_high, model_triangles = self._model_facts[model_id]
                triangles += model_triangles
                for corner in itertools.product(*zip(model_low, model_high)):
                    moved = q_rot(placed.rot, corner)
                    for axis in range(3):
                        low[axis] = min(low[axis], moved[axis] + placed.pos[axis])
                        high[axis] = max(high[axis], moved[axis] + placed.pos[axis])
            parts.append({
                "name": placed.name,
                "title": info.title if info is not None else placed.name,
                "pos": [round(v, 6) for v in placed.pos],
                "rot": [round(v, 6) for v in placed.rot],
                "models": list(models),
            })
        return {
            "name": craft.name,
            "parts": parts,
            "missing": missing,
            "models": len(self._models),
            "textures": len(self._textures),
            "triangles": triangles,
            "bounds": {"min": [round(v, 4) for v in low], "max": [round(v, 4) for v in high]} if triangles else None,
            "folder": str(self._root),
        }

    def _pack_part(self, name: str, rescale: float, attached: frozenset[str]) -> tuple[int, ...] | None:
        ids = []
        for ref in self._refs(name, attached):
            key = (ref, rescale)
            if key not in self._model_ids:
                packed = self._pack(ref, rescale)
                if packed is None:
                    continue
                data, low, high, triangles, sought = packed
                self._model_ids[key] = len(self._models)
                self._models.append(data)
                self._model_facts[self._model_ids[key]] = (low, high, triangles)
                self._model_textures[self._model_ids[key]] = sought
            ids.append(self._model_ids[key])
        return tuple(ids) or None

    def _pack(self, ref: _Ref, rescale: float) -> tuple[bytes, list[float], list[float], int, tuple[Path, ...]] | None:
        """One model file as geometry in the part's space, or None when it cannot be read."""
        data = self._read(ref.path)
        if data is None:
            return None
        try:
            model = read_mu(data)
        except ModelError:
            return None
        return self._geometry(model, ref, rescale)

    @staticmethod
    def _skin_matrices(node: ModelNode, names: dict[str, Mat4]) -> list[Mat4] | None:
        """Per bone, the matrix that carries a vertex from the mesh's own space into the part's,
        or None when the mesh cannot be skinned (no weights, or a bone the model does not have)."""
        mesh = node.mesh
        assert mesh is not None
        if not node.bones or len(mesh.poses) != 64 * len(node.bones) or len(mesh.weights) != 32 * mesh.vertex_count:
            return None
        skins = []
        for b, bone in enumerate(node.bones):
            world = names.get(bone)
            if world is None:
                return None
            values = struct.unpack_from("<16f", mesh.poses, 64 * b)
            bind = tuple(values[r * 4 + c] for c in range(4) for r in range(4))  # the file keeps them row by row
            skins.append(_mul(world, bind))
        return skins

    def _texture_id(self, model_path: Path, textures: list[str], ref: _Ref, material: Material | None,
                    sought: list[Path]) -> int | None:
        """The id of the texture a material is drawn with, or None when it has none that can be read.

        When no file it may be can be read, they are appended to ``sought``, so that they can be
        asked for.
        """
        if material is None:
            return None
        name = next((path for key, path in ref.textures if key == material.name), None)
        if name is None:
            if material.texture is None or not 0 <= material.texture < len(textures):
                return None
            name = textures[material.texture]
            name = next((path for key, path in ref.textures if key == PurePosixPath(name).stem), name)
        candidates = self._texture_candidates(model_path.parent, name)
        path = next((candidate for candidate in candidates if self._available(candidate)), None)
        if path is None:
            sought.extend(candidates)
            return None
        if path not in self._texture_ids:
            self._texture_ids[path] = len(self._textures)
            self._textures.append(path)
        return self._texture_ids[path]

    def _texture_candidates(self, folder: Path, name: str) -> list[Path]:
        """The files a model or a config may mean by ``name``: a name without a suffix gets the
        usual ones, and the name as written comes last."""
        name = name.strip().replace("\\", "/")
        if not name:
            return []
        base = self._root if "/" in name else folder
        stem = _strip_suffix(name, _NAMED_SUFFIXES)
        return [base / candidate for candidate in (*(f"{stem}{suffix}" for suffix in _TEXTURE_SUFFIXES), name)]

    @staticmethod
    def _material(material: Material | None) -> dict[str, Any]:
        """A material as the page draws it: its tint, its texture coordinates, and how its
        shader treats transparency."""
        if material is None:
            return {"shader": "", "color": [1.0, 1.0, 1.0, 1.0], "texture": None, "uvScale": [1.0, 1.0],
                    "uvOffset": [0.0, 0.0], "cutout": False, "blend": False}
        shader = material.shader
        cutout = "Cutoff" in shader or "Cutout" in shader
        blend = not cutout and ("Alpha" in shader or "Transparent" in shader)
        return {
            "shader": shader,
            "color": [round(c, 4) for c in material.color],
            "texture": None,  # filled in by the caller
            "uvScale": [round(c, 5) for c in material.uv_scale],
            "uvOffset": [round(c, 5) for c in material.uv_offset],
            "cutout": cutout,
            "blend": blend,
        }

    def _geometry(self, model: Model, ref: _Ref,
                  rescale: float) -> tuple[bytes, list[float], list[float], int, tuple[Path, ...]] | None:
        """Every mesh the model draws, placed by the object tree, the config and the part's size.

        The part's ``rescaleFactor`` is the one factor applied to a model; its ``scale`` moves the
        attachment nodes only. A MODEL node replaces the model root's own transform with its own.
        """
        world: dict[int, Mat4] = {}  # id(node) -> the node's matrix in the part's space
        names: dict[str, Mat4] = {}  # the first node of each name

        def place(node: ModelNode, parent: Mat4) -> None:
            matrix = _mul(parent, _trs(node.position, node.rotation, node.scale))
            world[id(node)] = matrix
            names.setdefault(node.name, matrix)
            for child in node.children:
                place(child, matrix)

        # A MODEL node stands where the model's own root would: the root takes its transform, the
        # root's children keep theirs. Without a MODEL node the root's own transform is left out:
        # of the 14 parts in the mods measured that use the old `mesh` line and whose root carries
        # one, all 14 fit their stack nodes that way.
        base = _scaled(rescale)
        if ref.root is not None:
            base = _mul(base, ref.root)
        world[id(model.root)] = names.setdefault(model.root.name, base)
        for child in model.root.children:
            place(child, base)

        meshes: list[dict[str, Any]] = []
        draws: list[dict[str, Any]] = []
        blobs: list[bytes] = []
        sought: list[Path] = []  # every texture file the drawn materials may use
        low, high = [math.inf] * 3, [-math.inf] * 3
        used = triangles = size = 0

        def add(buffer: bytes) -> int:
            nonlocal size
            offset = size
            blobs.append(buffer)
            size += len(buffer)
            return offset

        def visit(node: ModelNode) -> None:
            nonlocal used, triangles
            if node.name in ref.hidden or node.tag == "Icon_Only":
                return
            mesh = node.mesh
            if mesh is not None and node.materials and mesh.vertex_count:
                count = mesh.vertex_count
                used += count
                if used > _MAX_VERTICES:
                    raise PreviewError(f"{ref.path.name} has more than {_MAX_VERTICES} vertices")
                matrix = world[id(node)]
                positions, normals = mesh.positions, mesh.normals
                skins = self._skin_matrices(node, names) if node.skinned else None
                if skins is not None:
                    positions, normals = _skin(mesh, skins, matrix)
                    matrix = _IDENTITY
                if len(normals) != 3 * count:
                    normals = array("f", bytes(12 * count))
                uvs = mesh.uvs if len(mesh.uvs) == 2 * count else array("f", bytes(8 * count))
                # The mesh's own box, then the corners of that box where the draw puts them.
                box_low = (min(positions[0::3]), min(positions[1::3]), min(positions[2::3]))
                box_high = (max(positions[0::3]), max(positions[1::3]), max(positions[2::3]))
                for corner in itertools.product(*zip(box_low, box_high)):
                    for axis in range(3):
                        value = (matrix[axis] * corner[0] + matrix[4 + axis] * corner[1]
                                 + matrix[8 + axis] * corner[2] + matrix[12 + axis])
                        low[axis] = min(low[axis], value)
                        high[axis] = max(high[axis], value)
                groups = [_valid_triangles(group, count) for group in mesh.groups]
                block = len(meshes)
                meshes.append({
                    "count": count,
                    "positions": add(positions.tobytes()),
                    "normals": add(normals.tobytes()),
                    "uvs": add(uvs.tobytes()),
                    "groups": [[add(group.tobytes()), len(group)] for group in groups],
                })
                for i, indices in enumerate(groups):
                    if not len(indices):
                        continue
                    index = node.materials[min(i, len(node.materials) - 1)]
                    material = model.materials[index] if 0 <= index < len(model.materials) else None
                    shader = material.shader if material is not None else ""
                    if "Particle" in shader:
                        continue  # an effect mesh, not the part itself
                    drawn = self._material(material)
                    drawn["texture"] = self._texture_id(ref.path, model.textures, ref, material, sought)
                    draws.append({"mesh": block, "group": i, "matrix": [round(v, 7) for v in matrix], "material": drawn})
                    triangles += len(indices) // 3
            for child in node.children:
                visit(child)

        visit(model.root)
        if not draws:
            return None
        header = json.dumps({
            "triangles": triangles,
            "bounds": {"min": low, "max": high},
            "meshes": meshes,
            "draws": draws,
        }, separators=(",", ":")).encode("utf-8")
        header += b" " * (-len(header) % 4)
        packed = _MAGIC + struct.pack("<I", len(header)) + header + b"".join(blobs)
        return packed, [round(v, 5) for v in low], [round(v, 5) for v in high], triangles, tuple(dict.fromkeys(sought))
