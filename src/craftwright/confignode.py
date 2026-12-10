"""KSP ConfigNode text format (``.cfg``, ``.craft``, save files): parser and writer.

What KSP's own reader accepts, and this module with it:

* ``NAME`` opens a node; its ``{`` may sit on the same line or the next one.
* ``key = value`` splits on the first ``=``; the value keeps every later ``=``.
* ``//`` starts a comment anywhere on a line.
* Whitespace is insignificant; files are tab-indented by the game.

A document is a :class:`Node` with an empty name holding the top-level values and
nodes, which is what a ``.craft`` file is.
"""

from __future__ import annotations

from dataclasses import dataclass, field

__all__ = ["ConfigNodeError", "Node", "parse", "dumps"]


class ConfigNodeError(ValueError):
    """The text is not a well-formed ConfigNode document."""


@dataclass(slots=True)
class Node:
    """One ConfigNode: ordered ``values`` and ordered child ``nodes``.

    Values are kept as raw strings. KSP parses them per field (``Vector3`` as
    ``x,y,z``, ``Quaternion`` as ``x,y,z,w``, booleans as ``True``/``False``),
    so converting here would lose the game's own spelling.
    """

    name: str
    values: list[tuple[str, str]] = field(default_factory=list)
    nodes: list[Node] = field(default_factory=list)

    def get(self, key: str, default: str | None = None) -> str | None:
        """First value of ``key``, or ``default``."""
        for k, v in self.values:
            if k == key:
                return v
        return default

    def get_all(self, key: str) -> list[str]:
        """Every value of ``key``, in file order."""
        return [v for k, v in self.values if k == key]

    def has(self, key: str) -> bool:
        return any(k == key for k, _ in self.values)

    def child(self, name: str) -> Node | None:
        """First child node named ``name``, or ``None``."""
        for n in self.nodes:
            if n.name == name:
                return n
        return None

    def children(self, name: str) -> list[Node]:
        """Every child node named ``name``, in file order."""
        return [n for n in self.nodes if n.name == name]

    def set(self, key: str, value: str) -> None:
        """Replace the first value of ``key``, or append it."""
        for i, (k, _) in enumerate(self.values):
            if k == key:
                self.values[i] = (key, value)
                return
        self.values.append((key, value))

    def add(self, key: str, value: str) -> None:
        """Append a value, keeping any existing ones (KSP repeats keys)."""
        self.values.append((key, value))

    def remove(self, key: str) -> None:
        self.values = [(k, v) for k, v in self.values if k != key]

    def copy(self) -> Node:
        return Node(self.name, list(self.values), [n.copy() for n in self.nodes])


def _strip_comment(line: str) -> str:
    cut = line.find("//")
    return line if cut < 0 else line[:cut]


_AFTER_BRACE = " \t,;"  # what may sit between two closing braces on one line


def _drop_pending(pending: str | None, lineno: int, strict: bool) -> None:
    """A NAME that never got its ``{``. The game discards it; strict mode rejects it."""
    if pending is not None and strict:
        raise ConfigNodeError(f"line {lineno}: node {pending!r} was never opened")


def parse(text: str, *, strict: bool = False) -> Node:
    """Parse ConfigNode text into a document node (name ``""``).

    A node is attached to its parent when its closing brace is read, so anything
    left open at the end is dropped, as the game drops it.

    Stock files contain three things a strict grammar rejects and the game
    tolerates: ``},`` (a closing brace followed by a comma), two closing braces
    on one line, and a NAME with no ``{`` (``fxOriginalOffset`` in the Mainsail).
    Default (lenient) mode reads them as the game does, which is what reading
    an install's files requires; it also ignores a ``{`` or ``}`` with nothing to
    match, as the game does. ``strict=True`` rejects all of these, and is what
    this project's own output is checked with.

    A byte-order mark at the start of a line is dropped (many stock configs begin
    with one); anywhere else it is kept, as the game keeps it.
    """
    root = Node("")
    open_nodes: list[Node] = [root]  # innermost last; the root is never closed
    pending: str | None = None  # a NAME seen without its `{` yet
    for lineno, raw in enumerate(text.splitlines(), 1):
        line = _strip_comment(raw.removeprefix("\ufeff")).strip()
        if not line:
            continue
        if line.startswith("}"):
            if strict and line != "}":
                raise ConfigNodeError(f"line {lineno}: only one '}}' per line, nothing after it: {line!r}")
            _drop_pending(pending, lineno, strict)
            pending = None
            rest = line
            while rest.startswith("}"):
                if len(open_nodes) == 1:
                    if strict:
                        raise ConfigNodeError(f"line {lineno}: '}}' with no open node")
                    break
                closed = open_nodes.pop()
                open_nodes[-1].nodes.append(closed)
                rest = rest[1:].lstrip(_AFTER_BRACE)
            if rest:
                if strict:
                    raise ConfigNodeError(f"line {lineno}: text after '}}': {rest!r}")
                pending = rest
        elif "=" in line:
            _drop_pending(pending, lineno, strict)
            pending = None
            key, _, value = line.partition("=")
            open_nodes[-1].values.append((key.strip(), value.strip()))
        elif line == "{" or line.endswith("{"):
            if line == "{":
                # `NAME` on its own line, `{` on the next: how the game writes it.
                if pending is None:
                    if strict:
                        raise ConfigNodeError(f"line {lineno}: '{{' without a node name")
                    continue
                name = pending
            else:
                _drop_pending(pending, lineno, strict)
                name = line[:-1].strip()
            open_nodes.append(Node(name))
            pending = None
        else:
            _drop_pending(pending, lineno, strict)
            pending = line
    if strict:
        if pending is not None:
            raise ConfigNodeError(f"node {pending!r} was never opened")
        if len(open_nodes) != 1:
            raise ConfigNodeError(f"{len(open_nodes) - 1} node(s) left unclosed")
    return root


def _emit(node: Node, depth: int, out: list[str]) -> None:
    pad = "\t" * depth
    inner = pad + "\t"
    if node.name:
        out.append(pad + node.name)
        out.append(pad + "{")
        depth += 1
        pad, inner = inner, inner + "\t"
    for key, value in node.values:
        # The game writes `key = ` with a trailing space for an empty value.
        out.append(f"{pad}{key} = {value}" if value else f"{pad}{key} = ")
    for child in node.nodes:
        _emit(child, depth, out)
    if node.name:
        out.append(pad[:-1] + "}")


def dumps(node: Node) -> str:
    """Render a node tree the way the game writes it: tab-indented, newline-terminated."""
    out: list[str] = []
    _emit(node, 0, out)
    return "\n".join(out) + "\n"
