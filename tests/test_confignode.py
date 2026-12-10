"""ConfigNode text format: what the game writes, and what it tolerates."""

from __future__ import annotations

import random
import string

import pytest

from craftwright.confignode import ConfigNodeError, Node, dumps, parse

GAME_STYLE = """\
ship = Test
version = 1.12.5
PART
{
\tpart = mk1pod.v2_4294466236
\tpos = 0,15,0
\tattN = bottom,fuelTank_1_0|-0.405|0_0|-1|0_0|-0.405|0_0|-1|0
\tMODULE
\t{
\t\tname = ModuleCommand
\t}
\tEVENTS
\t{
\t}
}
"""


def test_parses_what_the_game_writes() -> None:
    doc = parse(GAME_STYLE)
    assert doc.get("ship") == "Test"
    assert doc.get("version") == "1.12.5"
    part = doc.child("PART")
    assert part is not None
    assert part.get("part") == "mk1pod.v2_4294466236"
    assert part.get("pos") == "0,15,0"
    assert part.get_all("attN") == ["bottom,fuelTank_1_0|-0.405|0_0|-1|0_0|-0.405|0_0|-1|0"]
    assert [n.name for n in part.nodes] == ["MODULE", "EVENTS"]
    assert part.child("MODULE").get("name") == "ModuleCommand"  # type: ignore[union-attr]


def test_value_keeps_every_equals_sign_after_the_first() -> None:
    doc = parse("key = a = b = c\n")
    assert doc.get("key") == "a = b = c"


def test_comment_runs_to_end_of_line() -> None:
    doc = parse("title = #autoLOC_500406 //#autoLOC_500406 = J-404\nmass = 1.2 // tonnes\n")
    assert doc.get("title") == "#autoLOC_500406"
    assert doc.get("mass") == "1.2"


def test_brace_on_the_same_line_as_the_name() -> None:
    doc = parse("A {\n\tb = 1\n}\n")
    assert doc.child("A").get("b") == "1"  # type: ignore[union-attr]


def test_empty_value_keeps_its_key() -> None:
    text = dumps(parse("description = \n"))
    assert text == "description = \n"
    assert parse(text).get("description") == ""


def test_repeated_keys_are_all_kept() -> None:
    doc = parse("link = a\nlink = b\n")
    assert doc.get_all("link") == ["a", "b"]
    assert doc.get("link") == "a"


@pytest.mark.parametrize(
    "text",
    [
        "A\n{\n\tweightedColor\n\t{\n\t\tx = 1\n\t},\n}\n",  # a closing brace followed by a comma
        "A\n{\n\tB\n\t{\n\t}\t}\n",  # two closing braces on one line
        "PART\n{\n\tfxOriginalOffset\n\tname = x\n}\n",  # a name with no brace
        "A\n{\n\tB\n\t{\n",  # never closed
    ],
)
def test_lenient_mode_reads_what_the_game_tolerates(text: str) -> None:
    parse(text)  # must not raise


def test_lenient_mode_drops_what_the_game_drops() -> None:
    # `fxOriginalOffset` has no brace, so the game discards it and its value joins the module.
    doc = parse("PART\n{\n\tfxOriginalOffset\n\tname = x\n}\n")
    assert doc.child("PART").get("name") == "x"  # type: ignore[union-attr]


@pytest.mark.parametrize(
    "text",
    [
        "A\n{\n\tweightedColor\n\t{\n\t\tx = 1\n\t},\n}\n",
        "A\n{\n\tB\n\t{\n\t}\t}\n",
        "PART\n{\n\tfxOriginalOffset\n\tname = x\n}\n",
        "A\n{\n\tB\n\t{\n",
        "}\n",
        "{\n",
        "A\n{\n}\n}\n",
    ],
)
def test_strict_mode_rejects_them(text: str) -> None:
    with pytest.raises(ConfigNodeError):
        parse(text, strict=True)


def test_lenient_mode_ignores_braces_with_nothing_to_match() -> None:
    assert parse("}\n").nodes == []
    assert parse("{\n").nodes == []
    assert [n.name for n in parse("A\n{\n}\n}\nB\n{\n}\n").nodes] == ["A", "B"]


def test_own_output_is_strict_clean_and_stable() -> None:
    doc = parse(GAME_STYLE)
    once = dumps(doc)
    assert parse(once, strict=True) == doc
    assert dumps(parse(once)) == once


def test_own_output_uses_the_games_layout() -> None:
    assert dumps(parse(GAME_STYLE)) == GAME_STYLE


def test_bom_and_crlf_are_accepted() -> None:
    doc = parse("\ufeffship = Test\r\nPART\r\n{\r\n\tpos = 0,15,0\r\n}\r\n")
    assert doc.get("ship") == "Test"
    assert doc.child("PART").get("pos") == "0,15,0"  # type: ignore[union-attr]


def test_node_editing() -> None:
    n = Node("PART")
    n.set("a", "1")
    n.set("a", "2")
    n.add("a", "3")
    assert n.get_all("a") == ["2", "3"]
    assert n.get("missing", "fallback") == "fallback"
    n.remove("a")
    assert not n.has("a")
    assert n.copy() == n and n.copy() is not n


def test_fuzz_round_trip_never_raises_in_lenient_mode() -> None:
    rng = random.Random(20261210)
    alphabet = string.ascii_letters + string.digits + " \t\n{}=,|.-//\ufeff"
    for _ in range(3000):
        text = "".join(rng.choice(alphabet) for _ in range(rng.randint(0, 120)))
        doc = parse(text)
        assert parse(dumps(doc)) == doc
