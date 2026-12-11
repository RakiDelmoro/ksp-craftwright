"""The command line: each subcommand's wiring, against the same synthetic install as the other tests."""

from __future__ import annotations

from pathlib import Path
from typing import Callable

import pytest

from craftwright import cli, missions, parts
from craftwright.designtools import Bench
from conftest import LANDER

Install = Callable[[], Path]

_NO_LLM = ("CRAFTWRIGHT_LLM_MODEL", "CRAFTWRIGHT_LLM_PROVIDER", "CRAFTWRIGHT_LLM_BASE_URL",
           "CRAFTWRIGHT_LLM_API_KEY", "OPENAI_API_KEY", "ANTHROPIC_API_KEY")


def test_missions_lists_every_preset(capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["missions"]) == 0
    out = capsys.readouterr().out
    assert [line.split()[0] for line in out.splitlines()[1:]] == [m.id for m in missions.menu()]


def test_catalogue_reads_an_install(install: Install, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    base = install()
    out = tmp_path / "out"
    assert cli.main(["--ksp-data", str(base), "--out", str(out), "catalogue"]) == 0
    printed = capsys.readouterr()
    assert printed.out.startswith("16 parts from KSP unknown (not checked against a KSP.log) -> ")
    assert printed.err == ""
    assert sorted(parts.Catalogue.load(out / "catalogue.json").parts) == sorted(parts.load(base).parts)


def test_check_passes_a_built_craft_and_fails_a_broken_one(
    install: Install, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    base = install()
    bench = Bench(parts.load(base), missions.preset("lko_propulsive"), 1, tmp_path / "out")
    report = bench.call("build", {"design": LANDER, "name": "Test Rocket"})
    assert report["ok"], report["problems"]
    path = Path(report["craft_path"])

    assert cli.main(["--ksp-data", str(base), "check", str(path)]) == 0
    assert "Test Rocket: 18 parts, 2 stages" in capsys.readouterr().out

    broken = tmp_path / "broken.craft"
    broken.write_text(path.read_text(encoding="utf-8").replace("part = pod_", "part = ghost_", 1), encoding="utf-8")
    assert cli.main(["--ksp-data", str(base), "check", str(broken)]) == 1
    assert "unknown part 'ghost'" in capsys.readouterr().out


def test_design_without_an_llm_is_an_error(
    install: Install, tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    for name in _NO_LLM:
        monkeypatch.delenv(name, raising=False)
    assert cli.main(["--ksp-data", str(install()), "--out", str(tmp_path / "out"), "design", "lko"]) == 1
    assert "error: CRAFTWRIGHT_LLM_MODEL is not set" in capsys.readouterr().err
    assert not (tmp_path / "out").exists()


def test_design_stops_before_the_llm_when_the_crew_is_wrong(
    install: Install, tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("CRAFTWRIGHT_LLM_MODEL", "stub-model")  # the check comes before the first request
    args = ["--ksp-data", str(install()), "--out", str(tmp_path / "out"), "design", "lko", "--crew", "2"]
    assert cli.main(args) == 1
    assert "error: Low Kerbin orbit takes 0 or 1 or 3 kerbals, not 2" in capsys.readouterr().err


def test_design_needs_a_parts_list(tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CRAFTWRIGHT_LLM_MODEL", "stub-model")
    assert cli.main(["--ksp-data", str(tmp_path / "nowhere"), "--out", str(tmp_path / "out"), "design", "lko"]) == 1
    err = capsys.readouterr().err  # read once: a second read returns nothing
    assert "error: " in err and "GameData is not a directory" in err
    assert not (tmp_path / "out").exists()


def test_design_rejects_an_unknown_mission(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exit_info:
        cli.main(["design", "pluto"])
    assert exit_info.value.code == 2
    assert "invalid choice" in capsys.readouterr().err


def test_design_has_a_turn_limit_option() -> None:
    args = cli.build_parser().parse_args(["design", "lko", "--crew", "0", "--max-turns", "5"])
    assert (args.mission, args.crew, args.max_turns) == ("lko", 0, 5)
