"""The command line: each subcommand's wiring, against the same synthetic install as the other tests."""

from __future__ import annotations

from pathlib import Path
from typing import Callable

import pytest

from craftwright import cli, flighttools, missions, parts, settings
from craftwright.designtools import Bench
from conftest import LANDER, FakeGame, Scripted

Install = Callable[[], Path]

FLIGHT = [("status", {}), ("end_flight", {"reason": "done"})]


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


def test_design_without_a_key_is_an_error(
    install: Install, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert cli.main(["--ksp-data", str(install()), "--out", str(tmp_path / "out"), "design", "lko"]) == 1
    err = capsys.readouterr().err
    assert "error: no API key" in err
    assert str(tmp_path / "home" / "ppq-key.txt") in err  # it says where the key belongs
    assert not (tmp_path / "out").exists()


def test_design_stops_before_the_key_when_the_crew_is_wrong(
    install: Install, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    args = ["--ksp-data", str(install()), "--out", str(tmp_path / "out"), "design", "lko", "--crew", "2"]
    assert cli.main(args) == 1
    assert "error: Low Kerbin orbit takes 0 or 1 or 3 kerbals, not 2" in capsys.readouterr().err


def test_design_needs_a_parts_list(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["--ksp-data", str(tmp_path / "nowhere"), "--out", str(tmp_path / "out"), "design", "lko"]) == 1
    err = capsys.readouterr().err  # read once: a second read returns nothing
    assert "error: " in err and "GameData is not a directory" in err
    assert not (tmp_path / "out").exists()


def test_a_broken_settings_file_stops_the_command(
    install: Install, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    home = tmp_path / "home"
    home.mkdir()
    (home / "settings.json").write_text("{not json", encoding="utf-8")
    assert cli.main(["--home", str(home), "--ksp-data", str(install()), "catalogue"]) == 1
    err = capsys.readouterr().err
    assert "error: " in err and str(home / "settings.json") in err


def test_fly_attaches_to_the_pad_and_lets_the_llm_fly(
    install: Install, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    base = install()
    bench = Bench(parts.load(base), missions.preset("lko_propulsive"), 1, tmp_path / "out")
    report = bench.call("build", {"design": LANDER, "name": "Test Rocket"})
    assert report["ok"], report["problems"]
    fake = FakeGame()
    fake.conn.space_center.active_vessel.name = "Test Rocket"  # the craft on the pad
    client = Scripted(FLIGHT)

    class Store:
        def load(self) -> settings.Settings:
            return settings.Settings(krpc="127.0.0.1:50000")

        def client(self) -> Scripted:
            return client

    monkeypatch.setattr(cli, "_store", lambda args: Store())
    monkeypatch.setattr(flighttools, "Session", lambda connect: fake.session)
    monkeypatch.setattr(flighttools, "connect_to", lambda server: (lambda: fake.conn))

    args = ["--ksp-data", str(base), "--out", str(tmp_path / "out"),
            "fly", "lko_propulsive", "--name", "Test Rocket"]
    assert cli.main(args) == 0
    printed = capsys.readouterr().out
    assert "flew Test Rocket" in printed and "ended: done" in printed
    assert [entry["tool"] for entry in client.plan] == []  # every scripted turn was used


def test_fly_refuses_a_pad_craft_with_another_name(
    install: Install, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    base = install()
    bench = Bench(parts.load(base), missions.preset("lko_propulsive"), 1, tmp_path / "out")
    assert bench.call("build", {"design": LANDER, "name": "Test Rocket"})["ok"]
    fake = FakeGame()  # its vessel is called "Test Craft"
    client = Scripted(FLIGHT)

    class Store:
        def load(self) -> settings.Settings:
            return settings.Settings(krpc="127.0.0.1:50000")

        def client(self) -> Scripted:
            return client

    monkeypatch.setattr(cli, "_store", lambda args: Store())
    monkeypatch.setattr(flighttools, "Session", lambda connect: fake.session)
    monkeypatch.setattr(flighttools, "connect_to", lambda server: (lambda: fake.conn))

    args = ["--ksp-data", str(base), "--out", str(tmp_path / "out"),
            "fly", "lko_propulsive", "--name", "Test Rocket"]
    assert cli.main(args) == 1
    assert "not 'Test Rocket'" in capsys.readouterr().err
    assert client.plan == FLIGHT  # the LLM was never asked


def test_fly_names_the_craft_file_it_could_not_read(
    install: Install, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    base = ["--ksp-data", str(install()), "--out", str(tmp_path / "out"), "fly", "lko", "--name", "Absent"]
    assert cli.main(base) == 1
    err = capsys.readouterr().err
    assert "error: " in err and "Absent.craft" in err and "design the craft first" in err


def test_design_rejects_an_unknown_mission(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exit_info:
        cli.main(["design", "pluto"])
    assert exit_info.value.code == 2
    assert "invalid choice" in capsys.readouterr().err


def test_design_has_a_turn_limit_option() -> None:
    args = cli.build_parser().parse_args(["design", "lko", "--crew", "0", "--max-turns", "5"])
    assert (args.mission, args.crew, args.max_turns) == ("lko", 0, 5)


def test_design_takes_a_name_and_checks_it_before_the_key(
    install: Install, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    args = cli.build_parser().parse_args(["design", "lko", "--name", "My Orbiter"])
    assert args.name == "My Orbiter"
    assert cli.build_parser().parse_args(["design", "lko"]).name == ""

    base = ["--ksp-data", str(install()), "--out", str(tmp_path / "out"), "design", "lko"]
    assert cli.main([*base, "--name", "out/../escape"]) == 1  # no key is saved, but the name is wrong first
    assert "cannot be used" in capsys.readouterr().err
    assert not (tmp_path / "out").exists()
