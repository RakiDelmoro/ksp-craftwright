"""Command line: ``craftwright catalogue | missions | design | fly | check | serve``."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from . import agent, craft as craftmod, designtools, flighttools, missions, parts, settings, web
from .llm import LlmError

__all__ = ["main"]


def _store(args: argparse.Namespace) -> settings.Store:
    return settings.Store(Path(args.home))


def _paths(args: argparse.Namespace) -> web.Paths:
    saved = _store(args).load()
    ksp = getattr(args, "ksp", None) or os.environ.get("CRAFTWRIGHT_KSP") or saved.ksp
    save = getattr(args, "save", None) or os.environ.get("CRAFTWRIGHT_SAVE") or saved.save
    return web.Paths(Path(args.ksp_data), Path(args.out), Path(ksp) if ksp else None, save)


def _catalogue(args: argparse.Namespace) -> parts.Catalogue:
    """The parts the page would use: the KSP folder's when one is set, else the copied install."""
    paths = _paths(args)
    try:
        return parts.load(web.parts_folder(paths))
    except FileNotFoundError as exc:
        raise FileNotFoundError(
            f"{exc}; set the KSP folder (--ksp or CRAFTWRIGHT_KSP, or the page's Save settings) "
            f"or put a copy of the install in {paths.ksp_data}"
        ) from exc


def _cmd_catalogue(args: argparse.Namespace) -> int:
    paths = _paths(args)
    cat = _catalogue(args)
    paths.out.mkdir(parents=True, exist_ok=True)
    target = paths.out / "catalogue.json"
    cat.save(target)
    print(f"{len(cat.parts)} parts from KSP {cat.ksp_version or 'unknown'}"
          f"{'' if cat.verified else ' (not checked against a KSP.log)'} -> {target}")
    for w in cat.warnings:
        print(f"warning: {w}")
    return 0


def _cmd_missions(args: argparse.Namespace) -> int:
    print(f"{'id':<16} {'title':<34} {'delta-v':>8}  landing")
    for m in missions.menu():
        print(f"{m.id:<16} {m.title:<34} {m.total_delta_v:>8.0f}  {m.landing}")
    return 0


def _cmd_design(args: argparse.Namespace) -> int:
    paths = _paths(args)
    cat = _catalogue(args)
    agent.check(args.mission, args.crew, args.name)  # before anything is created or asked
    client = _store(args).client()
    paths.out.mkdir(parents=True, exist_ok=True)
    session = agent.run(
        args.mission, args.crew, cat, client, paths.out,
        max_turns=args.max_turns, name=args.name, on_event=lambda line: print(line, flush=True),
    )
    print()
    print(session.report())
    return 0


def _cmd_fly(args: argparse.Namespace) -> int:
    paths = _paths(args)
    agent.check(args.mission, args.crew, args.name)  # before anything is read or connected
    cat = _catalogue(args)
    path = paths.out / f"{args.name}.craft"
    try:
        text = path.read_text(encoding="utf-8-sig", errors="replace")
    except OSError as exc:
        raise FileNotFoundError(f"{path} could not be read ({exc}); design the craft first") from exc
    c = craftmod.read(text)
    problems = craftmod.check(c, cat)
    if problems:
        raise craftmod.CraftError("; ".join(problems))
    store = _store(args)
    client = store.client()
    session = flighttools.Session(flighttools.connect_to(store.load().krpc))
    if args.launch:  # from the save's VAB: the craft must already be installed there
        try:
            session.launch(args.name)
        except BaseException:
            session.close()
            raise
    flown = agent.fly(args.mission, args.crew, args.name, designtools.staging_table(c, cat), client, session,
                      max_turns=args.max_turns, on_event=lambda line: print(line, flush=True), pause=args.pause)
    if not flown.vessel:  # the pad held no vessel, or one with another name: nothing was flown
        raise flighttools.FlightError(flown.ended or "there was no vessel to fly")
    print()
    print(flown.report())
    return 0


def _cmd_check(args: argparse.Namespace) -> int:
    cat = _catalogue(args)
    c = craftmod.read(Path(args.file).read_text(encoding="utf-8-sig", errors="replace"))
    problems = craftmod.check(c, cat)
    print(f"{c.name}: {len(c.parts)} parts, {c.stage_count()} stages")
    for p in problems:
        print(f"problem: {p}")
    return 1 if problems else 0


def _cmd_serve(args: argparse.Namespace) -> int:
    try:
        web.serve(web.App(_paths(args), _store(args)), port=args.port, open_browser=not args.no_browser)
    except OSError as exc:  # the port is taken by something else
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


def build_parser() -> argparse.ArgumentParser:
    home = settings.default_home()  # beside the executable, or the current folder from source
    parser = argparse.ArgumentParser(prog="craftwright", description=__doc__.splitlines()[0])
    parser.add_argument("--ksp-data", default=str(home / "ksp-data"),
                        help="a copy of the install (GameData/ and KSP.log), used when no KSP folder is set")
    parser.add_argument("--out", default=str(home / "out"), help="where generated files go")
    parser.add_argument("--home", default=str(home),
                        help=f"where {settings.SETTINGS_FILE} and {settings.KEY_FILE} live")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("catalogue", help="read the install and write out/catalogue.json").set_defaults(run=_cmd_catalogue)
    sub.add_parser("missions", help="list the mission presets").set_defaults(run=_cmd_missions)

    p = sub.add_parser("design", help="have the LLM design a craft for a mission and write its .craft file")
    p.add_argument("mission", choices=[m.id for m in missions.menu()])
    p.add_argument("--crew", type=int, default=1, help="0 for a probe")
    p.add_argument("--max-turns", type=int, default=agent.MAX_TURNS, help="how many LLM turns to allow")
    p.add_argument("--name", default="", help="the craft's name and its file's name; default lets the LLM name it")
    p.set_defaults(run=_cmd_design)

    p = sub.add_parser("fly", help="have the LLM fly a craft already on the pad, or launch it from the VAB first")
    p.add_argument("mission", choices=[m.id for m in missions.menu()])
    p.add_argument("--name", required=True, help="the craft's name; its file is out/<name>.craft")
    p.add_argument("--crew", type=int, default=1, help="0 for a probe")
    p.add_argument("--launch", action="store_true",
                   help="put the craft from the save's VAB on the pad instead of flying the one already there")
    p.add_argument("--pause", action="store_true",
                   help="pause the game while the LLM thinks; default is real time")
    p.add_argument("--max-turns", type=int, default=agent.MAX_FLIGHT_TURNS, help="how many LLM turns to allow")
    p.set_defaults(run=_cmd_fly)

    p = sub.add_parser("check", help="statically check a .craft file against the catalogue")
    p.add_argument("file")
    p.set_defaults(run=_cmd_check)

    p = sub.add_parser("serve", help="run the local web page")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--ksp", help="the KSP folder on this machine (or set CRAFTWRIGHT_KSP)")
    p.add_argument("--save", help="the save to install into (or set CRAFTWRIGHT_SAVE)")
    p.add_argument("--no-browser", action="store_true", help="do not open a browser tab")
    p.set_defaults(run=_cmd_serve)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return int(args.run(args))
    except (agent.AgentError, craftmod.CraftError, flighttools.FlightError, LlmError, settings.SettingsError,
            FileNotFoundError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
