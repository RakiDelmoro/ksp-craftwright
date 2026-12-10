"""Command line: ``craftwright catalogue | missions | design | script | check | serve``."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from . import craft as craftmod
from . import designer, flight, missions, parts, web
from .llm import Client, LlmError, Provider

__all__ = ["main"]


def _paths(args: argparse.Namespace) -> web.Paths:
    ksp = getattr(args, "ksp", None) or os.environ.get("CRAFTWRIGHT_KSP")
    save = getattr(args, "save", None) or os.environ.get("CRAFTWRIGHT_SAVE") or "default"
    return web.Paths(Path(args.ksp_data), Path(args.out), Path(ksp) if ksp else None, save)


def _provider() -> Provider:
    return Provider.from_env()


def _cmd_catalogue(args: argparse.Namespace) -> int:
    paths = _paths(args)
    cat = parts.load(paths.ksp_data)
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


def _design(args: argparse.Namespace, *, with_script: bool) -> int:
    paths = _paths(args)
    cat = parts.load(paths.ksp_data)
    d = designer.design(args.mission, args.crew, cat)
    print(d.summary())
    paths.out.mkdir(parents=True, exist_ok=True)
    craft_path = craftmod.write(d.craft, paths.out / f"{d.name}.craft", cat)
    print(f"\nwrote {craft_path}")
    if with_script:
        script = flight.write_script(d, Client(_provider()))
        script_path = paths.out / f"{d.name}.ks"
        script_path.write_text(script.source, encoding="utf-8", newline="\n")
        print(f"wrote {script_path} ({script.attempts} attempt{'s' if script.attempts > 1 else ''})")
        for w in script.warnings:
            print(f"warning: {w}")
    return 0


def _cmd_design(args: argparse.Namespace) -> int:
    return _design(args, with_script=False)


def _cmd_script(args: argparse.Namespace) -> int:
    return _design(args, with_script=True)


def _cmd_check(args: argparse.Namespace) -> int:
    paths = _paths(args)
    cat = parts.load(paths.ksp_data)
    c = craftmod.read(Path(args.file).read_text(encoding="utf-8-sig", errors="replace"))
    problems = craftmod.check(c, cat)
    print(f"{c.name}: {len(c.parts)} parts, {c.stage_count()} stages")
    for p in problems:
        print(f"problem: {p}")
    return 1 if problems else 0


def _cmd_serve(args: argparse.Namespace) -> int:
    paths = _paths(args)
    provider = None
    try:
        provider = _provider()
    except LlmError as exc:
        print(f"warning: {exc}; the page will design craft but cannot write flight scripts", file=sys.stderr)
    web.serve(web.App(paths, provider), port=args.port, open_browser=not args.no_browser)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="craftwright", description=__doc__.splitlines()[0])
    parser.add_argument("--ksp-data", default="ksp-data", help="the copied install (GameData/ and KSP.log)")
    parser.add_argument("--out", default="out", help="where generated files go")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("catalogue", help="read the install and write out/catalogue.json").set_defaults(run=_cmd_catalogue)
    sub.add_parser("missions", help="list the mission presets").set_defaults(run=_cmd_missions)

    for name, fn, help_text in (("design", _cmd_design, "design a craft and write the .craft file"),
                                ("script", _cmd_script, "design a craft and have the LLM write its kOS script")):
        p = sub.add_parser(name, help=help_text)
        p.add_argument("mission", choices=[m.id for m in missions.menu()])
        p.add_argument("--crew", type=int, default=1, help="0 for a probe")
        p.set_defaults(run=fn)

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
    except (designer.DesignError, craftmod.CraftError, flight.ScriptError, LlmError, FileNotFoundError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
