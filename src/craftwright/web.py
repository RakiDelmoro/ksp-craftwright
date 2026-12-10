"""The local web app: pick a mission, design the craft, write the script, launch.

Served by :func:`serve` on ``127.0.0.1`` only. It is a browser page because a native window would
need a display; the page calls the same Python the CLI does.

What each action does:

* **Generate** builds the craft with the designer and asks the LLM for the flight script. The
  craft is written to ``out/<name>.craft`` and the script to ``out/<name>.ks``.
* **Install** copies the craft into the save's ``Ships/VAB`` and the script into
  ``<KSP>/Ships/Script/boot/``. This needs a KSP folder on this machine.
* **Launch** connects to the running game over kRPC and calls ``launch_vessel_from_vab``.

``krpc`` is imported only when launching, so the rest of the app works without it.
"""

from __future__ import annotations

import json
import shutil
import threading
import webbrowser
from dataclasses import dataclass
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from . import craft as craftmod
from . import designer, flight, missions, parts
from .llm import Client, LlmError, Provider

__all__ = ["Paths", "App", "serve"]

PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>ksp-craftwright</title>
<style>
  :root { color-scheme: light dark; --fg: CanvasText; --bg: Canvas; --muted: color-mix(in srgb, CanvasText 55%, Canvas);
          --line: color-mix(in srgb, CanvasText 20%, Canvas); --accent: color-mix(in srgb, CanvasText 85%, Canvas); }
  * { box-sizing: border-box; }
  [hidden] { display: none; }
  body { margin: 0; padding: 24px; font: 15px/1.5 system-ui, sans-serif; color: var(--fg); background: var(--bg); }
  main { max-width: 880px; margin: 0 auto; display: grid; gap: 20px; }
  h1 { font-size: 20px; margin: 0; }
  h2 { font-size: 15px; margin: 0 0 8px; }
  p { margin: 0; color: var(--muted); }
  form { display: grid; gap: 12px; }
  .row { display: flex; flex-wrap: wrap; gap: 12px; align-items: end; }
  label { display: grid; gap: 4px; font-size: 13px; color: var(--muted); }
  select, input, button { font: inherit; padding: 7px 10px; border: 1px solid var(--line); border-radius: 6px;
                          background: var(--bg); color: var(--fg); min-width: 0; }
  button { cursor: pointer; background: var(--accent); color: var(--bg); border-color: transparent; }
  button:disabled { opacity: .45; cursor: default; }
  button.ghost { background: transparent; color: var(--fg); border-color: var(--line); }
  section { border: 1px solid var(--line); border-radius: 8px; padding: 14px; display: grid; gap: 10px; }
  pre { margin: 0; padding: 10px; border: 1px solid var(--line); border-radius: 6px; overflow: auto; max-height: 320px;
        font: 13px/1.45 ui-monospace, Menlo, Consolas, monospace; white-space: pre-wrap; }
  table { border-collapse: collapse; width: 100%; font-size: 13px; }
  th, td { text-align: left; padding: 5px 8px; border-bottom: 1px solid var(--line); }
  td.num, th.num { text-align: right; font-variant-numeric: tabular-nums; }
  .status { font-size: 13px; min-height: 1.5em; }
  .status[data-kind="error"] { color: #c0392b; }
  .status[data-kind="ok"] { color: #1e8449; }
  .hint { font-size: 12px; }
</style>
</head>
<body>
<main>
  <header>
    <h1>ksp-craftwright</h1>
    <p>Pick a mission. The program designs the rocket, has the LLM write its kOS flight script, and launches it.</p>
  </header>

  <section>
    <h2>Mission</h2>
    <form id="gen">
      <div class="row">
        <label style="flex:1 1 320px">Mission
          <select id="mission" name="mission"></select>
        </label>
        <label>Crew
          <select id="crew" name="crew"></select>
        </label>
        <button id="go" type="submit">Generate craft and script</button>
      </div>
      <p class="hint" id="summary"></p>
    </form>
    <div class="status" id="genStatus" role="status"></div>
  </section>

  <section id="result" hidden>
    <h2>Design</h2>
    <table id="stages"><thead><tr><th>Stage</th><th>Phases</th><th>Engine</th><th class="num">Tanks</th>
      <th class="num">Δv m/s</th><th class="num">Needed</th><th class="num">TWR</th><th class="num">Wet t</th></tr></thead><tbody></tbody></table>
    <pre id="brief"></pre>
    <h2>Flight script</h2>
    <pre id="script"></pre>
    <div class="status" id="scriptStatus"></div>
  </section>

  <section>
    <h2>Game</h2>
    <form id="launch">
      <div class="row">
        <label style="flex:1 1 320px">KSP folder
          <input id="ksp" name="ksp" type="text" placeholder="C:\\Program Files (x86)\\Steam\\steamapps\\common\\Kerbal Space Program">
        </label>
        <label style="flex:1 1 160px">Save
          <input id="save" name="save" type="text" value="default">
        </label>
        <button id="install" type="button" class="ghost">Install files</button>
        <button id="fly" type="submit">Launch</button>
      </div>
      <p class="hint">Install copies the craft into the save's Ships\\VAB and the script into kOS's boot folder.
        Launch needs kRPC running in the game with “Simulate in Background” on.</p>
    </form>
    <div class="status" id="gameStatus" role="status"></div>
  </section>
</main>
<script>
const $ = (id) => document.getElementById(id);
const say = (el, text, kind) => { el.textContent = text; el.dataset.kind = kind || ""; };

async function api(path, body) {
  const res = await fetch(path, body ? { method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify(body) } : undefined);
  const data = await res.json().catch(() => ({ error: res.statusText }));
  if (!res.ok) throw new Error(data.error || res.statusText);
  return data;
}

async function loadMissions() {
  const { missions, defaults } = await api("/api/missions");
  for (const m of missions) $("mission").add(new Option(m.title, m.id));
  $("mission").value = defaults.mission;
  $("ksp").value = defaults.ksp || "";
  $("save").value = defaults.save || "default";
  syncMission(missions);
}

function syncMission(missions) {
  const m = missions.find((x) => x.id === $("mission").value);
  if (!m) return;
  $("summary").textContent = m.summary + " Estimated Δv " + Math.round(m.delta_v) + " m/s.";
  const crew = $("crew");
  const keep = crew.value;
  crew.replaceChildren(...m.crew.map((c) => new Option(c === 0 ? "Probe" : c + (c === 1 ? " kerbal" : " kerbals"), c)));
  if (keep !== "" && m.crew.includes(Number(keep))) crew.value = keep;
}

$("mission").addEventListener("change", () => syncMission(window.missions || []));

$("gen").addEventListener("submit", async (event) => {
  event.preventDefault();
  say($("genStatus"), "Designing the craft and writing the flight script…");
  $("go").disabled = true;
  try {
    const data = await api("/api/generate", { mission: $("mission").value, crew: Number($("crew").value) });
    $("result").hidden = false;
    const rows = data.stages.map((s) => `<tr><td>${s.name}</td><td>${s.phases.join(", ")}</td><td>${s.engine}</td>
      <td class="num">${s.tanks}</td><td class="num">${Math.round(s.delta_v)}</td><td class="num">${Math.round(s.required)}</td>
      <td class="num">${s.twr.toFixed(2)}</td><td class="num">${s.wet_mass.toFixed(1)}</td></tr>`);
    $("stages").tBodies[0].innerHTML = rows.join("");
    $("brief").textContent = data.brief;
    $("script").textContent = data.script;
    const notes = [...data.warnings, ...data.script_warnings];
    say($("scriptStatus"), notes.length ? notes.join(" | ") : "Script passed the checker with no warnings.", notes.length ? "" : "ok");
    say($("genStatus"), `Wrote ${data.craft_path} and ${data.script_path} (${data.parts} parts, ${data.mass.toFixed(1)} t).`, "ok");
  } catch (err) {
    say($("genStatus"), err.message, "error");
  } finally {
    $("go").disabled = false;
  }
});

$("install").addEventListener("click", async () => {
  say($("gameStatus"), "Copying files…");
  try {
    const data = await api("/api/install", { ksp: $("ksp").value, save: $("save").value });
    say($("gameStatus"), data.message, "ok");
  } catch (err) {
    say($("gameStatus"), err.message, "error");
  }
});

$("launch").addEventListener("submit", async (event) => {
  event.preventDefault();
  say($("gameStatus"), "Launching…");
  $("fly").disabled = true;
  try {
    const data = await api("/api/launch", { ksp: $("ksp").value, save: $("save").value });
    say($("gameStatus"), data.message, "ok");
  } catch (err) {
    say($("gameStatus"), err.message, "error");
  } finally {
    $("fly").disabled = false;
  }
});

window.missions = [];
loadMissions().then(() => api("/api/missions")).then((d) => { window.missions = d.missions; syncMission(d.missions); })
  .catch((err) => say($("genStatus"), err.message, "error"));
</script>
</body>
</html>
"""


@dataclass(slots=True)
class Paths:
    ksp_data: Path  # the copied install: GameData/ and KSP.log
    out: Path  # where generated craft and scripts go
    ksp: Path | None = None  # the real KSP folder, when this machine has it
    save: str = "default"

    def with_defaults(self, ksp: str | None, save: str | None) -> Paths:
        return Paths(self.ksp_data, self.out, Path(ksp) if ksp else self.ksp, save or self.save)


class App:
    """What the page's three actions do. One instance per server."""

    def __init__(self, paths: Paths, provider: Provider | None = None, *, client: Client | None = None) -> None:
        self.paths = paths
        self.provider = provider
        self.client = client  # a ready-made LLM client; otherwise one is built from the provider
        self.catalogue = parts.load(paths.ksp_data)
        self._lock = threading.Lock()
        self._last: tuple[designer.Design, flight.Script] | None = None

    # -- listing ---------------------------------------------------------------------------

    def missions(self) -> dict[str, Any]:
        return {
            "missions": [
                {"id": m.id, "title": m.title, "summary": m.summary, "delta_v": m.total_delta_v,
                 "crew": list(m.crew_options)}
                for m in missions.menu()
            ],
            "defaults": {"mission": missions.menu()[0].id, "ksp": str(self.paths.ksp or ""), "save": self.paths.save},
        }

    # -- generate --------------------------------------------------------------------------

    def generate(self, mission_id: str, crew: int) -> dict[str, Any]:
        if self.client is None:
            if self.provider is None:
                raise LlmError("no LLM is configured; set CRAFTWRIGHT_LLM_MODEL and the provider's key")
            self.client = Client(self.provider)
        try:
            design = designer.design(mission_id, crew, self.catalogue)
        except (designer.DesignError, craftmod.CraftError, KeyError) as exc:
            raise ValueError(str(exc).strip("'")) from exc
        script = flight.write_script(design, self.client)
        with self._lock:
            self.paths.out.mkdir(parents=True, exist_ok=True)
            craft_path = craftmod.write(design.craft, self.paths.out / f"{design.name}.craft", self.catalogue)
            script_path = self.paths.out / f"{design.name}.ks"
            script_path.write_text(script.source, encoding="utf-8", newline="\n")
            self._last = (design, script)
        return {
            "name": design.name,
            "parts": design.part_count,
            "mass": design.total_mass,
            "cost": design.cost,
            "craft_path": str(craft_path),
            "script_path": str(script_path),
            "brief": design.brief(),
            "warnings": design.warnings + design.notes,
            "script": script.source,
            "script_warnings": script.warnings,
            "stages": [
                {"name": s.name, "phases": list(s.phases), "engine": s.engine, "tanks": len(s.tanks),
                 "delta_v": s.delta_v, "required": s.required, "twr": s.twr, "wet_mass": s.wet_mass}
                for s in design.stages
            ],
        }

    # -- install ---------------------------------------------------------------------------

    def _require(self) -> tuple[designer.Design, flight.Script]:
        with self._lock:
            if self._last is None:
                raise ValueError("generate a craft first")
            return self._last

    def install(self, ksp: str | None, save: str | None) -> str:
        design, script = self._require()
        paths = self.paths.with_defaults(ksp, save)
        if paths.ksp is None:
            raise ValueError("set the KSP folder first")
        vab = paths.ksp / "saves" / paths.save / "Ships" / "VAB"
        boot = paths.ksp / "Ships" / "Script" / "boot"
        if not (paths.ksp / "GameData" / "Squad").is_dir():
            raise ValueError(f"{paths.ksp} does not look like a Kerbal Space Program folder")
        vab.mkdir(parents=True, exist_ok=True)
        boot.mkdir(parents=True, exist_ok=True)
        craft_path = vab / f"{design.name}.craft"
        script_path = boot / f"{design.name}.ks"
        craftmod.write(design.craft, craft_path, self.catalogue)
        script_path.write_text(script.source, encoding="utf-8", newline="\n")
        return f"Installed {craft_path} and {script_path}."

    # -- launch ----------------------------------------------------------------------------

    def launch(self, ksp: str | None, save: str | None) -> str:
        design, _ = self._require()
        self.install(ksp, save)
        try:
            import krpc  # type: ignore[import-not-found]
        except ImportError as exc:
            raise ValueError("the krpc package is not installed: pip install 'ksp-craftwright[launcher]'") from exc
        try:
            conn = krpc.connect(name="craftwright")
            conn.space_center.launch_vessel_from_vab(design.name)
        except Exception as exc:  # kRPC raises its own error types
            raise ValueError(f"kRPC could not launch the craft: {exc}") from exc
        return f"Launched {design.name} from the VAB. The kOS boot script starts on the pad."


class _Handler(BaseHTTPRequestHandler):
    app: App
    server_version = "craftwright"

    def log_message(self, fmt: str, *args: Any) -> None:  # keep the console quiet
        return

    def _send(self, status: int, body: bytes, content_type: str) -> None:
        self.send_response(status)
        self.send_header("content-type", content_type)
        self.send_header("content-length", str(len(body)))
        self.send_header("cache-control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, status: int, payload: dict[str, Any]) -> None:
        self._send(status, json.dumps(payload).encode("utf-8"), "application/json; charset=utf-8")

    def do_GET(self) -> None:  # noqa: N802
        path = urlparse(self.path).path
        if path == "/":
            self._send(HTTPStatus.OK, PAGE.encode("utf-8"), "text/html; charset=utf-8")
        elif path == "/api/missions":
            self._json(HTTPStatus.OK, self.app.missions())
        else:
            self._json(HTTPStatus.NOT_FOUND, {"error": "not found"})

    def do_POST(self) -> None:  # noqa: N802
        path = urlparse(self.path).path
        length = int(self.headers.get("content-length") or 0)
        try:
            body = json.loads(self.rfile.read(length) or b"{}")
        except ValueError:
            self._json(HTTPStatus.BAD_REQUEST, {"error": "the request body is not JSON"})
            return
        actions = {
            "/api/generate": lambda: self.app.generate(str(body.get("mission", "")), int(body.get("crew", 0))),
            "/api/install": lambda: {"message": self.app.install(body.get("ksp"), body.get("save"))},
            "/api/launch": lambda: {"message": self.app.launch(body.get("ksp"), body.get("save"))},
        }
        action = actions.get(path)
        if action is None:
            self._json(HTTPStatus.NOT_FOUND, {"error": "not found"})
            return
        try:
            self._json(HTTPStatus.OK, action())
        except (ValueError, LlmError, flight.ScriptError) as exc:
            self._json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
        except Exception as exc:  # a bug: say so rather than dropping the connection
            self._json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": f"{type(exc).__name__}: {exc}"})


def serve(app: App, *, port: int = 8765, open_browser: bool = True) -> None:
    """Serve the app on ``127.0.0.1:port`` until interrupted."""
    handler = type("_BoundHandler", (_Handler,), {"app": app})
    server = ThreadingHTTPServer(("127.0.0.1", port), handler)
    url = f"http://127.0.0.1:{port}/"
    print(f"craftwright is at {url}  (Ctrl+C to stop)", flush=True)
    if open_browser:
        threading.Timer(0.5, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


def copy_install(paths: Paths, design: designer.Design, script: flight.Script) -> tuple[Path, Path]:  # pragma: no cover
    """Copy a design into a KSP folder (used by the CLI's ``install`` command)."""
    app = App.__new__(App)
    app.paths = paths
    app.catalogue = parts.load(paths.ksp_data)
    app._lock = threading.Lock()
    app._last = (design, script)
    message = app.install(None, None)
    vab = paths.ksp / "saves" / paths.save / "Ships" / "VAB"  # type: ignore[union-attr]
    return vab / f"{design.name}.craft", paths.ksp / "Ships" / "Script" / "boot" / f"{design.name}.ks"  # type: ignore[union-attr]
