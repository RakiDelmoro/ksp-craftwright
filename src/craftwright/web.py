"""The local web app: pick a mission, the LLM designs the craft, then the LLM flies it in the game.

Served by :func:`serve` on ``127.0.0.1`` only. It is a browser page because a native window would
need a display; the page calls the same Python the CLI does.

What each action does:

* **Generate** lets the LLM design the craft with the design tools (:mod:`craftwright.agent`). The
  run takes minutes, so it happens in a background thread and the page polls ``/api/job`` for what
  the LLM is doing. The craft is written to ``out/<name>.craft``.
* **Install** copies that file into the save's ``Ships/VAB``. This needs a KSP folder on this
  machine.
* **Launch and fly** installs, asks the running game (over kRPC) to put the craft on the pad, and
  lets the LLM fly it with the flight tools. The flight is a background thread too; the page polls
  ``/api/flight``. **Fly the pad** does the same for a craft the player has already launched.
* **Stop** ends the flight at the next turn. Whatever ends a flight, the vessel is left with its
  engine off and SAS holding.
* **Save** (the LLM section) stores the PPQ API key and the model. The model list is PPQ's own,
  fetched live; the key goes to a file and is never sent back to the page.

The parts are read from the KSP folder the page is told about (``GameData`` and ``KSP.log`` are
both there), or from a copied ``ksp-data`` folder when no KSP folder is set.

``krpc`` is imported only when the game is contacted, so the rest of the app works without it.
"""

from __future__ import annotations

import json
import os
import shutil
import signal
import threading
import urllib.request
import webbrowser
from dataclasses import asdict, dataclass, field
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable
from urllib.parse import urlparse

from . import agent, flighttools, missions, parts, settings
from .llm import Client, LlmError, Model, list_models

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
  ol { margin: 0; padding-left: 20px; font-size: 13px; }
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
    <p>Pick a mission. An LLM designs the rocket with the tools this program gives it, the program writes the
      craft file, and Launch puts the craft on the pad and lets the LLM fly it.</p>
  </header>

  <section>
    <h2>LLM</h2>
    <form id="llm">
      <div class="row">
        <label style="flex:1 1 320px">Model
          <select id="model" name="model"></select>
        </label>
        <label style="flex:1 1 220px">PPQ API key
          <input id="key" name="key" type="password" autocomplete="off">
        </label>
        <button id="llmSave" type="submit">Save settings</button>
      </div>
      <p class="hint" id="llmHint"></p>
    </form>
    <div class="status" id="llmStatus" role="status"></div>
  </section>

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
        <button id="go" type="submit">Generate craft</button>
      </div>
      <p class="hint" id="summary"></p>
    </form>
    <div class="status" id="genStatus" role="status"></div>
    <pre id="log" hidden></pre>
  </section>

  <section id="result" hidden>
    <h2>Design</h2>
    <p id="design"></p>
    <p class="hint" id="notes" hidden></p>
    <table id="stages"><thead><tr><th>Stage</th><th>Phases</th><th>Engine</th><th class="num">Tanks</th>
      <th class="num">Δv m/s</th><th class="num">Needed</th><th class="num">TWR</th><th class="num">Wet t</th></tr></thead><tbody></tbody></table>
    <h2>Staging</h2>
    <ol id="staging"></ol>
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
      </div>
      <div class="row">
        <button id="install" type="button" class="ghost">Install files</button>
        <button id="fly" type="submit">Launch and fly</button>
        <button id="flypad" type="button" class="ghost">Fly the pad</button>
        <button id="stop" type="button" class="ghost" disabled>Stop</button>
      </div>
      <p class="hint">Install copies the craft into the save's Ships\\VAB; the save must be the one loaded in the game.
        Launch and fly installs it, puts it on the pad and lets the LLM fly it. The game needs kRPC running (its
        servers start with the game), “Simulate in Background” on, and “Pause the server when the game pauses”
        off in the kRPC window. The game is paused while the LLM thinks. The parts are read from this folder;
        press Save settings after changing it.</p>
    </form>
    <div class="status" id="gameStatus" role="status"></div>
    <pre id="flightLog" hidden></pre>
    <div class="status" id="flightStatus" role="status"></div>
  </section>
</main>
<script>
const $ = (id) => document.getElementById(id);
const say = (el, text, kind) => { el.textContent = text; el.dataset.kind = kind || ""; };
const game = () => ({ ksp: $("ksp").value, save: $("save").value });

async function api(path, body) {
  const res = await fetch(path, body ? { method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify(body) } : undefined);
  const data = await res.json().catch(() => ({ error: res.statusText }));
  if (!res.ok) throw new Error(data.error || res.statusText);
  return data;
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

function cell(text, cls) {
  const td = document.createElement("td");
  td.textContent = text;
  if (cls) td.className = cls;
  return td;
}

function showResult(d) {
  $("result").hidden = false;
  $("design").textContent = `${d.name}: ${d.parts} parts, ${d.mass.toFixed(1)} t, ${d.delta_v} m/s against ` +
    `${d.required} m/s needed. ${d.summary}`;
  $("notes").hidden = d.notes.length === 0;
  $("notes").textContent = d.notes.join(" | ");
  $("stages").tBodies[0].replaceChildren(...d.stages.map((s) => {
    const tr = document.createElement("tr");
    tr.append(cell("Stage " + s.stage), cell(s.phases.join(", ")), cell(s.engine), cell(s.tanks, "num"),
      cell(Math.round(s.delta_v), "num"), cell(Math.round(s.required), "num"),
      cell(s.twr === null ? "–" : s.twr.toFixed(2), "num"), cell(s.wet_mass.toFixed(1), "num"));
    return tr;
  }));
  $("staging").replaceChildren(...d.staging.map((p) => {
    const li = document.createElement("li");
    const what = [...p.ignites_engines.map((e) => "ignites " + e), ...p.decouples.map((e) => "decouples " + e),
      ...p.deploys_parachutes.map((e) => "deploys " + e)];
    li.textContent = what.join(", ") || "nothing";
    return li;
  }));
  say($("genStatus"), `Wrote ${d.craft_path} after ${d.turns} turns and ${d.tool_calls} tool calls.`, "ok");
}

function appendLog(pre, events, shown) {
  pre.hidden = false;
  for (; shown < events.length; shown++) pre.textContent += events[shown] + "\\n";
  pre.scrollTop = pre.scrollHeight;
  return shown;
}

let shown = 0;
async function pollDesign() {
  try {
    const job = await api("/api/job");
    shown = appendLog($("log"), job.events, shown);
    if (job.state === "running") { setTimeout(pollDesign, 1000); return; }
    $("go").disabled = false;
    if (job.state === "failed") say($("genStatus"), job.error, "error");
    else if (job.state === "done") showResult(job.result);
  } catch (err) {
    $("go").disabled = false;
    say($("genStatus"), err.message, "error");
  }
}

let flightShown = 0;
async function pollFlight() {
  try {
    const job = await api("/api/flight");
    flightShown = appendLog($("flightLog"), job.events, flightShown);
    if (job.state === "running") { setTimeout(pollFlight, 1000); return; }
    $("stop").disabled = true;
    $("fly").disabled = false;
    $("flypad").disabled = false;
    if (job.state === "failed") { say($("flightStatus"), job.error, "error"); return; }
    const r = job.result;
    const left = r.unsecured === null
      ? "There is nothing to make safe in the game."
      : r.unsecured.length === 0
        ? "The engine is off, SAS is on and time warp is stopped."
        : `The engine could not be switched off: ${r.unsecured.join("; ")}. In the game, cut the throttle and turn SAS on.`;
    say($("flightStatus"), `Flight ended: ${r.ended}. ${left}`, r.unsecured && r.unsecured.length ? "error" : "ok");
  } catch (err) {
    $("stop").disabled = true;
    say($("flightStatus"), err.message, "error");
  }
}

function startFlight() {
  $("fly").disabled = true;
  $("flypad").disabled = true;
  $("stop").disabled = false;
  $("flightLog").textContent = "";
  $("flightLog").hidden = true;
  flightShown = 0;
  say($("flightStatus"), "The LLM is flying…");
  pollFlight();
}

const money = (v) => v === null ? null : "$" + (v < 0.1 ? v.toFixed(4) : v < 10 ? v.toFixed(2) : v.toFixed(0));

function fillModels(models, current) {
  const group = (label, list, disabled) => {
    const g = document.createElement("optgroup");
    g.label = label;
    for (const m of list) {
      const price = money(m.input_price) && money(m.output_price)
        ? ` — ${money(m.input_price)} in, ${money(m.output_price)} out per 1M tokens` : " — price varies";
      const o = new Option(disabled ? `${m.name} (${m.reason})` : m.name + price, m.id);
      o.disabled = disabled;
      g.append(o);
    }
    return g;
  };
  const usable = models.filter((m) => m.usable), other = models.filter((m) => !m.usable);
  const groups = [];
  if (usable.length) groups.push(group(`Can design and fly (${usable.length})`, usable, false));
  if (other.length) groups.push(group(`Cannot be used (${other.length})`, other, true));
  $("model").replaceChildren(...groups);
  if (![...$("model").options].some((o) => o.value === current)) {
    $("model").prepend(new Option(current + " (not in the list now)", current));
  }
  $("model").value = current;
}

async function loadSettings() {
  const s = await api("/api/settings");
  $("ksp").value = s.ksp || "";
  $("save").value = s.save || "default";
  $("key").placeholder = s.has_key ? "A key is saved" : "sk-...";
  $("llmHint").textContent = `Picking a model saves it at once. The key is saved in ${s.key_file} and never sent ` +
    "back to this page; leave the field empty to keep the saved key. Save settings also remembers the KSP folder and the save below, and uses the KSP folder for the parts.";
  try {
    fillModels((await api("/api/models")).models, s.model);
  } catch (err) {
    fillModels([], s.model);
    say($("llmStatus"), "The model list could not be loaded: " + err.message, "error");
  }
}

async function saveSettings() {
  $("llmSave").disabled = true;
  try {
    const data = await api("/api/settings", { model: $("model").value, key: $("key").value, ksp: $("ksp").value, save: $("save").value });
    $("key").value = "";
    $("key").placeholder = "A key is saved";
    say($("llmStatus"), data.message, "ok");
  } catch (err) {
    say($("llmStatus"), err.message, "error");
  }
  $("llmSave").disabled = false;
}

$("llm").addEventListener("submit", (event) => { event.preventDefault(); saveSettings(); });
$("model").addEventListener("change", () => saveSettings());  // a model picked in the list is the one used from then on

$("mission").addEventListener("change", () => syncMission(window.missions || []));

$("gen").addEventListener("submit", async (event) => {
  event.preventDefault();
  $("go").disabled = true;
  $("result").hidden = true;  // the design on screen belongs to the last run
  $("log").textContent = "";
  $("log").hidden = true;
  shown = 0;
  say($("genStatus"), "The LLM is designing the craft…");
  try {
    await api("/api/generate", { mission: $("mission").value, crew: Number($("crew").value) });
    pollDesign();
  } catch (err) {
    $("go").disabled = false;
    say($("genStatus"), err.message, "error");
  }
});

$("install").addEventListener("click", async () => {
  say($("gameStatus"), "Copying files…");
  try {
    const data = await api("/api/install", game());
    say($("gameStatus"), data.message, "ok");
  } catch (err) {
    say($("gameStatus"), err.message, "error");
  }
});

async function fly(path) {
  say($("gameStatus"), path === "/api/launch" ? "Launching… this takes a few seconds." : "Starting the flight…");
  try {
    const data = await api(path, game());
    say($("gameStatus"), data.message, "ok");
    startFlight();
  } catch (err) {
    say($("gameStatus"), err.message, "error");
  }
}

$("launch").addEventListener("submit", (event) => { event.preventDefault(); fly("/api/launch"); });
$("flypad").addEventListener("click", () => fly("/api/fly"));
$("stop").addEventListener("click", async () => {
  $("stop").disabled = true;
  say($("flightStatus"), "Stopping after the current step…");
  try { await api("/api/stop", {}); } catch (err) { say($("flightStatus"), err.message, "error"); }
});

(async () => {
  try {
    const { missions, default_mission } = await api("/api/missions");
    window.missions = missions;
    for (const m of missions) $("mission").add(new Option(m.title, m.id));
    $("mission").value = default_mission;
    syncMission(missions);
    try { await loadSettings(); } catch (err) { say($("llmStatus"), err.message, "error"); }
    const job = await api("/api/job");  // a design may already be running from before a reload
    if (job.state === "running") { $("go").disabled = true; say($("genStatus"), "The LLM is designing the craft…"); pollDesign(); }
    const flight = await api("/api/flight");  // and so may a flight
    if (flight.state === "running") { $("fly").disabled = true; $("flypad").disabled = true; $("stop").disabled = false; pollFlight(); }
  } catch (err) {
    say($("genStatus"), err.message, "error");
  }
})();
</script>
</body>
</html>
"""


@dataclass(slots=True)
class Paths:
    ksp_data: Path  # a copy of the install: GameData/ and KSP.log; used when no KSP folder is set
    out: Path  # where generated craft go
    ksp: Path | None = None  # the real KSP folder, when this machine has it
    save: str = "default"

    def with_defaults(self, ksp: str | None, save: str | None) -> Paths:
        return Paths(self.ksp_data, self.out, Path(ksp) if ksp else self.ksp, save or self.save)


def parts_folder(paths: Paths) -> Path:
    """The folder the parts are read from: the KSP folder when one is set, else the copied install."""
    ksp = paths.ksp
    if ksp is None:
        return paths.ksp_data
    if not (ksp / "GameData" / "Squad").is_dir():
        raise FileNotFoundError(f"{ksp} does not look like a Kerbal Space Program folder (it has no GameData\\Squad)")
    return ksp


@dataclass(slots=True)
class _Job:
    """One design or flight run in progress, and what it produced."""

    state: str = "running"  # running | done | failed
    events: list[str] = field(default_factory=list)  # one line per thing the LLM said or did
    error: str = ""
    result: dict[str, Any] | None = None


class App:
    """What the page's actions do. One instance per server."""

    def __init__(self, paths: Paths, store: settings.Store | None = None, *, client: Client | None = None,
                 session_factory: Callable[[], flighttools.Session] = flighttools.Session,
                 model_list: Callable[[], list[Model]] | None = None) -> None:
        self.paths = paths
        self.store = store or settings.Store(settings.default_home())  # the key and the model
        self.client = client  # a ready-made LLM client (tests pass one); otherwise the store's
        self._model_list = model_list or (lambda: list_models(settings.PPQ_BASE_URL))
        self._catalogue: parts.Catalogue | None = None
        self._catalogue_from: Path | None = None  # the folder the catalogue was read from
        self._session_factory = session_factory  # how the game is contacted; a test passes its own
        self._lock = threading.Lock()
        self._busy = False  # a design or a flight is running
        self._design: _Job | None = None
        self._flight: _Job | None = None
        self._last: agent.DesignSession | None = None  # the most recent finished design
        self._cancel: threading.Event | None = None  # set to stop the flight in progress
        self._flying: threading.Thread | None = None

    # -- listing ---------------------------------------------------------------------------

    def missions(self) -> dict[str, Any]:
        return {
            "missions": [
                {"id": m.id, "title": m.title, "summary": m.summary, "delta_v": m.total_delta_v,
                 "crew": list(m.crew_options)}
                for m in missions.menu()
            ],
            "default_mission": missions.menu()[0].id,
        }

    def get_settings(self) -> dict[str, Any]:
        """What the page shows in its settings: never the key itself, only whether one is saved."""
        saved = self.store.load()
        return {
            "model": saved.model,
            "ksp": saved.ksp or str(self.paths.ksp or ""),
            "save": saved.save or self.paths.save,
            "has_key": bool(self.store.api_key()),
            "key_file": str(self.store.key_path),
        }

    def save_settings(self, model: str, key: str, ksp: str, save: str) -> str:
        """Remember the model, the KSP folder and the save; replace the key when one was typed."""
        current = self.store.load()
        ksp, save = ksp.strip(), save.strip() or "default"
        self.store.save(settings.Settings(model=model.strip() or current.model, ksp=ksp, save=save))
        self.paths = Paths(self.paths.ksp_data, self.paths.out, Path(ksp) if ksp else None, save)
        if key.strip():
            self.store.set_api_key(key)
            return f"Saved the key to {self.store.key_path}, and the settings."
        return "Saved the settings."

    def _parts(self) -> parts.Catalogue:
        """The catalogue of the current parts folder, read again when the folder changes."""
        folder = parts_folder(self.paths)
        if self._catalogue_from != folder:
            self._catalogue = parts.load(folder)
            self._catalogue_from = folder
        assert self._catalogue is not None
        return self._catalogue

    def models(self) -> dict[str, Any]:
        """PPQ's current chat models, with what each costs and whether this program can drive it."""
        return {"models": [asdict(model) for model in self._model_list()]}

    def _client(self) -> Client:
        return self.client if self.client is not None else self.store.client()

    def _begin(self, what: str) -> None:
        """Claim the one run this app allows at a time, or say what is in the way."""
        with self._lock:
            if self._busy:
                raise ValueError(f"a design or a flight is already running; wait for it to finish before {what}")
            self._busy = True

    # -- generate --------------------------------------------------------------------------

    def generate(self, mission_id: str, crew: int) -> None:
        """Start a design run in the background; :meth:`job` reports how it goes."""
        agent.check(mission_id, crew)
        try:
            catalogue = self._parts()
        except FileNotFoundError as exc:
            raise ValueError(f"the parts list could not be read ({exc}); set the KSP folder in the Game section") from exc
        client = self._client()
        self._begin("starting another")
        with self._lock:
            self._design = job = _Job()
        threading.Thread(target=self._design_in_background, args=(job, mission_id, crew, client, catalogue),
                         daemon=True).start()

    def _design_in_background(self, job: _Job, mission_id: str, crew: int, client: Client,
                              catalogue: parts.Catalogue) -> None:
        def note(text: str) -> None:
            with self._lock:
                job.events.append(text)

        try:
            self.paths.out.mkdir(parents=True, exist_ok=True)
            session = agent.run(mission_id, crew, catalogue, client, self.paths.out, on_event=note)
        except Exception as exc:  # the job must end in a state the page can show, whatever went wrong
            with self._lock:
                job.state = "failed"
                job.error = str(exc) if isinstance(exc, (agent.AgentError, OSError)) else f"{type(exc).__name__}: {exc}"
                self._busy = False
            return
        with self._lock:
            job.result, job.state = _result(session), "done"
            self._last = session
            self._busy = False

    def job(self) -> dict[str, Any]:
        with self._lock:
            job = self._design
            if job is None:
                return {"state": "idle", "events": [], "error": "", "result": None}
            return {"state": job.state, "events": list(job.events), "error": job.error, "result": job.result}

    # -- install ---------------------------------------------------------------------------

    def _require(self) -> tuple[agent.DesignSession, dict[str, Any], str, Path]:
        with self._lock:
            session = self._last
        if session is None or session.built is None:
            raise ValueError("generate a craft first")
        built = session.built
        return session, built, built["craft_name"], Path(built["craft_path"])

    def install(self, ksp: str | None, save: str | None) -> str:
        _, _, name, craft_path = self._require()
        paths = self.paths.with_defaults(ksp, save)
        if paths.ksp is None:
            raise ValueError("set the KSP folder first")
        if not (paths.ksp / "GameData" / "Squad").is_dir():
            raise ValueError(f"{paths.ksp} does not look like a Kerbal Space Program folder")
        vab = paths.ksp / "saves" / paths.save / "Ships" / "VAB"
        try:
            vab.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(craft_path, vab / f"{name}.craft")
        except OSError as exc:
            raise ValueError(f"the craft could not be copied into {paths.ksp}: {exc}") from exc
        return f"Installed {vab / f'{name}.craft'}."

    # -- launch and fly --------------------------------------------------------------------

    def launch(self, ksp: str | None, save: str | None) -> str:
        """Install the craft, put it on the pad, and start flying it."""
        client = self._client()
        design, built, name, _ = self._require()
        self._begin("starting a flight")
        session: flighttools.Session | None = None
        try:
            self.install(ksp, save)
            session = self._session_factory()
            session.launch(name)
            self._start_flight(session, client, design, built["staging"], name)
        except BaseException:
            if session is not None:
                session.close()
            with self._lock:
                self._busy = False
            raise
        return f"Launched {name} from the VAB."

    def fly(self) -> str:
        """Start flying the vessel that is active in the game, if it is the designed craft."""
        client = self._client()
        design, built, name, _ = self._require()
        self._begin("starting a flight")
        session: flighttools.Session | None = None
        try:
            session = self._session_factory()
            session.expect(name)
            self._start_flight(session, client, design, built["staging"], name)
        except BaseException:
            if session is not None:
                session.close()
            with self._lock:
                self._busy = False
            raise
        return f"Flying {name}."

    def _start_flight(self, session: flighttools.Session, client: Client, design: agent.DesignSession,
                      staging: list[dict[str, Any]], name: str) -> None:
        cancel = threading.Event()
        session.cancel = cancel  # a wait ends as soon as the flight is stopped
        with self._lock:
            self._flight = job = _Job()
            self._cancel = cancel
            self._flying = threading.Thread(
                target=self._fly_in_background,
                args=(job, design, name, staging, client, session, cancel), daemon=True)
            self._flying.start()

    def _fly_in_background(self, job: _Job, design: agent.DesignSession, name: str, staging: list[dict[str, Any]],
                           client: Client, session: flighttools.Session, cancel: threading.Event) -> None:
        def note(text: str) -> None:
            with self._lock:
                job.events.append(text)

        try:
            flown = agent.fly(design.mission.id, design.crew, name, staging, client, session,
                              on_event=note, cancel=cancel)
        except Exception as exc:  # fly() closes the session on every path of its own; this covers the rest
            session.close()
            with self._lock:
                job.state = "failed"
                job.error = f"{type(exc).__name__}: {exc}"
                self._busy = False
            return
        with self._lock:
            job.result = {"ended": flown.ended, "unsecured": flown.unsecured, "turns": flown.turns,
                          "tool_calls": len(flown.transcript)}
            job.state = "done"
            self._busy = False

    def flight(self) -> dict[str, Any]:
        with self._lock:
            job = self._flight
            if job is None:
                return {"state": "idle", "events": [], "error": "", "result": None}
            return {"state": job.state, "events": list(job.events), "error": job.error, "result": job.result}

    def stop_flight(self) -> bool:
        """Ask the flight in progress to end at its next step. Returns whether one was running."""
        with self._lock:
            job = self._flight
            if job is None or job.state != "running":
                return False
            cancel = self._cancel
        if cancel is not None:
            cancel.set()
        return True

    def shutdown(self, timeout: float | None = None) -> None:
        """Stop a flight in progress and wait for the vessel to be made safe. For Ctrl+C and SIGTERM.

        A flight that is waiting for the LLM finishes its turn first, which can take as long as
        the provider's timeout; a second Ctrl+C interrupts the wait.
        """
        if not self.stop_flight():
            return
        with self._lock:
            thread = self._flying
        print("stopping the flight and making the vessel safe (Ctrl+C again to quit now)", flush=True)
        if thread is not None:
            thread.join(timeout)
            if thread.is_alive():
                print("the flight has not finished making the vessel safe: keep the game paused and cut the "
                      "throttle in KSP", flush=True)


def _result(session: agent.DesignSession) -> dict[str, Any]:
    """A finished design as the page shows it."""
    built = session.built or {}
    stages = []
    for s in built.get("stages", []):
        needed = [p["twr"] for p in s["phases"] if p["min_twr"] > 0]
        stages.append({
            "stage": s["stage"], "engine": s["engine"], "tanks": len(s["tanks"]),
            "phases": [p["name"] for p in s["phases"]],
            "delta_v": s["delta_v"], "required": s["required"],
            "twr": min(needed) if needed else None, "wet_mass": s["wet_mass_t"],
        })
    return {
        "name": built.get("craft_name", ""),
        "craft_path": built.get("craft_path", ""),
        "parts": built.get("part_count", 0),
        "mass": built.get("wet_mass_t", 0.0),
        "cost": built.get("cost", 0),
        "delta_v": built.get("total_delta_v", 0),
        "required": built.get("mission_delta_v", 0),
        "notes": built.get("notes", []),
        "stages": stages,
        "staging": built.get("staging", []),
        "summary": session.bench.summary,
        "turns": session.turns,
        "tool_calls": len(session.transcript),
    }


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
        try:
            if path == "/":
                self._send(HTTPStatus.OK, PAGE.encode("utf-8"), "text/html; charset=utf-8")
            elif path == "/api/missions":
                self._json(HTTPStatus.OK, self.app.missions())
            elif path == "/api/settings":
                self._json(HTTPStatus.OK, self.app.get_settings())
            elif path == "/api/models":
                self._json(HTTPStatus.OK, self.app.models())
            elif path == "/api/job":
                self._json(HTTPStatus.OK, self.app.job())
            elif path == "/api/flight":
                self._json(HTTPStatus.OK, self.app.flight())
            else:
                self._json(HTTPStatus.NOT_FOUND, {"error": "not found"})
        except (ValueError, LlmError, settings.SettingsError) as exc:  # the page shows these
            self._json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
        except Exception as exc:  # a bug: say so rather than dropping the connection
            self._json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": f"{type(exc).__name__}: {exc}"})

    def do_POST(self) -> None:  # noqa: N802
        path = urlparse(self.path).path
        length = int(self.headers.get("content-length") or 0)
        try:
            body = json.loads(self.rfile.read(length) or b"{}")
        except ValueError:
            self._json(HTTPStatus.BAD_REQUEST, {"error": "the request body is not JSON"})
            return
        try:
            if path == "/api/generate":
                mission = body.get("mission", "")
                crew = body.get("crew", 0)
                if not isinstance(mission, str) or isinstance(crew, bool) or not isinstance(crew, int):
                    raise ValueError("the request needs a mission name and a whole-number crew")
                self.app.generate(mission, crew)
                self._json(HTTPStatus.OK, {"started": True})
            elif path == "/api/install":
                self._json(HTTPStatus.OK, {"message": self.app.install(body.get("ksp"), body.get("save"))})
            elif path == "/api/launch":
                self._json(HTTPStatus.OK, {"message": self.app.launch(body.get("ksp"), body.get("save"))})
            elif path == "/api/fly":
                self._json(HTTPStatus.OK, {"message": self.app.fly()})
            elif path == "/api/settings":
                fields = {name: body.get(name, "") for name in ("model", "key", "ksp", "save")}
                if any(not isinstance(value, str) for value in fields.values()):
                    raise ValueError("the model, key, KSP folder and save must all be text")
                self._json(HTTPStatus.OK, {"message": self.app.save_settings(**fields)})
            elif path == "/api/stop":
                self._json(HTTPStatus.OK, {"stopping": self.app.stop_flight()})
            else:
                self._json(HTTPStatus.NOT_FOUND, {"error": "not found"})
        except (ValueError, LlmError, flighttools.FlightError) as exc:
            self._json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
        except Exception as exc:  # a bug: say so rather than dropping the connection
            self._json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": f"{type(exc).__name__}: {exc}"})


class _Server(ThreadingHTTPServer):
    # On Windows SO_REUSEADDR lets a second process bind a port that is already served, and which
    # of the two gets each connection is undefined. It is only needed for TIME_WAIT on Unix.
    allow_reuse_address = os.name != "nt"


def _is_this_program(url: str) -> bool:
    """Whether a craftwright page is already being served at ``url``."""
    try:
        with urllib.request.urlopen(url + "api/missions", timeout=2) as response:
            return isinstance(json.loads(response.read()).get("missions"), list)
    except Exception:  # nothing answers, or it is not this program
        return False


def serve(app: App, *, port: int = 8765, open_browser: bool = True) -> None:
    """Serve the app on ``127.0.0.1:port`` until interrupted.

    When this program is already being served on that port, the browser is pointed at it and
    this call returns: a second double-click on the executable opens the page again.
    """
    handler = type("_BoundHandler", (_Handler,), {"app": app})
    url = f"http://127.0.0.1:{port}/"
    try:
        server = _Server(("127.0.0.1", port), handler)
    except OSError as exc:
        if not _is_this_program(url):
            raise OSError(f"port {port} is in use ({exc}) and this program is not serving it") from exc
        print(f"craftwright is already running at {url}", flush=True)
        if open_browser:
            webbrowser.open(url)
        return
    print(f"craftwright is at {url}  (Ctrl+C to stop)", flush=True)
    if open_browser:
        threading.Timer(0.5, lambda: webbrowser.open(url)).start()

    def terminate(signum: int, frame: Any) -> None:  # SIGTERM is a request to stop, like Ctrl+C
        raise KeyboardInterrupt

    try:
        signal.signal(signal.SIGTERM, terminate)
    except ValueError:  # not the main thread: there is nothing to terminate
        pass
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        app.shutdown()  # a flight in progress ends with its engine off
