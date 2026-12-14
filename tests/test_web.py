"""The local web page: generate (the LLM designs in the background), install, launch and fly."""

from __future__ import annotations

import json
import shutil
import threading
import time
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable, Iterator

import pytest

from craftwright import flighttools, missions, settings, web
from craftwright.llm import Model
from conftest import CHUTE, LANDER, Broken, FakeGame, FakeVessel, Scripted, plan_for

Install = Callable[[], Path]

FLIGHT = [("status", {}), ("set_throttle", {"value": 1}), ("stage", {}), ("wait", {"seconds": 2}),
          ("set_throttle", {"value": 0}), ("end_flight", {"reason": "orbit reached"})]
MODELS = [
    Model(id="deepseek/deepseek-v4.1-flash", name="DeepSeek V4.1 Flash", popular=True, context=1048576,
          input_price=0.3165, output_price=1.266, usable=True),
    Model(id="a/no-tools", name="No Tools", popular=False, context=0, input_price=None, output_price=None,
          usable=False, reason="no tool calling"),
]


@pytest.fixture()
def ksp_data(install: Install) -> Path:
    return install()


@pytest.fixture()
def serve() -> Iterator[Callable[[web.App], str]]:
    """``serve(app)`` starts the app on a free local port and returns its address."""
    servers: list[ThreadingHTTPServer] = []

    def start(app: web.App) -> str:
        httpd = ThreadingHTTPServer(("127.0.0.1", 0), type("_H", (web._Handler,), {"app": app}))
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
        servers.append(httpd)
        return f"http://127.0.0.1:{httpd.server_address[1]}"

    yield start
    for httpd in servers:
        httpd.shutdown()
        httpd.server_close()


def _get(url: str) -> tuple[int, bytes]:
    try:
        with urllib.request.urlopen(url) as response:
            return response.status, response.read()
    except urllib.error.HTTPError as error:
        return error.code, error.read()


def _post(url: str, body: Any) -> tuple[int, dict[str, Any]]:
    data = body if isinstance(body, bytes) else json.dumps(body).encode()
    request = urllib.request.Request(url, data=data, headers={"content-type": "application/json"})
    try:
        with urllib.request.urlopen(request) as response:
            return response.status, json.loads(response.read())
    except urllib.error.HTTPError as error:
        return error.code, json.loads(error.read())


def _wait(url: str, timeout: float = 10.0) -> dict[str, Any]:
    deadline = time.monotonic() + timeout
    while True:
        job = json.loads(_get(url)[1])
        if job["state"] != "running" or time.monotonic() > deadline:
            return job
        time.sleep(0.02)


def _design(base: str) -> dict[str, Any]:
    """Generate the CHUTE design and return the finished job."""
    assert _post(base + "/api/generate", {"mission": "lko_chute", "crew": 1}) == (200, {"started": True})
    job = _wait(base + "/api/job")
    assert job["state"] == "done", job
    return job


def _ksp_folder(tmp_path: Path) -> Path:
    ksp = tmp_path / "KSP"
    (ksp / "GameData" / "Squad").mkdir(parents=True)
    return ksp


def _app(ksp_data: Path, tmp_path: Path, plan: list[tuple[str, dict[str, Any]]] | None = None,
         client: Scripted | None = None, **over: Any) -> web.App:
    """An app whose LLM is scripted with ``plan`` (the CHUTE design by default)."""
    return web.App(web.Paths(ksp_data, tmp_path / "out"), settings.Store(tmp_path / "home"),
                   client=client or Scripted(plan_for(CHUTE) if plan is None else plan),
                   model_list=lambda: MODELS, **over)


def _flight_app(ksp_data: Path, tmp_path: Path, game: FakeGame, *,
                design: list[tuple[str, dict[str, Any]]] | None = None,
                flight: list[tuple[str, dict[str, Any]]] | None = None) -> tuple[web.App, Scripted]:
    """An app whose LLM designs, then flies ``game``; returns the app and the scripted LLM."""
    client = Scripted([*(plan_for(CHUTE) if design is None else design),
                       *(FLIGHT if flight is None else flight)])
    return _app(ksp_data, tmp_path, client=client, session_factory=lambda: game.session), client


# ---- The page and the listing -----------------------------------------------------------------


def test_the_page_and_the_mission_listing(ksp_data: Path, tmp_path: Path, serve: Callable[[web.App], str]) -> None:
    base = serve(_app(ksp_data, tmp_path))
    status, body = _get(base + "/")
    assert status == 200
    for marker in (b'id="mission"', b'id="crew"', b'id="go"', b'id="log"', b'id="staging"', b'id="fly"',
                   b'id="flypad"', b'id="stop"', b'id="model"', b'id="key"', b'type="password"',
                   b"/api/job", b"/api/flight", b"/api/stop", b"/api/settings", b"/api/models"):
        assert marker in body

    status, body = _get(base + "/api/missions")
    data = json.loads(body)
    assert status == 200
    assert [m["id"] for m in data["missions"]] == [m.id for m in missions.menu()]
    assert data["missions"][0]["crew"] == [0, 1, 3]
    assert data["default_mission"] == "hop"
    assert _get(base + "/nope")[0] == 404


# ---- LLM settings -----------------------------------------------------------------------------


def test_the_settings_and_the_model_list(ksp_data: Path, tmp_path: Path, serve: Callable[[web.App], str]) -> None:
    base = serve(_app(ksp_data, tmp_path))
    status, body = _get(base + "/api/settings")
    assert status == 200
    assert json.loads(body) == {
        "model": settings.DEFAULT_MODEL, "ksp": "", "save": "default", "krpc": "", "pause": False,
        "has_key": False, "key_file": str(tmp_path / "home" / "ppq-key.txt"),
    }

    status, body = _get(base + "/api/models")
    models = json.loads(body)["models"]
    assert status == 200
    assert [(m["id"], m["usable"], m["reason"]) for m in models] == [
        ("deepseek/deepseek-v4.1-flash", True, ""), ("a/no-tools", False, "no tool calling"),
    ]


def test_saving_the_settings_stores_the_key_and_never_returns_it(
    ksp_data: Path, tmp_path: Path, serve: Callable[[web.App], str]
) -> None:
    base = serve(_app(ksp_data, tmp_path))
    key_file = tmp_path / "home" / "ppq-key.txt"

    status, data = _post(base + "/api/settings",
                         {"model": "a/no-tools", "key": " sk-secret ", "ksp": "C:\\KSP", "save": "career",
                          "pause": True})
    assert status == 200 and str(key_file) in data["message"]
    assert key_file.read_text() == "sk-secret\n"
    assert json.loads((tmp_path / "home" / "settings.json").read_text()) == {
        "model": "a/no-tools", "ksp": "C:\\KSP", "save": "career", "krpc": "", "pause": True}

    status, body = _get(base + "/api/settings")
    assert status == 200 and "sk-secret" not in body.decode()
    assert json.loads(body)["has_key"] is True
    assert (json.loads(body)["model"], json.loads(body)["ksp"], json.loads(body)["save"]) == \
        ("a/no-tools", "C:\\KSP", "career")

    # An empty key field keeps the saved key; a request that is not text changes nothing.
    assert _post(base + "/api/settings", {"model": "a/no-tools", "key": "", "ksp": "", "save": ""})[0] == 200
    assert key_file.read_text() == "sk-secret\n"
    status, data = _post(base + "/api/settings", {"model": 5})
    assert status == 400 and "must be text" in data["error"]


def test_nothing_has_run_yet(ksp_data: Path, tmp_path: Path, serve: Callable[[web.App], str]) -> None:
    base = serve(_app(ksp_data, tmp_path))
    idle = {"state": "idle", "events": [], "error": "", "result": None}
    assert json.loads(_get(base + "/api/job")[1]) == {**idle, "request": None}
    assert json.loads(_get(base + "/api/flight")[1]) == idle
    assert _post(base + "/api/stop", {}) == (200, {"stopping": False})
    assert _post(base + "/api/retry", {}) == (400, {"error": "there is no design to retry yet"})


# ---- Generate ---------------------------------------------------------------------------------


def test_generate_designs_in_the_background_and_reports_the_result(
    ksp_data: Path, tmp_path: Path, serve: Callable[[web.App], str]
) -> None:
    base = serve(_app(ksp_data, tmp_path))
    job = _design(base)
    result = job["result"]

    craft_path = tmp_path / "out" / "Test Rocket.craft"
    assert result["name"] == "Test Rocket"
    assert result["craft_path"] == str(craft_path) and craft_path.is_file()
    assert sorted(p.name for p in (tmp_path / "out").iterdir()) == ["Test Rocket.craft"]
    assert result["notes"] == []
    assert result["parts"] == 12 and result["turns"] == 5 and result["tool_calls"] == 5
    assert result["delta_v"] >= result["required"] > 0
    assert [(s["stage"], s["engine"], s["phases"]) for s in result["stages"]] == [
        (1, "engine1", ["launch", "landing", "parachute"])]
    assert result["stages"][0]["twr"] >= 1.3
    assert [(p["press"], p["ignites_engines"], p["deploys_parachutes"]) for p in result["staging"]] == [
        (1, ["engine1"], []), (2, [], ["chute"])]
    assert result["summary"] == "One stage and a chute."
    assert any(line.startswith("build: ") for line in job["events"])
    assert json.loads(_get(base + "/api/job")[1])["state"] == "done"  # the result stays readable after a reload


def test_generate_rejects_a_bad_request_before_any_llm_call(
    ksp_data: Path, tmp_path: Path, serve: Callable[[web.App], str]
) -> None:
    client = Scripted(plan_for(CHUTE))
    base = serve(web.App(web.Paths(ksp_data, tmp_path / "out"), client=client, model_list=lambda: MODELS))
    for body, expected in (({"mission": "pluto", "crew": 1}, "unknown mission"),
                           ({"mission": "lko_chute", "crew": 2}, "kerbals"),
                           ({"mission": "lko_chute", "crew": "1"}, "whole-number crew"),
                           ({"mission": 5, "crew": 1}, "whole-number crew"),
                           ({"mission": "lko_chute", "crew": 1, "name": "a/b"}, "cannot be used"),
                           ({"mission": "lko_chute", "crew": 1, "name": 5}, "craft name")):
        status, data = _post(base + "/api/generate", body)
        assert status == 400 and expected in data["error"], body
    assert client.requests == []
    assert json.loads(_get(base + "/api/job")[1])["state"] == "idle"


def test_the_craft_name_given_is_the_file_written(
    ksp_data: Path, tmp_path: Path, serve: Callable[[web.App], str]
) -> None:
    base = serve(_app(ksp_data, tmp_path))  # the script asks for the craft to be called "Test Rocket"
    assert _post(base + "/api/generate", {"mission": "lko_chute", "crew": 1, "name": "My Orbiter"}) == (
        200, {"started": True})
    job = _wait(base + "/api/job")
    assert job["state"] == "done", job

    craft_path = tmp_path / "out" / "My Orbiter.craft"
    assert job["result"]["name"] == "My Orbiter" and job["result"]["craft_path"] == str(craft_path)
    assert craft_path.is_file()
    assert sorted(p.name for p in (tmp_path / "out").iterdir()) == ["My Orbiter.craft"]


def test_without_a_key_nothing_can_be_designed(
    ksp_data: Path, tmp_path: Path, serve: Callable[[web.App], str]
) -> None:
    base = serve(web.App(web.Paths(ksp_data, tmp_path / "out"), model_list=lambda: MODELS))  # no key is saved
    status, data = _post(base + "/api/generate", {"mission": "lko_chute", "crew": 1})
    assert status == 400 and "no API key" in data["error"]
    assert str(tmp_path / "home" / "ppq-key.txt") in data["error"]
    assert json.loads(_get(base + "/api/job")[1])["state"] == "idle"


def test_without_any_parts_nothing_can_be_designed(
    tmp_path: Path, serve: Callable[[web.App], str]
) -> None:
    client = Scripted(plan_for(CHUTE))
    base = serve(web.App(web.Paths(tmp_path / "nowhere", tmp_path / "out"), client=client, model_list=lambda: MODELS))
    status, data = _post(base + "/api/generate", {"mission": "lko_chute", "crew": 1})
    assert status == 400 and "the parts list could not be read" in data["error"]
    assert "set the KSP folder" in data["error"]
    assert client.requests == []  # the LLM was not asked for anything


def test_a_ksp_folder_the_program_cannot_open_is_said_so_and_what_to_do(
    ksp_data: Path, tmp_path: Path, serve: Callable[[web.App], str]
) -> None:
    client = Scripted(plan_for(CHUTE))
    base = serve(_app(ksp_data, tmp_path, client=client))
    elsewhere = tmp_path / "not-ksp"  # a folder that exists and is not the game
    elsewhere.mkdir()
    assert _post(base + "/api/settings", {"model": "", "key": "", "ksp": str(elsewhere), "save": ""})[0] == 200

    status, data = _post(base + "/api/generate", {"mission": "lko_chute", "crew": 1})
    assert status == 400
    assert f"this program cannot open the KSP folder {elsewhere}" in data["error"]
    assert "clear the KSP folder in the Game section" in data["error"]
    assert str(ksp_data) in data["error"]  # the copied install the parts would be read from
    assert client.requests == []  # the LLM was not asked for anything


def test_the_parts_come_from_the_ksp_folder_once_it_is_saved(
    ksp_data: Path, tmp_path: Path, serve: Callable[[web.App], str]
) -> None:
    client = Scripted(plan_for(CHUTE))
    base = serve(web.App(web.Paths(ksp_data, tmp_path / "out"), client=client, model_list=lambda: MODELS))
    assert _design(base)["result"]["parts"] == 12  # the copied install

    ksp = _ksp_folder(tmp_path)  # a real KSP folder has the game's own GameData and KSP.log
    shutil.copytree(ksp_data / "GameData", ksp / "GameData", dirs_exist_ok=True)
    (ksp / "KSP.log").write_text(
        "".join(f"PartLoader: Compiling Part 'Squad/Parts/{name}/{name}'\n"
                for name in ("pod", "shield", "panel", "antenna", "engine1", "tank1")), encoding="utf-8")
    assert _post(base + "/api/settings", {"model": "", "key": "", "ksp": str(ksp), "save": ""})[0] == 200
    assert json.loads(_get(base + "/api/settings")[1])["ksp"] == str(ksp)

    # The same design is tried against the KSP folder's parts, where the game's log says the
    # parachute was never compiled: the design cannot be built there.
    client.plan.extend(plan_for(CHUTE))  # the first run used up the script
    assert _post(base + "/api/generate", {"mission": "lko_chute", "crew": 1})[0] == 200
    job = _wait(base + "/api/job")
    assert job["state"] == "failed"
    assert any("analyse refused" in line and "top: no part named 'chute'" in line for line in job["events"])


def test_a_design_that_fails_ends_the_job_with_the_error(
    ksp_data: Path, tmp_path: Path, serve: Callable[[web.App], str]
) -> None:
    app = _app(ksp_data, tmp_path, client=Broken())
    base = serve(app)
    assert _post(base + "/api/generate", {"mission": "lko_chute", "crew": 1})[0] == 200
    job = _wait(base + "/api/job")
    assert job["state"] == "failed" and "connection refused" in job["error"]

    app.client = Scripted(plan_for(CHUTE))  # a failed job can be retried
    assert _design(base)["result"]["name"] == "Test Rocket"


def test_retry_designs_again_what_the_failed_run_was_asked_for(
    ksp_data: Path, tmp_path: Path, serve: Callable[[web.App], str]
) -> None:
    app = _app(ksp_data, tmp_path, client=Broken())
    base = serve(app)
    # The page is then changed to another mission and crew, and a name typed: Retry does not use them.
    assert _post(base + "/api/generate", {"mission": "lko_propulsive", "crew": 1, "name": " My Lander "})[0] == 200
    job = _wait(base + "/api/job")
    assert job["state"] == "failed" and "connection refused" in job["error"]
    assert job["request"] == {"mission": "lko_propulsive", "crew": 1, "name": "My Lander"}

    app.client = Scripted(plan_for(LANDER, "Whatever The Model Asked"))
    assert _post(base + "/api/retry", {}) == (200, {"message": "Designing the craft again."})
    job = _wait(base + "/api/job")
    assert job["state"] == "done", job
    assert job["result"]["name"] == "My Lander"
    assert (tmp_path / "out" / "My Lander.craft").is_file()
    assert json.loads(_get(base + "/api/job")[1])["request"]["mission"] == "lko_propulsive"


def test_retry_is_refused_while_a_run_is_in_progress(
    ksp_data: Path, tmp_path: Path, serve: Callable[[web.App], str]
) -> None:
    class Blocking(Scripted):
        """Holds the first LLM call open until the test lets it go."""

        def __init__(self, plan: list[tuple[str, dict[str, Any]]]) -> None:
            super().__init__(plan)
            self.started = threading.Event()
            self.release = threading.Event()

        def complete_tools(self, system, messages, tools, **kwargs):  # type: ignore[no-untyped-def]
            if not self.requests:
                self.started.set()
                assert self.release.wait(10)
            return super().complete_tools(system, messages, tools, **kwargs)

    client = Blocking(plan_for(CHUTE))
    base = serve(_app(ksp_data, tmp_path, client=client))
    assert _post(base + "/api/generate", {"mission": "lko_chute", "crew": 1})[0] == 200
    assert client.started.wait(10)

    status, data = _post(base + "/api/retry", {})
    assert status == 400 and data["error"] == \
        "a design or a flight is already running; wait for it to finish before starting another"
    client.release.set()
    assert _wait(base + "/api/job")["state"] == "done"


def test_the_result_says_what_the_mission_needs_and_the_craft_lacks(
    ksp_data: Path, tmp_path: Path, serve: Callable[[web.App], str]
) -> None:
    bare = {**CHUTE, "surface": []}  # no solar panels and no antenna
    base = serve(_app(ksp_data, tmp_path, plan_for(bare, "Bare")))
    result = _design(base)["result"]
    assert result["name"] == "Bare" and result["parts"] == 7  # the 12-part design without its 5 surface parts
    assert result["notes"] == [
        "the mission needs solar and no part that stays with the craft provides it",
        "the mission needs antenna and no part that stays with the craft provides it",
    ]


def test_one_run_at_a_time(ksp_data: Path, tmp_path: Path, serve: Callable[[web.App], str]) -> None:
    class Blocking(Scripted):
        """Holds the first LLM call open until the test lets it go."""

        def __init__(self, plan: list[tuple[str, dict[str, Any]]]) -> None:
            super().__init__(plan)
            self.started = threading.Event()
            self.release = threading.Event()

        def complete_tools(self, system, messages, tools, **kwargs):  # type: ignore[no-untyped-def]
            if not self.requests:
                self.started.set()
                assert self.release.wait(10)
            return super().complete_tools(system, messages, tools, **kwargs)

    client = Blocking(plan_for(CHUTE))
    base = serve(_app(ksp_data, tmp_path, client=client))
    assert _post(base + "/api/generate", {"mission": "lko_chute", "crew": 1})[0] == 200
    assert client.started.wait(10)
    assert json.loads(_get(base + "/api/job")[1])["state"] == "running"

    status, data = _post(base + "/api/generate", {"mission": "lko_chute", "crew": 1})
    assert status == 400 and data["error"] == \
        "a design or a flight is already running; wait for it to finish before starting another"

    client.release.set()
    assert _wait(base + "/api/job")["state"] == "done"

    client.plan.extend(plan_for(CHUTE))  # and the app can design again
    assert _post(base + "/api/generate", {"mission": "lko_chute", "crew": 1})[0] == 200
    assert _wait(base + "/api/job")["state"] == "done"


# ---- Install ----------------------------------------------------------------------------------


def test_install_copies_the_craft_into_a_ksp_folder(
    ksp_data: Path, tmp_path: Path, serve: Callable[[web.App], str]
) -> None:
    base = serve(_app(ksp_data, tmp_path))
    ksp = _ksp_folder(tmp_path)
    status, data = _post(base + "/api/install", {"ksp": str(ksp), "save": "default"})
    assert status == 400 and data["error"] == "generate a craft first"

    _design(base)
    status, data = _post(base + "/api/install", {"ksp": str(ksp), "save": "career"})
    assert status == 200, data
    craft = ksp / "saves" / "career" / "Ships" / "VAB" / "Test Rocket.craft"
    assert craft.read_bytes() == (tmp_path / "out" / "Test Rocket.craft").read_bytes()
    assert str(craft) in data["message"]
    assert not (ksp / "Ships").exists()  # nothing is written to kOS any more

    for body, expected in (({}, "set the KSP folder first"),
                           ({"ksp": str(tmp_path / "nowhere")}, "cannot open the KSP folder")):
        status, data = _post(base + "/api/install", body)
        assert status == 400 and expected in data["error"]


def test_the_craft_file_is_served_for_the_page_to_write_into_the_game(
    ksp_data: Path, tmp_path: Path, serve: Callable[[web.App], str]
) -> None:
    base = serve(_app(ksp_data, tmp_path))
    assert _get(base + "/api/craft/download") == (400, b'{"error": "generate a craft first"}')

    job = _design(base)
    with urllib.request.urlopen(base + "/api/craft/download") as response:
        assert response.status == 200
        assert response.headers.get("content-disposition") == 'attachment; filename="Test Rocket.craft"'
        data = response.read()
    assert data == Path(job["result"]["craft_path"]).read_bytes()  # what the page writes into the save
    assert data.startswith(b"ship = Test Rocket\n")


# ---- Launch and fly ---------------------------------------------------------------------------


def test_launch_installs_puts_the_craft_on_the_pad_and_flies_it(
    ksp_data: Path, tmp_path: Path, serve: Callable[[web.App], str]
) -> None:
    game = FakeGame()
    app, _ = _flight_app(ksp_data, tmp_path, game)
    base = serve(app)
    ksp = _ksp_folder(tmp_path)
    status, data = _post(base + "/api/launch", {"ksp": str(ksp), "save": "default"})
    assert status == 400 and data["error"] == "generate a craft first"

    _design(base)
    status, data = _post(base + "/api/launch", {"ksp": str(ksp), "save": "default"})
    assert status == 200 and data["message"] == "Launched Test Rocket from the VAB."
    assert (ksp / "saves" / "default" / "Ships" / "VAB" / "Test Rocket.craft").is_file()
    assert game.conn.space_center.launched == [("Test Rocket", False)]  # nothing on the pad is recovered away

    job = _wait(base + "/api/flight")
    assert job["state"] == "done", job
    assert job["result"] == {"ended": "orbit reached", "unsecured": [], "turns": 6, "tool_calls": 6}
    assert any(line.startswith("stage: ") for line in job["events"])
    assert any(line.startswith("wait: ") for line in job["events"])
    assert job["events"][-1] == "ended: orbit reached"
    assert game.rec.staged == 1 and game.conn.closed
    # The game ran for the two seconds the LLM waited, and every wait reported what it saw.
    assert game.conn.space_center.ut == 1_002.0
    assert not any("did not advance" in line for line in job["events"])


def test_launch_puts_on_the_pad_a_craft_the_page_has_written_into_the_game(
    ksp_data: Path, tmp_path: Path, serve: Callable[[web.App], str]
) -> None:
    # The program cannot open the KSP folder; the page wrote the craft into the save itself.
    game = FakeGame()
    app, _ = _flight_app(ksp_data, tmp_path, game)
    base = serve(app)
    _design(base)

    status, data = _post(base + "/api/launch", {"ksp": "C:\\KSP", "save": "default", "installed": True})
    assert status == 200 and data["message"] == "Launched Test Rocket from the VAB."
    assert game.conn.space_center.launched == [("Test Rocket", False)]
    assert _wait(base + "/api/flight")["result"]["ended"] == "orbit reached"

    # Without that word the program installs first, which it cannot do here; and "installed" is
    # only what the page says it is, not any truthy value.
    for body in ({"ksp": "C:\\KSP", "save": "default"}, {"ksp": "C:\\KSP", "save": "default", "installed": "yes"}):
        status, data = _post(base + "/api/launch", body)
        assert status == 400 and "cannot open the KSP folder" in data["error"]
        # No second flight was started: the page still shows the first one's result.
        assert json.loads(_get(base + "/api/flight")[1])["result"]["ended"] == "orbit reached"
    assert game.conn.space_center.launched == [("Test Rocket", False)]  # nothing more was launched


def test_fly_the_pad_flies_the_craft_that_is_already_in_the_game(
    ksp_data: Path, tmp_path: Path, serve: Callable[[web.App], str]
) -> None:
    game = FakeGame()
    game.conn.space_center.active_vessel = FakeVessel(game.rec, "Test Rocket")  # the player launched it
    app, _ = _flight_app(ksp_data, tmp_path, game)
    base = serve(app)
    _design(base)

    status, data = _post(base + "/api/fly", {})
    assert status == 200 and data["message"] == "Flying Test Rocket."
    assert game.conn.space_center.launched == []  # it was not launched again
    assert _wait(base + "/api/flight")["result"]["ended"] == "orbit reached"


def test_fly_the_pad_refuses_a_different_craft(
    ksp_data: Path, tmp_path: Path, serve: Callable[[web.App], str]
) -> None:
    game = FakeGame()  # "Test Craft" is on the pad, not the designed "Test Rocket"
    app, client = _flight_app(ksp_data, tmp_path, game)
    base = serve(app)
    _design(base)
    turns = len(client.requests)

    status, data = _post(base + "/api/fly", {})
    assert status == 400 and data["error"] == "the active vessel is 'Test Craft', not 'Test Rocket'"
    assert game.rec.writes == [] and game.conn.closed  # nothing was touched
    assert json.loads(_get(base + "/api/flight")[1])["state"] == "idle"
    assert len(client.requests) == turns  # and the LLM was not asked to fly it


def test_fly_the_pad_needs_a_design(ksp_data: Path, tmp_path: Path, serve: Callable[[web.App], str]) -> None:
    game = FakeGame()
    app, _ = _flight_app(ksp_data, tmp_path, game)
    base = serve(app)
    status, data = _post(base + "/api/fly", {})
    assert status == 400 and data["error"] == "generate a craft first"
    assert game.rec.writes == []


def test_launch_reports_what_the_game_said_and_can_be_retried(
    ksp_data: Path, tmp_path: Path, serve: Callable[[web.App], str]
) -> None:
    game = FakeGame()
    app, client = _flight_app(ksp_data, tmp_path, game)
    base = serve(app)
    ksp = _ksp_folder(tmp_path)
    _design(base)
    turns = len(client.requests)

    def connect() -> flighttools.Session:
        raise flighttools.FlightError("could not connect to KSP over kRPC (nothing on port 50000); start the kRPC "
                                      "server in the game and turn on 'Simulate in Background'")

    app._session_factory = connect
    status, data = _post(base + "/api/launch", {"ksp": str(ksp), "save": "default"})
    assert status == 400 and "could not connect to KSP over kRPC" in data["error"]
    assert json.loads(_get(base + "/api/flight")[1])["state"] == "idle"
    assert len(client.requests) == turns

    game.rec.refuse = "Launch site not clear"
    app._session_factory = lambda: game.session
    status, data = _post(base + "/api/launch", {"ksp": str(ksp), "save": "default"})
    assert status == 400 and "the launch pad already holds a vessel" in data["error"]
    assert game.conn.closed and json.loads(_get(base + "/api/flight")[1])["state"] == "idle"

    game.rec.refuse = None
    assert _post(base + "/api/launch", {"ksp": str(ksp), "save": "default"})[0] == 200
    assert _wait(base + "/api/flight")["state"] == "done"


def test_a_flight_that_fails_leaves_the_app_usable(
    ksp_data: Path, tmp_path: Path, serve: Callable[[web.App], str]
) -> None:
    game = FakeGame()
    app, client = _flight_app(ksp_data, tmp_path, game, flight=[("nope", {})] * 8)
    base = serve(app)
    ksp = _ksp_folder(tmp_path)
    _design(base)
    assert _post(base + "/api/launch", {"ksp": str(ksp), "save": "default"})[0] == 200
    job = _wait(base + "/api/flight")
    assert job["state"] == "done" and job["result"]["ended"] == "the LLM called tools wrongly 8 times; giving up"
    assert job["result"]["unsecured"] is None  # no tool ever ran, so there is nothing to undo

    client.plan.extend(FLIGHT)  # the app can fly again
    assert _post(base + "/api/fly", {})[0] == 200
    assert _wait(base + "/api/flight")["result"]["ended"] == "orbit reached"


def test_a_flight_that_cannot_be_made_safe_is_reported_as_such(
    ksp_data: Path, tmp_path: Path, serve: Callable[[web.App], str]
) -> None:
    game = FakeGame()
    game.conn.space_center.active_vessel = FakeVessel(game.rec, "Test Rocket")
    app, _ = _flight_app(ksp_data, tmp_path, game)
    base = serve(app)
    _design(base)

    class Unsafe:
        """A game that stops answering the moment the flight has to be made safe."""

        def __init__(self, inner: flighttools.Session) -> None:
            self._inner = inner
            self.cancel = inner.cancel

        def __getattr__(self, name: str) -> Any:
            return getattr(self._inner, name)

        def close(self) -> list[str]:
            return ["set the throttle to 0: the game refused to set the throttle: connection lost"]

    app._session_factory = lambda: Unsafe(game.session)
    assert _post(base + "/api/fly", {})[0] == 200
    result = _wait(base + "/api/flight")["result"]
    assert result["ended"] == "orbit reached"
    assert result["unsecured"] == ["set the throttle to 0: the game refused to set the throttle: connection lost"]


def test_stop_ends_a_flight_in_progress(ksp_data: Path, tmp_path: Path, serve: Callable[[web.App], str]) -> None:
    game = FakeGame()
    app, client = _flight_app(ksp_data, tmp_path, game)
    base = serve(app)
    ksp = _ksp_folder(tmp_path)
    _design(base)

    class Blocking(Scripted):
        """Holds the second flight turn open until the test stops the flight."""

        def __init__(self, plan: list[tuple[str, dict[str, Any]]]) -> None:
            super().__init__(plan)
            self.holding = threading.Event()
            self.release = threading.Event()

        def complete_tools(self, system, messages, tools, **kwargs):  # type: ignore[no-untyped-def]
            if not self.requests:  # the first flight turn
                self.holding.set()
                assert self.release.wait(10)
            return super().complete_tools(system, messages, tools, **kwargs)

    blocker = Blocking([])
    app.client = blocker
    assert _post(base + "/api/launch", {"ksp": str(ksp), "save": "default"})[0] == 200
    assert blocker.holding.wait(10)
    assert json.loads(_get(base + "/api/flight")[1])["state"] == "running"
    assert _post(base + "/api/stop", {}) == (200, {"stopping": True})
    blocker.release.set()

    job = _wait(base + "/api/flight")
    assert job["state"] == "done" and job["result"]["ended"] == "the flight was stopped"
    assert job["result"]["turns"] == 0  # the answer that was on its way is not used
    assert game.rec.staged == 0 and game.conn.closed
    assert _post(base + "/api/stop", {}) == (200, {"stopping": False})  # nothing left to stop


def test_stop_reaches_a_wait_as_it_begins(ksp_data: Path, tmp_path: Path, serve: Callable[[web.App], str]) -> None:
    game = FakeGame()
    game.conn.space_center.active_vessel = FakeVessel(game.rec, "Test Rocket")
    app, _ = _flight_app(ksp_data, tmp_path, game, flight=[("status", {}), ("wait", {"seconds": 60})])
    base = serve(app)
    _design(base)
    game.cancel.on_wait = app.stop_flight  # the player presses Stop as the wait begins
    assert _post(base + "/api/fly", {})[0] == 200
    job = _wait(base + "/api/flight")
    assert job["state"] == "done" and job["result"]["ended"] == "the flight was stopped"
    assert game.slept == []  # the wait returned at once: the app's own stop event reached the session
    assert game.conn.closed


def test_shutdown_stops_a_flight_and_waits_for_it_to_be_safe(
    ksp_data: Path, tmp_path: Path, serve: Callable[[web.App], str]
) -> None:
    game = FakeGame()
    app, _ = _flight_app(ksp_data, tmp_path, game)
    base = serve(app)
    ksp = _ksp_folder(tmp_path)
    _design(base)

    class Slow(Scripted):
        """Takes a moment over the first flight turn, as a real provider does."""

        def __init__(self, plan: list[tuple[str, dict[str, Any]]]) -> None:
            super().__init__(plan)
            self.holding = threading.Event()

        def complete_tools(self, system, messages, tools, **kwargs):  # type: ignore[no-untyped-def]
            if not self.requests:  # the first flight turn
                self.holding.set()
                time.sleep(0.5)
            return super().complete_tools(system, messages, tools, **kwargs)

    app.client = Slow([])
    assert _post(base + "/api/launch", {"ksp": str(ksp), "save": "default"})[0] == 200
    assert app.client.holding.wait(10)
    app.shutdown()
    job = json.loads(_get(base + "/api/flight")[1])
    assert job["state"] == "done" and job["result"]["ended"] == "the flight was stopped"
    assert game.conn.closed  # the vessel was made safe before shutdown returned
    app.shutdown()  # nothing left to stop: returns at once


# ---- Requests the page should never send ------------------------------------------------------


def test_malformed_and_unknown_requests(ksp_data: Path, tmp_path: Path, serve: Callable[[web.App], str]) -> None:
    base = serve(_app(ksp_data, tmp_path))
    status, data = _post(base + "/api/generate", b"{not json")
    assert status == 400 and data["error"] == "the request body is not JSON"
    assert _post(base + "/api/nope", {})[0] == 404
