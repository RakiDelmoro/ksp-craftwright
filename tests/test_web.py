"""The local web page: generate (the LLM designs in the background), install, launch."""

from __future__ import annotations

import importlib.util
import json
import sys
import threading
import time
import types
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable, Iterator

import pytest

from craftwright import missions, web
from conftest import CHUTE, PROGRAM, Broken, Scripted, plan_for

Install = Callable[..., Path]


@pytest.fixture()
def ksp_data(install: Install) -> Path:
    return install()


@pytest.fixture()
def app(ksp_data: Path, tmp_path: Path) -> web.App:
    return web.App(web.Paths(ksp_data, tmp_path / "out"), client=Scripted(plan_for(CHUTE)))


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


def _job(base: str) -> dict[str, Any]:
    return json.loads(_get(base + "/api/job")[1])


def _wait(base: str, timeout: float = 10.0) -> dict[str, Any]:
    deadline = time.monotonic() + timeout
    while True:
        job = _job(base)
        if job["state"] != "running" or time.monotonic() > deadline:
            return job
        time.sleep(0.02)


def _design(base: str, app: web.App | None = None) -> dict[str, Any]:
    """Generate the CHUTE design and return the finished job."""
    assert _post(base + "/api/generate", {"mission": "lko_chute", "crew": 1}) == (200, {"started": True})
    job = _wait(base)
    assert job["state"] == "done", job
    return job


def _ksp_folder(tmp_path: Path) -> Path:
    ksp = tmp_path / "KSP"
    (ksp / "GameData" / "Squad").mkdir(parents=True)
    return ksp


# ---- The page and the listing -----------------------------------------------------------------


def test_the_page_and_the_mission_listing(app: web.App, serve: Callable[[web.App], str]) -> None:
    base = serve(app)
    status, body = _get(base + "/")
    assert status == 200
    for marker in (b'id="mission"', b'id="crew"', b'id="go"', b'id="log"', b'id="script"', b'id="fly"', b"/api/job"):
        assert marker in body

    status, body = _get(base + "/api/missions")
    data = json.loads(body)
    assert status == 200
    assert [m["id"] for m in data["missions"]] == [m.id for m in missions.menu()]
    assert data["missions"][0]["crew"] == [0, 1, 3]
    assert data["defaults"] == {"mission": "hop", "ksp": "", "save": "default"}
    assert _get(base + "/nope")[0] == 404


def test_nothing_has_been_designed_yet(app: web.App, serve: Callable[[web.App], str]) -> None:
    assert _job(serve(app)) == {"state": "idle", "events": [], "error": "", "result": None}


# ---- Generate ---------------------------------------------------------------------------------


def test_generate_designs_in_the_background_and_reports_the_result(
    app: web.App, serve: Callable[[web.App], str], tmp_path: Path
) -> None:
    base = serve(app)
    job = _design(base)
    result = job["result"]

    craft_path, script_path = tmp_path / "out" / "Test Rocket.craft", tmp_path / "out" / "Test Rocket.ks"
    assert result["name"] == "Test Rocket"
    assert result["craft_path"] == str(craft_path) and craft_path.is_file()
    assert result["script_path"] == str(script_path) and script_path.read_text(encoding="utf-8") == PROGRAM
    assert result["script"] == PROGRAM and result["script_warnings"] == []
    assert result["kos"] == {"part": "kos", "disk_bytes": 500}
    assert result["notes"] == []
    assert result["parts"] == 13 and result["turns"] == 7 and result["tool_calls"] == 7
    assert result["delta_v"] >= result["required"] > 0
    assert [(s["stage"], s["engine"], s["phases"]) for s in result["stages"]] == [
        (1, "engine1", ["launch", "landing", "parachute"])]
    assert result["stages"][0]["twr"] >= 1.3
    assert [p["press"] for p in result["staging"]] == [1, 2]
    assert result["summary"] == "One stage and a chute."
    assert any(line.startswith("build: ") for line in job["events"])
    assert _job(base)["state"] == "done"  # the finished job stays readable after a reload


def test_the_result_says_what_the_mission_needs_and_the_craft_lacks(
    ksp_data: Path, tmp_path: Path, serve: Callable[[web.App], str]
) -> None:
    bare = {**CHUTE, "surface": []}  # no solar panels and no antenna
    base = serve(web.App(web.Paths(ksp_data, tmp_path / "out"), client=Scripted(plan_for(bare, "Bare"))))
    result = _design(base)["result"]
    assert result["name"] == "Bare" and result["parts"] == 8  # the 13-part design without its 5 surface parts
    assert result["notes"] == [
        "the mission needs solar and no part that stays with the craft provides it",
        "the mission needs antenna and no part that stays with the craft provides it",
    ]


def test_generate_rejects_a_bad_request_before_any_llm_call(
    ksp_data: Path, tmp_path: Path, serve: Callable[[web.App], str]
) -> None:
    client = Scripted(plan_for(CHUTE))
    base = serve(web.App(web.Paths(ksp_data, tmp_path / "out"), client=client))
    for body, expected in (({"mission": "pluto", "crew": 1}, "unknown mission"),
                           ({"mission": "lko_chute", "crew": 2}, "kerbals"),
                           ({"mission": "lko_chute", "crew": "1"}, "whole-number crew"),
                           ({"mission": 5, "crew": 1}, "whole-number crew")):
        status, data = _post(base + "/api/generate", body)
        assert status == 400 and expected in data["error"], body
    assert client.requests == []
    assert _job(base)["state"] == "idle"


def test_without_an_llm_nothing_can_be_designed(
    ksp_data: Path, tmp_path: Path, serve: Callable[[web.App], str]
) -> None:
    base = serve(web.App(web.Paths(ksp_data, tmp_path / "out")))
    status, data = _post(base + "/api/generate", {"mission": "lko_chute", "crew": 1})
    assert status == 400 and "no LLM is configured" in data["error"]
    assert _job(base)["state"] == "idle"


def test_without_kos_installed_nothing_can_be_designed(
    install: Install, tmp_path: Path, serve: Callable[[web.App], str]
) -> None:
    client = Scripted(plan_for(CHUTE))
    base = serve(web.App(web.Paths(install(kos=False), tmp_path / "out"), client=client))
    status, data = _post(base + "/api/generate", {"mission": "lko_chute", "crew": 1})
    assert status == 400 and "kOS is not installed" in data["error"]
    assert client.requests == []
    assert _job(base)["state"] == "idle"


def test_a_design_that_fails_ends_the_job_with_the_error(
    ksp_data: Path, tmp_path: Path, serve: Callable[[web.App], str]
) -> None:
    app = web.App(web.Paths(ksp_data, tmp_path / "out"), client=Broken())
    base = serve(app)
    assert _post(base + "/api/generate", {"mission": "lko_chute", "crew": 1})[0] == 200
    job = _wait(base)
    assert job["state"] == "failed" and "connection refused" in job["error"]

    app.client = Scripted(plan_for(CHUTE))  # a failed job can be retried
    assert _design(base)["result"]["name"] == "Test Rocket"


def test_one_design_at_a_time(ksp_data: Path, tmp_path: Path, serve: Callable[[web.App], str]) -> None:
    class Blocking(Scripted):
        """Holds the first LLM call open until the test lets it go."""

        def __init__(self, plan: list[tuple[str, dict[str, Any]]]) -> None:
            super().__init__(plan)
            self.started = threading.Event()
            self.release = threading.Event()

        def complete_tools(self, system, messages, tools, **kwargs):  # type: ignore[no-untyped-def]
            self.started.set()
            assert self.release.wait(10)
            return super().complete_tools(system, messages, tools, **kwargs)

    client = Blocking(plan_for(CHUTE))
    base = serve(web.App(web.Paths(ksp_data, tmp_path / "out"), client=client))
    assert _post(base + "/api/generate", {"mission": "lko_chute", "crew": 1})[0] == 200
    assert client.started.wait(10)
    assert _job(base)["state"] == "running"

    status, data = _post(base + "/api/generate", {"mission": "lko_chute", "crew": 1})
    assert status == 400 and data["error"] == "a design is already running"

    client.release.set()
    assert _wait(base)["state"] == "done"


# ---- Install ----------------------------------------------------------------------------------


def test_install_copies_the_craft_and_the_script_into_a_ksp_folder(
    ksp_data: Path, tmp_path: Path, serve: Callable[[web.App], str]
) -> None:
    base = serve(web.App(web.Paths(ksp_data, tmp_path / "out"), client=Scripted(plan_for(CHUTE))))
    ksp = _ksp_folder(tmp_path)
    status, data = _post(base + "/api/install", {"ksp": str(ksp), "save": "default"})
    assert status == 400 and data["error"] == "generate a craft first"

    _design(base)
    status, data = _post(base + "/api/install", {"ksp": str(ksp), "save": "career"})
    assert status == 200, data
    craft = ksp / "saves" / "career" / "Ships" / "VAB" / "Test Rocket.craft"
    script = ksp / "Ships" / "Script" / "boot" / "Test Rocket.ks"
    assert craft.read_bytes() == (tmp_path / "out" / "Test Rocket.craft").read_bytes()
    assert script.read_text(encoding="utf-8") == PROGRAM
    assert str(craft) in data["message"] and str(script) in data["message"]

    for body, expected in (({}, "set the KSP folder first"),
                           ({"ksp": str(tmp_path / "nowhere")}, "does not look like")):
        status, data = _post(base + "/api/install", body)
        assert status == 400 and expected in data["error"]


# ---- Launch -----------------------------------------------------------------------------------


def _fake_krpc(monkeypatch: pytest.MonkeyPatch, *, launch_error: BaseException | None = None,
               connect_error: BaseException | None = None) -> dict[str, Any]:
    """Put a stand-in for the krpc package in place; returns what the game was asked."""
    calls: dict[str, Any] = {}

    class SpaceCenter:
        def launch_vessel_from_vab(self, name: str, recover: bool = True) -> None:
            calls["launch"] = (name, recover)
            if launch_error is not None:
                raise launch_error

    class Connection:
        space_center = SpaceCenter()

        def close(self) -> None:
            calls["closed"] = True

    def connect(name: str | None = None, **kwargs: Any) -> Connection:
        calls["connect"] = (name, kwargs)
        if connect_error is not None:
            raise connect_error
        return Connection()

    monkeypatch.setitem(sys.modules, "krpc", types.SimpleNamespace(connect=connect))
    return calls


def test_launch_installs_then_asks_the_game_for_the_craft(
    app: web.App, serve: Callable[[web.App], str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    base = serve(app)
    _design(base)
    ksp = _ksp_folder(tmp_path)
    calls = _fake_krpc(monkeypatch)

    status, data = _post(base + "/api/launch", {"ksp": str(ksp), "save": "default"})
    assert status == 200, data
    assert data["message"] == "Launched Test Rocket from the VAB. The kOS boot script starts on the pad."
    assert calls["launch"] == ("Test Rocket", False)  # a vessel already on the pad is not recovered away
    assert calls["connect"][0] == "craftwright"
    assert calls["closed"] is True
    assert (ksp / "saves" / "default" / "Ships" / "VAB" / "Test Rocket.craft").is_file()
    assert (ksp / "Ships" / "Script" / "boot" / "Test Rocket.ks").read_text(encoding="utf-8") == PROGRAM


@pytest.mark.parametrize("failure, expected", [
    ({"connect_error": ConnectionRefusedError("nothing on port 50000")},
     "kRPC could not launch the craft: nothing on port 50000"),
    ({"launch_error": RuntimeError("Launch site not clear")}, "the launch pad already holds a vessel"),
])
def test_launch_reports_what_the_game_said(
    app: web.App, serve: Callable[[web.App], str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    failure: dict[str, BaseException], expected: str
) -> None:
    base = serve(app)
    _design(base)
    ksp = _ksp_folder(tmp_path)
    calls = _fake_krpc(monkeypatch, **failure)

    status, data = _post(base + "/api/launch", {"ksp": str(ksp), "save": "default"})
    assert status == 400 and expected in data["error"]
    assert calls.get("closed", False) is ("connect_error" not in failure)  # a connection that was opened is closed


@pytest.mark.skipif(importlib.util.find_spec("krpc") is not None, reason="krpc is installed here; the game is not")
def test_launch_without_the_krpc_package_says_how_to_get_it(
    app: web.App, serve: Callable[[web.App], str], tmp_path: Path
) -> None:
    base = serve(app)
    _design(base)
    ksp = _ksp_folder(tmp_path)
    status, data = _post(base + "/api/launch", {"ksp": str(ksp), "save": "default"})
    assert status == 400 and "pip install 'ksp-craftwright[launcher]'" in data["error"]
    # The files were installed first, so the craft can still be launched from the VAB by hand.
    assert (ksp / "saves" / "default" / "Ships" / "VAB" / "Test Rocket.craft").is_file()


# ---- Requests the page should never send ------------------------------------------------------


def test_malformed_and_unknown_requests(app: web.App, serve: Callable[[web.App], str]) -> None:
    base = serve(app)
    status, data = _post(base + "/api/generate", b"{not json")
    assert status == 400 and data["error"] == "the request body is not JSON"
    assert _post(base + "/api/nope", {})[0] == 404
