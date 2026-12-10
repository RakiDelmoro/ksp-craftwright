"""The flight-script step and the local web app, with a stub LLM (no network)."""

from __future__ import annotations

import json
import threading
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

import pytest

from craftwright import flight, kossyntax, parts, web
from craftwright.llm import Client, LlmError, Provider

KSP_DATA = Path(__file__).resolve().parents[1] / "ksp-data"
needs_install = pytest.mark.skipif(not (KSP_DATA / "GameData").is_dir(), reason="ksp-data/ not copied")

GOOD = """```kerboscript
wait until ship:unpacked.
sas on.
lock throttle to 1.
stage.
until ship:altitude > 1000 { print ship:altitude. }
lock throttle to 0.
unlock throttle.
unlock steering.
```"""


class Stub(Client):
    """A client that replays canned answers and records the prompts it was given."""

    def __init__(self, *answers: str) -> None:
        super().__init__(Provider("openai", "http://stub.invalid/v1", "stub-model"))
        self.answers = list(answers) or [GOOD]
        self.prompts: list[list[dict[str, str]]] = []
        self.systems: list[str] = []

    def complete(self, system, messages, *, max_tokens=4096, temperature=0.2):  # type: ignore[no-untyped-def]
        self.systems.append(system)
        self.prompts.append([dict(m) for m in messages])
        return self.answers[min(len(self.prompts) - 1, len(self.answers) - 1)]


@pytest.fixture(scope="module")
def design():  # type: ignore[no-untyped-def]
    from craftwright import designer

    return designer.design("lko", 1, parts.load(KSP_DATA))


# ---- flight ----------------------------------------------------------------------------------


@needs_install
def test_a_clean_program_passes_first_time(design) -> None:  # type: ignore[no-untyped-def]
    client = Stub()
    script = flight.write_script(design, client)
    assert script.attempts == 1 and script.model == "stub-model"
    assert script.source.startswith("wait until ship:unpacked.")
    assert "```" not in script.source
    assert [d for d in kossyntax.check(script.source) if d.severity == "error"] == []
    assert "REFERENCE" in client.systems[0] and "wait until ship:unpacked" in client.systems[0]
    assert design.name in client.prompts[0][0]["content"]


@needs_install
def test_a_broken_program_is_quoted_back_once(design) -> None:  # type: ignore[no-untyped-def]
    client = Stub("```kerboscript\nwait until ship:unpacked\nprint 1.\n```", GOOD)
    script = flight.write_script(design, client)
    assert script.attempts == 2 and len(client.prompts) == 2
    repair = client.prompts[1]
    assert repair[-2]["role"] == "assistant" and "ship:unpacked" in repair[-2]["content"]
    assert "line 1" in repair[-1]["content"] and "period" in repair[-1]["content"]
    assert script.source.startswith("wait until ship:unpacked.")


@needs_install
def test_a_program_that_stays_broken_is_refused(design) -> None:  # type: ignore[no-untyped-def]
    with pytest.raises(flight.ScriptError, match="still has errors"):
        flight.write_script(design, Stub("print ship:nonsense.", "print ship:nonsense."))


@needs_install
def test_an_empty_answer_is_refused(design) -> None:  # type: ignore[no-untyped-def]
    with pytest.raises(flight.ScriptError, match="empty program"):
        flight.write_script(design, Stub("```kerboscript\n```"))


@needs_install
def test_an_llm_failure_becomes_a_script_error(design) -> None:  # type: ignore[no-untyped-def]
    class Broken(Stub):
        def complete(self, system, messages, *, max_tokens=4096, temperature=0.2):  # type: ignore[no-untyped-def]
            raise LlmError("connection refused")

    with pytest.raises(flight.ScriptError, match="connection refused"):
        flight.write_script(design, Broken())


@pytest.mark.parametrize(
    "answer,expected",
    [
        ("print 1.", "print 1.\n"),
        ("```\nprint 1.\n```", "print 1.\n"),
        ("```kos\nprint 1.\n```", "print 1.\n"),
        ("Here you go:\n```kerboscript\nprint 1.\n```\nHope it helps.", "print 1.\n"),
        ("```kerboscript\nprint 1.\n```\n```kerboscript\nprint 2.\n```", "print 1.\n"),  # the first block is the program
        ("```kerboscript\nprint 1.", "print 1.\n"),  # a fence the model never closed
    ],
)
def test_extract_takes_the_program_out_of_the_answer(answer: str, expected: str) -> None:
    assert flight._extract(answer) == expected


# ---- web -------------------------------------------------------------------------------------


@pytest.fixture()
def app(tmp_path: Path) -> web.App:
    return web.App(web.Paths(KSP_DATA, tmp_path / "out"), client=Stub())


def _serve(app: web.App):  # type: ignore[no-untyped-def]
    server = ThreadingHTTPServer(("127.0.0.1", 0), type("_H", (web._Handler,), {"app": app}))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, f"http://127.0.0.1:{server.server_address[1]}"


def _get(url: str) -> tuple[int, bytes]:
    try:
        with urllib.request.urlopen(url) as r:
            return r.status, r.read()
    except urllib.error.HTTPError as e:
        return e.code, e.read()


def _post(url: str, body: dict) -> tuple[int, dict]:  # type: ignore[type-arg]
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"content-type": "application/json"})
    try:
        with urllib.request.urlopen(req) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


@needs_install
def test_page_and_mission_listing(app: web.App) -> None:
    server, base = _serve(app)
    try:
        status, body = _get(base + "/")
        assert status == 200 and b"ksp-craftwright" in body and b'id="mission"' in body
        status, body = _get(base + "/api/missions")
        data = json.loads(body)
        assert status == 200
        assert [m["id"] for m in data["missions"]] == [m.id for m in __import__("craftwright.missions", fromlist=["menu"]).menu()]
        assert data["missions"][0]["crew"] == [0, 1, 3]
        assert data["defaults"]["save"] == "default"
        assert _get(base + "/nope")[0] == 404
    finally:
        server.shutdown()


@needs_install
def test_generate_writes_both_files(app: web.App, tmp_path: Path) -> None:
    server, base = _serve(app)
    try:
        status, data = _post(base + "/api/generate", {"mission": "lko", "crew": 1})
        assert status == 200, data
        assert Path(data["craft_path"]).is_file() and Path(data["script_path"]).is_file()
        assert Path(data["script_path"]).read_text().startswith("wait until ship:unpacked.")
        assert data["stages"] and data["parts"] > 0
        assert isinstance(data["script_warnings"], list)
    finally:
        server.shutdown()


@needs_install
def test_generate_without_an_llm_says_so(tmp_path: Path) -> None:
    app = web.App(web.Paths(KSP_DATA, tmp_path / "out"))
    server, base = _serve(app)
    try:
        status, data = _post(base + "/api/generate", {"mission": "lko", "crew": 1})
        assert status == 400 and "CRAFTWRIGHT_LLM_MODEL" in data["error"]
    finally:
        server.shutdown()


@needs_install
def test_generate_rejects_a_bad_mission(app: web.App) -> None:
    server, base = _serve(app)
    try:
        status, data = _post(base + "/api/generate", {"mission": "pluto", "crew": 1})
        assert status == 400 and "unknown mission" in data["error"]
        status, data = _post(base + "/api/generate", {"mission": "lko", "crew": 2})
        assert status == 400 and "kerbals" in data["error"]
    finally:
        server.shutdown()


@needs_install
def test_install_copies_into_a_ksp_folder(app: web.App, tmp_path: Path) -> None:
    ksp = tmp_path / "KSP"
    (ksp / "GameData" / "Squad").mkdir(parents=True)
    server, base = _serve(app)
    try:
        assert _post(base + "/api/install", {})[1]["error"] == "generate a craft first"
        _post(base + "/api/generate", {"mission": "lko", "crew": 1})
        status, data = _post(base + "/api/install", {"ksp": str(ksp), "save": "career"})
        assert status == 200, data
        assert (ksp / "saves" / "career" / "Ships" / "VAB" / "lko_crew1.craft").is_file()
        assert (ksp / "Ships" / "Script" / "boot" / "lko_crew1.ks").is_file()
        status, data = _post(base + "/api/install", {"ksp": str(tmp_path / "nowhere"), "save": "career"})
        assert status == 400 and "does not look like" in data["error"]
    finally:
        server.shutdown()


@needs_install
def test_launch_without_krpc_installed_says_how_to_get_it(app: web.App, tmp_path: Path) -> None:
    ksp = tmp_path / "KSP"
    (ksp / "GameData" / "Squad").mkdir(parents=True)
    server, base = _serve(app)
    try:
        _post(base + "/api/generate", {"mission": "lko", "crew": 1})
        status, data = _post(base + "/api/launch", {"ksp": str(ksp), "save": "default"})
        if status != 200:
            assert "krpc" in data["error"]
        else:  # krpc is installed here: the game is not running, so the connection fails
            assert "kRPC could not launch" in data["message"] or "krpc" in data["error"]
    finally:
        server.shutdown()


def test_a_malformed_request_is_a_bad_request(app: web.App) -> None:
    server, base = _serve(app)
    try:
        req = urllib.request.Request(base + "/api/generate", data=b"{not json", headers={"content-type": "application/json"})
        try:
            urllib.request.urlopen(req)
            raise AssertionError("expected a 400")
        except urllib.error.HTTPError as e:
            assert e.code == 400 and b"not JSON" in e.read()
        assert _post(base + "/api/unknown", {})[0] == 404
    finally:
        server.shutdown()
