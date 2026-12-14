"""Flight tools: what the LLM calls to fly the vessel in the running game.

The tools are a narrow window onto kRPC, the mod that lets a program control Kerbal Space Program.
The LLM flies by calling them: read the state, set the throttle, stage, point the craft, let the
game run, read again. Nothing here decides anything about the flight.

The window is deliberately small. It exposes no way to save, revert, recover a vessel, switch the
active vessel or change scene, so a mistake cannot damage the player's save. It flies one vessel:
the one that was put on the pad, for as long as that vessel is the active one.

The game is paused while the LLM thinks and runs only inside a ``wait`` (and for a moment inside
``stage``, which kRPC only returns from once the game has processed the separation). A paused game
runs no physics, so a command takes effect when the game next runs, not when it is sent.

kRPC does not zero the throttle when a client disconnects (its ``Control.Throttle``: "Unlike the
other control inputs, the throttle is not zeroed when the clients that set it disconnect"). So
:meth:`Session.close` makes the vessel safe before it closes the connection: engine off, SAS
holding, no time warp. That covers every way a flight ends here (the LLM ends it, the player
stops it, a tool error, the LLM being unreachable, Ctrl+C). It cannot cover a process that is
killed outright or a connection that drops; the README says what to do then.

``krpc`` is imported inside :func:`_connect`, so this module imports without it and without a game.
"""

from __future__ import annotations

import contextlib
import math
import time
from typing import Any, Callable, Iterator, Mapping

from .llm import validate

__all__ = ["FlightError", "VesselLost", "Session", "SAS_MODES", "connect_to"]

SAS_MODES = ("stability_assist", "prograde", "retrograde", "normal", "anti_normal", "radial", "anti_radial",
             "maneuver", "target", "anti_target")  # the members of kRPC's SASMode
_PART_GROUPS = ("legs", "gear", "parachutes", "rcs", "brakes")
_MAX_WAIT = 120.0
# The tools that change the vessel or the game clock. Until one of them has run, a flight has
# changed nothing, and there is nothing to undo when it ends.
_CHANGES = frozenset({"set_throttle", "stage", "set_sas", "set_autopilot", "set_parts", "add_maneuver_node",
                      "remove_maneuver_node", "set_time_warp"})
_STALL_HINT = ("; the kRPC server stopped answering, which it does while the game is paused if 'Pause the server "
               "when the game pauses' is on in the kRPC window: turn that off")


class FlightError(RuntimeError):
    """A flight tool was called wrongly, or the game refused the command."""


class VesselLost(FlightError):
    """The vessel this session flies is no longer the one in the game; the flight cannot go on."""


_DEFAULT_ADDRESS = "127.0.0.1"
_DEFAULT_PORT = 50000


def _split_server(server: str) -> tuple[str, int]:
    """``address`` or ``address:port`` as the address and the port to connect to; empty is kRPC's default."""
    text = server.strip()
    if not text:
        return _DEFAULT_ADDRESS, _DEFAULT_PORT
    host, colon, port = text.rpartition(":")
    if not colon:
        host, port = text, ""
    if not host or ":" in host:
        raise FlightError(f"the kRPC server must be an address or address:port, not {server!r}")
    if port and (not port.isascii() or not port.isdigit() or not 1 <= int(port) <= 65535):
        raise FlightError(f"the kRPC server's port must be a number from 1 to 65535, not {port!r}")
    return host, int(port) if port else _DEFAULT_PORT


def connect_to(server: str = "") -> Callable[[], Any]:
    """A ``connect`` for :class:`Session` that talks to the kRPC server at ``server``.

    ``server`` is ``address`` or ``address:port``; empty is kRPC's own default, 127.0.0.1:50000.
    The program need not run on the machine the game runs on, so the server can be another one.
    """
    host, port = _split_server(server)

    def connect() -> Any:
        try:
            return _connect(host, port)
        except ImportError:
            raise  # the client is missing: Session says so
        except Exception as exc:
            raise FlightError(
                f"could not connect to KSP over kRPC at {host}:{port} ({exc}); start the kRPC server in the game, "
                "make it listen on that address, and turn on 'Simulate in Background'"
            ) from exc

    return connect


def _connect(address: str = _DEFAULT_ADDRESS, port: int = _DEFAULT_PORT) -> Any:
    import krpc  # imported here so the module works without the launcher extra

    # A server that asks the player to approve each connection shows a dialog in the game, which
    # takes a person longer than the 5 seconds krpc waits by default. A network that drops the
    # connection attempt instead of refusing it is given ten seconds.
    return krpc.connect(name="craftwright", address=address, port=port, timeout=10, handshake_timeout=60)


def _schema(properties: Mapping[str, Any], required: tuple[str, ...] = ()) -> dict[str, Any]:
    return {"type": "object", "additionalProperties": False, "properties": dict(properties or {}), "required": list(required)}


def _tool(name: str, description: str, properties: Mapping[str, Any] | None = None,
          required: tuple[str, ...] = ()) -> dict[str, Any]:
    return {"name": name, "description": description, "parameters": _schema(properties, required)}


_TOOLS: tuple[dict[str, Any], ...] = (
    _tool("status", "Read the vessel's state. Returns altitude (m above sea level), vertical and horizontal "
                    "speed (m/s), orbital speed (m/s), apoapsis and periapsis (m), eccentricity, inclination (deg), "
                    "time to apoapsis and periapsis (s), mass (t), current stage number, throttle (0..1, as the game "
                    "last applied it), SAS on/off and mode, thrust and maximum thrust (kN), dynamic pressure (kPa), "
                    "g-force, air density (kg/m3), the fraction of each resource on the vessel that is left (0..1), "
                    "universal time (s), whether the autopilot is engaged, pitch, heading and roll (deg), the body "
                    "it is at and its situation, the navigation target (or null), the first maneuver node (seconds "
                    "until it and delta-v left to burn, or null), and the closest approach to the targeted body "
                    "(distance in m, seconds until, relative speed in m/s, or null)."),
    _tool("set_throttle", "Set the main throttle. 0 is off, 1 is full thrust. Engines only burn once their stage "
                          "has fired, and the new value applies when the game next runs.",
          {"value": {"type": "number", "minimum": 0, "maximum": 1, "description": "Throttle from 0 to 1."}}, ("value",)),
    _tool("stage", "Activate the next stage of the craft (ignites engines, fires decouplers, deploys parachutes, "
                   "depending on what is in that stage). Returns the new current stage number. The game runs for a "
                   "moment so the stage can fire, so whatever throttle is set applies during that moment."),
    _tool("set_sas", "Turn SAS (the stock stability assist) on or off, and choose what it holds to. The mode is "
                     "required when turning it on. SAS cannot be turned on while the autopilot is engaged: disengage "
                     "the autopilot first.",
          {"enabled": {"type": "boolean", "description": "True to turn SAS on."},
           "mode": {"type": "string", "enum": list(SAS_MODES),
                    "description": "prograde, retrograde, normal, anti_normal, radial, anti_radial, maneuver, "
                                   "target, anti_target or stability_assist. Required when enabling."}},
          ("enabled",)),
    _tool("set_autopilot", "Point the vessel with its autopilot: pitch is the angle above the horizon in degrees "
                           "(90 is straight up, 0 is level, negative is below), heading is the compass direction in "
                           "degrees (0 north, 90 east), roll is rotation about the pointing axis. Set engage=false to "
                           "hand the vessel back to SAS. The vessel turns while the game runs, not at once.",
          {"pitch": {"type": "number", "minimum": -90, "maximum": 90, "description": "Degrees above the horizon; 90 is straight up."},
           "heading": {"type": "number", "minimum": 0, "maximum": 360, "description": "Compass heading in degrees; 90 is east."},
           "roll": {"type": "number", "minimum": -180, "maximum": 180, "description": "Roll in degrees; 0 is the default."},
           "engage": {"type": "boolean", "description": "True (the default) to engage the autopilot, false to disengage it."}},
          ("pitch", "heading")),
    _tool("set_parts", "Deploy or retract groups of parts on the vessel. Only the groups given are changed. "
                       "legs are landing legs (gear is separate), and parachutes can only be deployed, never retracted.",
          {name: {"type": "boolean", "description": f"True deploys the {name}, false retracts them."} for name in _PART_GROUPS}),
    _tool("add_maneuver_node", "Create a maneuver node on the vessel's orbit at a universal time, with a delta-v "
                               "split into prograde, normal and radial components. Returns the node's total delta-v, "
                               "the delta-v still to burn, and the time until it.",
          {"ut": {"type": "number", "description": "Universal time of the burn in seconds; the current time is in status."},
           "prograde": {"type": "number", "description": "Delta-v along the direction of travel, m/s; negative slows down."},
           "normal": {"type": "number", "description": "Delta-v along the orbit normal, m/s."},
           "radial": {"type": "number", "description": "Delta-v away from the body, m/s."}},
          ("ut",)),
    _tool("remove_maneuver_node", "Remove the vessel's maneuver node."),
    _tool("wait", "Let the game run for some seconds of real time, then return the vessel's state as status does. "
                  "The game is paused while you think and runs only while you wait, so nothing moves until you do. "
                  "Use short waits and read the state in between: you cannot see what happens while you wait. The "
                  "result carries a 'warning' when the game clock did not advance, which means nothing moved.",
          {"seconds": {"type": "number", "minimum": 1, "maximum": _MAX_WAIT, "description": "Seconds to wait (1 to 120)."}},
          ("seconds",)),
    _tool("set_time_warp", "Set the game's time warp. rails is the on-rails warp factor (0 for none, 1 to 7); "
                           "physics is the physics warp factor (0 for none, 1 to 3). A factor given as 0 is left "
                           "unchanged, so set rails=0 and physics=0 does nothing. The game may lower the factor you "
                           "ask for (for example near a planet); the factor it settled on is returned. Warp only "
                           "passes time while the game runs, that is, inside a wait. Setting a rails warp factor "
                           "cuts the throttle to 0: the game cannot warp with the throttle up.",
          {"rails": {"type": "integer", "minimum": 0, "maximum": 7, "description": "On-rails warp factor, 0 to 7."},
           "physics": {"type": "integer", "minimum": 0, "maximum": 3, "description": "Physics warp factor, 0 to 3."}}),
    _tool("set_target", "Set the navigation target to a celestial body by name, or clear it.",
          {"body": {"type": "string", "description": "Name of a body, e.g. Mun, Minmus, Duna. Omit to clear the target."}}),
    _tool("end_flight", "End the flight with a reason. After this every other tool refuses.",
          {"reason": {"type": "string", "description": "Why the flight is over, in a sentence."}}, ("reason",)),
)
_BY_NAME = {t["name"]: t for t in _TOOLS}


class Session:
    """The LLM's controls for one vessel in the running game.

    ``connect`` returns a kRPC connection; it is called on the first use, not in ``__init__``. Every
    game call is wrapped: a refusal by the game comes back as :class:`FlightError` with the game's
    own message.

    ``sleep`` is how a ``wait`` passes time. ``cancel`` is a :class:`threading.Event` (or anything
    with ``wait(seconds)``): a ``wait`` returns as soon as it is set.
    """

    def __init__(self, connect: Callable[[], Any] | None = None, *, sleep: Callable[[float], None] = time.sleep,
                 cancel: Any | None = None) -> None:
        self._connect = connect or _connect
        self._sleep = sleep
        self.cancel = cancel
        self._conn: Any = None
        self._ended: str | None = None
        self._vessel_name: str | None = None  # the vessel this session flies; None until one is launched
        self._paused = False  # whether the last pause command left the game paused
        self._touched = False  # whether a tool has changed the vessel or the game clock

    # -- plumbing -------------------------------------------------------------------------------

    @property
    def tools(self) -> tuple[dict[str, Any], ...]:
        return _TOOLS

    @property
    def connected(self) -> bool:
        return self._conn is not None

    @property
    def ended(self) -> str | None:
        """Why the flight ended, once ``end_flight`` has been called."""
        return self._ended

    @property
    def vessel_name(self) -> str | None:
        """The vessel this session flies."""
        return self._vessel_name

    @property
    def paused(self) -> bool:
        """Whether the last pause command this session sent left the game paused."""
        return self._paused

    def set_paused(self, paused: bool) -> None:
        """Pause or resume the game. Not a tool: the flight loop uses it around the LLM's turns."""
        self._game(lambda: setattr(self._connection().krpc, "paused", bool(paused)), "change the game's pause state")
        self._paused = bool(paused)

    @contextlib.contextmanager
    def _running(self) -> Iterator[None]:
        """Let the game run for the duration of a call that needs physics ticks, then pause it again."""
        was_paused = self._paused
        if was_paused:
            self.set_paused(False)
        try:
            yield
        finally:
            if was_paused:
                self.set_paused(True)

    def launch(self, name: str) -> str:
        """Put the craft ``name`` from the VAB of the loaded save on the pad; returns the vessel's name.

        Not a tool: the player starts a flight, and the LLM only flies what is on the pad. A
        vessel already on the pad is never recovered away; that is the player's to deal with.
        """
        sc = self._game(lambda: self._connection().space_center, "reach the game")
        try:
            self._game(lambda: sc.launch_vessel_from_vab(name, recover=False), f"launch {name!r} from the VAB")
        except FlightError as exc:
            if "not clear" in str(exc).lower():
                raise FlightError(f"{exc}; the launch pad already holds a vessel: recover or move that one first") from exc
            raise
        vessel = self._game(lambda: sc.active_vessel, "report the active vessel")
        if vessel is None:
            raise FlightError(f"{name} was launched but the game reports no active vessel")
        self._vessel_name = self._game(lambda: vessel.name, "read the vessel name")
        return self._vessel_name

    def expect(self, name: str) -> str:
        """Fix this flight to the active vessel, which must be called ``name``; returns the name.

        Raises :class:`VesselLost` without touching the vessel when it is something else, so a
        flight never starts on a craft it was not briefed about.
        """
        vessel = self._game(lambda: self._connection().space_center.active_vessel, "report the active vessel")
        if vessel is None:
            raise VesselLost(f"there is no active vessel, so {name!r} is not in the game")
        actual = self._game(lambda: vessel.name, "read the vessel name")
        if actual != name:
            raise VesselLost(f"the active vessel is {actual!r}, not {name!r}")
        self._vessel_name = actual
        return actual

    def secure(self) -> list[str] | None:
        """Leave the vessel safe: engine off, autopilot off, SAS holding, no time warp.

        Returns ``None`` when there is nothing to make safe (the flight changed nothing, or the
        vessel is no longer in the game), an empty list when the vessel is safe, and otherwise what
        could not be done. Every step is tried even when an earlier one failed. Nothing is touched
        unless the vessel this session flies is still the active one. The game is left as it is: a
        paused game stays paused.
        """
        if self._conn is None:
            return None  # no connection: nothing was flown
        if self._vessel_name is None:
            return None  # no vessel was ever flown
        if not self._touched:
            # The flight changed nothing, so there is nothing to undo; but a vessel that was flown
            # and has since been replaced must be reported, not silently passed over.
            try:
                vessel = self._conn.space_center.active_vessel
                name = None if vessel is None else vessel.name
            except Exception:
                return None  # the game is not answering; nothing was touched
            return None if name in (None, self._vessel_name) else [
                f"{self._vessel_name!r} is no longer the active vessel, so its engine could not be switched "
                "off; whatever is active now was not touched"]
        failed: list[str] = []

        def attempt(what: str, action: Callable[[], Any]) -> Any:
            try:
                return action()
            except Exception as exc:
                failed.append(f"{what}: {exc}")
                return None

        sc = attempt("reach the game", lambda: self._conn.space_center)
        if sc is None:
            return failed
        vessel = attempt("read the active vessel", lambda: sc.active_vessel)
        if vessel is None:
            return failed or None  # destroyed or the flight scene was left: nothing to switch off
        name = attempt("read the vessel name", lambda: vessel.name)
        if name != self._vessel_name:
            failed.append(f"{self._vessel_name!r} is no longer the active vessel, so its engine could not be switched "
                          "off; whatever is active now was not touched")
            return failed
        control = attempt("read the controls", lambda: vessel.control)
        auto = attempt("read the autopilot", lambda: vessel.auto_pilot)
        if auto is not None:  # first: SAS cannot be turned on while the autopilot is engaged
            attempt("disengage the autopilot", lambda: setattr(auto, "engaged", False))
        if control is not None:
            attempt("set the throttle to 0", lambda: setattr(control, "throttle", 0.0))
            attempt("set SAS to stability assist", lambda: setattr(control, "sas_mode", _sas_mode("stability_assist")))
            attempt("turn SAS on", lambda: setattr(control, "sas", True))
        attempt("stop the rails warp", lambda: setattr(sc, "rails_warp_factor", 0))
        attempt("stop the physics warp", lambda: setattr(sc, "physics_warp_factor", 0))
        return failed

    def close(self) -> list[str] | None:
        """Make the vessel safe, close the connection, and report what could not be secured.

        Returns what :meth:`secure` returns. The session can be used again afterwards; it then
        flies whatever vessel is launched next.
        """
        failed = self.secure()
        conn, self._conn = self._conn, None
        self._vessel_name = None
        self._paused = False
        self._touched = False
        if conn is not None:
            try:
                conn.close()
            except Exception:  # closing a connection that is already gone is not an error
                pass
        return failed

    def _connection(self) -> Any:
        if self._conn is None:
            try:
                self._conn = self._connect()
            except FlightError:
                raise  # the connect function already said what failed
            except ImportError as exc:
                raise FlightError("the kRPC client is missing from this installation (the krpc package could not be imported)") from exc
            except Exception as exc:
                raise FlightError(
                    f"could not connect to KSP over kRPC ({exc}); start the kRPC server in the game "
                    "and turn on 'Simulate in Background'"
                ) from exc
        return self._conn

    def _game(self, action: Callable[[], Any], what: str) -> Any:
        """Run one call against the game; anything it refuses becomes a FlightError."""
        try:
            return action()
        except FlightError:
            raise
        except Exception as exc:
            message = f"the game refused to {what}: {exc}"
            if "stalled" in str(exc).lower():
                message += _STALL_HINT
            raise FlightError(message) from exc

    def _vessel(self) -> Any:
        """The vessel this session flies: the active one, and the same one throughout the flight.

        The name is what the game calls the vessel. A different name means the player switched
        vessel or the game loaded something else, and the flight stops rather than fly a craft it
        was not given. A vessel that is gone and comes back under the same name (a revert to
        launch, say) is flown from wherever it is now.
        """
        vessel = self._game(lambda: self._connection().space_center.active_vessel, "report the active vessel")
        if vessel is None:
            if self._vessel_name is not None:
                raise VesselLost(f"the vessel {self._vessel_name!r} is no longer in the game")
            raise FlightError("no active vessel: launch a craft first")
        name = self._game(lambda: vessel.name, "read the vessel name")
        if self._vessel_name is None:
            self._vessel_name = name
        elif name != self._vessel_name:
            raise VesselLost(f"the active vessel changed from {self._vessel_name!r} to {name!r}; a flight only "
                             f"flies the vessel it started with, {self._vessel_name!r}")
        return vessel

    # -- dispatch -------------------------------------------------------------------------------

    def call(self, name: str, arguments: Mapping[str, Any]) -> Any:
        """Run a tool by name with a JSON object of arguments."""
        if self._ended is not None and name != "end_flight":
            raise FlightError("the flight has ended")
        handler = getattr(self, f"_{name}", None) if name in _BY_NAME else None
        if handler is None or name.startswith("__"):
            raise FlightError(f"unknown tool {name!r}; available: {', '.join(_BY_NAME)}")
        # The tool's own schema decides what is valid: types, enums, bounds, unknown and missing
        # arguments, exactly as the provider checks the call before it sends it.
        args = dict(arguments)
        problems = validate(args, _BY_NAME[name]["parameters"])
        if problems:
            raise FlightError(f"{name}: " + "; ".join(problems))
        if name in _CHANGES:
            self._touched = True  # before the call: a call that fails half way has still changed something
        return handler(args)

    # -- tools ----------------------------------------------------------------------------------

    def _status(self, args: Mapping[str, Any]) -> dict[str, Any]:
        v = self._vessel()
        sc = self._conn.space_center
        flight = self._game(lambda: v.flight(), "read the flight data")
        orbit = self._game(lambda: v.orbit, "read the orbit")
        control = self._game(lambda: v.control, "read the controls")
        auto = self._game(lambda: v.auto_pilot, "read the autopilot")
        resources = self._game(lambda: v.resources, "read the resources")
        target_body = self._game(lambda: sc.target_body, "read the target")

        def fuel() -> dict[str, float]:
            out: dict[str, float] = {}
            for res in self._game(lambda: list(resources.names), "list the resources"):
                amount = self._game(lambda r=res: resources.amount(r), f"read {res}")
                cap = self._game(lambda r=res: resources.max(r), f"read {res}")
                if cap > 0:
                    out[res] = round(amount / cap, 3)
            return out

        def target() -> str | None:
            if target_body is not None:
                return self._game(lambda: target_body.name, "read the target name")
            vessel = self._game(lambda: sc.target_vessel, "read the target")
            return None if vessel is None else self._game(lambda: vessel.name, "read the target name")

        warning = ""

        def node() -> dict[str, float | None] | None:
            nonlocal warning
            try:
                nodes = self._game(lambda: list(control.nodes), "list the maneuver nodes")
            except FlightError:
                # Maneuver nodes need a tracking station upgrade; the rest of the state is still
                # what the flight acts on, so say so and carry on.
                warning = "maneuver nodes are unavailable (the tracking station needs an upgrade)"
                return None
            if not nodes:
                return None
            return {
                "eta": _r(self._game(lambda: nodes[0].time_to, "read the maneuver node")),
                "remaining_delta_v": _r(self._game(lambda: nodes[0].remaining_delta_v, "read the maneuver node")),
            }

        def approach() -> dict[str, float | None] | None:
            """The next closest approach to the targeted body, or None when no body is targeted.

            kRPC's ``next_closest_approach`` takes the target's orbit, so it needs the orbit of
            the target rather than the target itself.
            """
            if target_body is None:
                return None
            body_orbit = self._game(lambda: target_body.orbit, "read the target's orbit")
            if body_orbit is None:
                return None
            ca = self._game(lambda: orbit.next_closest_approach(body_orbit), "read the closest approach")
            if ca is None:
                return None
            distance = self._game(lambda: ca.distance, "read the closest approach")
            if not math.isfinite(distance):  # the two orbits never meet
                return None
            return {
                "distance": _r(distance),
                "time_to": _r(self._game(lambda: ca.time_to, "read the closest approach")),
                "relative_speed": _r(self._game(lambda: ca.relative_speed, "read the closest approach")),
            }

        state = {
            "vessel": self._game(lambda: v.name, "read the vessel name"),
            "situation": self._game(lambda: _enum_name(v.situation), "read the situation"),
            "body": self._game(lambda: orbit.body.name, "read the body"),
            "met": _r(self._game(lambda: v.met, "read the mission time")),
            "altitude": _r(self._game(lambda: flight.mean_altitude, "read the altitude")),
            "vertical_speed": _r(self._game(lambda: flight.vertical_speed, "read the vertical speed"), 2),
            "horizontal_speed": _r(self._game(lambda: flight.horizontal_speed, "read the horizontal speed"), 2),
            "speed": _r(self._game(lambda: flight.speed, "read the speed"), 2),
            "orbital_speed": _r(self._game(lambda: orbit.orbital_speed, "read the orbital speed"), 2),
            "apoapsis": _r(self._game(lambda: orbit.apoapsis_altitude, "read the apoapsis")),
            "periapsis": _r(self._game(lambda: orbit.periapsis_altitude, "read the periapsis")),
            "eccentricity": _r(self._game(lambda: orbit.eccentricity, "read the eccentricity"), 5),
            "inclination": _r(self._game(lambda: orbit.inclination, "read the inclination"), 3),
            "time_to_apoapsis": _r(self._game(lambda: orbit.time_to_apoapsis, "read the time to apoapsis")),
            "time_to_periapsis": _r(self._game(lambda: orbit.time_to_periapsis, "read the time to periapsis")),
            "mass": _r(self._game(lambda: v.mass, "read the mass"), 3),
            "stage": int(self._game(lambda: control.current_stage, "read the stage")),
            "throttle": _r(self._game(lambda: control.throttle, "read the throttle"), 3),
            "sas": bool(self._game(lambda: control.sas, "read SAS")),
            "sas_mode": self._game(lambda: _enum_name(control.sas_mode), "read the SAS mode"),
            "thrust": _r(self._game(lambda: v.thrust, "read the thrust"), 2),
            "max_thrust": _r(self._game(lambda: v.max_thrust, "read the maximum thrust"), 2),
            "dynamic_pressure": _r(self._game(lambda: flight.dynamic_pressure, "read the dynamic pressure"), 3),
            "g_force": _r(self._game(lambda: flight.g_force, "read the g-force"), 3),
            "atmosphere_density": _r(self._game(lambda: flight.atmosphere_density, "read the air density"), 5),
            "fuel": self._game(fuel, "read the fuel"),
            "ut": _r(self._game(lambda: sc.ut, "read the universal time")),
            "autopilot": bool(self._game(lambda: auto.engaged, "read the autopilot")),
            "pitch": _r(self._game(lambda: flight.pitch, "read the pitch"), 2),
            "heading": _r(self._game(lambda: flight.heading, "read the heading"), 2),
            "roll": _r(self._game(lambda: flight.roll, "read the roll"), 2),
            "target": self._game(target, "read the target"),
            "node": self._game(node, "read the maneuver node"),
            "closest_approach": self._game(approach, "read the closest approach"),
        }
        if warning:
            state["warning"] = warning
        return state

    def _set_throttle(self, args: Mapping[str, Any]) -> dict[str, Any]:
        value = args["value"]
        control = self._game(lambda: self._vessel().control, "read the controls")
        self._game(lambda: setattr(control, "throttle", value), "set the throttle")
        return {"throttle": value}

    def _stage(self, args: Mapping[str, Any]) -> dict[str, Any]:
        control = self._game(lambda: self._vessel().control, "read the controls")
        with self._running():  # kRPC returns from staging once the game has processed the separation
            self._game(lambda: control.activate_next_stage(), "activate the next stage")
        return {"stage": int(self._game(lambda: control.current_stage, "read the stage"))}

    def _set_sas(self, args: Mapping[str, Any]) -> dict[str, Any]:
        enabled, mode = args["enabled"], args.get("mode")
        if enabled and mode is None:
            raise FlightError("set_sas: 'mode' is required when enabling SAS")
        control = self._game(lambda: self._vessel().control, "read the controls")
        if mode is not None:
            self._game(lambda: setattr(control, "sas_mode", _sas_mode(mode)), f"set the SAS mode to {mode}")
        self._game(lambda: setattr(control, "sas", enabled), "set SAS")
        return {"sas": enabled, "sas_mode": self._game(lambda: _enum_name(control.sas_mode), "read the SAS mode")}

    def _set_autopilot(self, args: Mapping[str, Any]) -> dict[str, Any]:
        pitch, heading = args["pitch"], args["heading"]
        roll = args.get("roll", 0.0)
        engage = args.get("engage", True)
        auto = self._game(lambda: self._vessel().auto_pilot, "read the autopilot")
        if not engage:
            self._game(lambda: setattr(auto, "engaged", False), "disengage the autopilot")
            return {"autopilot": False}
        self._game(lambda: setattr(auto, "target_pitch", pitch), "set the autopilot pitch")
        self._game(lambda: setattr(auto, "target_heading", heading), "set the autopilot heading")
        self._game(lambda: setattr(auto, "target_roll", roll), "set the autopilot roll")
        self._game(lambda: setattr(auto, "engaged", True), "engage the autopilot")
        return {"autopilot": True, "pitch": pitch, "heading": heading, "roll": roll}

    def _set_parts(self, args: Mapping[str, Any]) -> dict[str, Any]:
        control = self._game(lambda: self._vessel().control, "read the controls")
        if not args:
            raise FlightError(f"set_parts: give at least one of {', '.join(_PART_GROUPS)}")
        for group, value in args.items():
            self._game(lambda g=group, v=value: setattr(control, g, v), f"set {group}")
        return dict(args)

    def _add_maneuver_node(self, args: Mapping[str, Any]) -> dict[str, Any]:
        ut = args["ut"]
        prograde, normal, radial = args.get("prograde", 0.0), args.get("normal", 0.0), args.get("radial", 0.0)
        control = self._game(lambda: self._vessel().control, "read the controls")
        node = self._game(lambda: control.add_node(ut, prograde, normal, radial), "add a maneuver node")
        return {
            "delta_v": _r(self._game(lambda: node.delta_v, "read the node"), 2),
            "remaining_delta_v": _r(self._game(lambda: node.remaining_delta_v, "read the node"), 2),
            "time_to": _r(self._game(lambda: node.time_to, "read the node")),
        }

    def _remove_maneuver_node(self, args: Mapping[str, Any]) -> dict[str, Any]:
        control = self._game(lambda: self._vessel().control, "read the controls")
        nodes = self._game(lambda: list(control.nodes), "list the maneuver nodes")
        if not nodes:
            raise FlightError("remove_maneuver_node: the vessel has no maneuver node")
        for node in nodes:
            self._game(lambda n=node: n.remove(), "remove a maneuver node")
        return {"removed": len(nodes)}

    def _wait(self, args: Mapping[str, Any]) -> dict[str, Any]:
        seconds = args["seconds"]
        clock = lambda: float(self._game(lambda: self._connection().space_center.ut, "read the universal time"))
        before = clock()
        with self._running():  # the game only moves inside a wait
            if self.cancel is not None:
                self.cancel.wait(seconds)  # returns at once once the flight has been stopped
            else:
                self._sleep(seconds)
        after = clock()
        state = self._status({})
        # The game's own clock, not the rounded copy in the state. A wait that Stop cut short says
        # nothing about whether the game simulates.
        if after <= before and not (self.cancel is not None and self.cancel.is_set()):
            state["warning"] = ("the game clock did not advance during the wait, so nothing moved: the game is not "
                                "simulating (check that 'Simulate in Background' is on in the KSP settings)")
        return state

    def _set_time_warp(self, args: Mapping[str, Any]) -> dict[str, Any]:
        rails, physics = args.get("rails", 0), args.get("physics", 0)
        sc = self._connection().space_center
        if rails:
            self._game(lambda: setattr(sc, "rails_warp_factor", rails), "set the rails warp")
        if physics:
            self._game(lambda: setattr(sc, "physics_warp_factor", physics), "set the physics warp")
        return {
            "rails": int(self._game(lambda: sc.rails_warp_factor, "read the rails warp")),
            "physics": int(self._game(lambda: sc.physics_warp_factor, "read the physics warp")),
        }

    def _set_target(self, args: Mapping[str, Any]) -> dict[str, Any]:
        sc = self._connection().space_center
        name = args.get("body")
        if not name:
            self._game(lambda: setattr(sc, "target_body", None), "clear the target")
            self._game(lambda: setattr(sc, "target_vessel", None), "clear the target")
            return {"target": None}
        bodies = self._game(lambda: dict(sc.bodies), "list the bodies")
        match = next((b for n, b in bodies.items() if n.lower() == str(name).lower()), None)
        if match is None:
            raise FlightError(f"set_target: no body named {name!r}; known bodies: {', '.join(sorted(bodies))}")
        self._game(lambda: setattr(sc, "target_body", match), f"set the target to {name}")
        return {"target": self._game(lambda: match.name, "read the target name")}

    def _end_flight(self, args: Mapping[str, Any]) -> dict[str, Any]:
        reason = args.get("reason")
        if not isinstance(reason, str) or not reason.strip():
            raise FlightError("end_flight: 'reason' must be a sentence")
        self._ended = reason
        return {"ended": True, "reason": reason}


# ---- reading helpers --------------------------------------------------------------------------


def _r(value: Any, digits: int = 1) -> float | None:
    """A game reading rounded for the LLM; None when the game has no number for it (NaN, infinity)."""
    number = float(value)
    return round(number, digits) if math.isfinite(number) else None


def _enum_name(value: Any) -> str:
    """A kRPC enum's own name, lower-cased; a fake or a plain string passes through."""
    return str(getattr(value, "name", value)).lower()


def _sas_mode(name: str) -> Any:
    """The kRPC SASMode for a name; falls back to the name itself when krpc is not installed."""
    try:
        from krpc.ksp.spacecenter import SASMode  # type: ignore[import-not-found]
    except ImportError:
        return name
    return getattr(SASMode, name)
