"""Flight tools: what the LLM calls to fly the vessel in the running game.

The tools are a narrow, safe window onto kRPC, the mod that lets a program control Kerbal Space
Program. The LLM flies by calling them: read the state, set the throttle, stage, point the craft,
wait, read again. Nothing here decides anything about the flight.

The window is deliberately small. It exposes no way to save, load, revert, recover a vessel,
switch the active vessel or change scene, so a mistake cannot damage the player's save. It only
flies the vessel that is active.

``krpc`` is imported inside :func:`_connect`, so this module imports without it and without a game.
"""

from __future__ import annotations

import time
from typing import Any, Callable, Mapping

__all__ = ["FlightError", "Session", "SAS_MODES"]

SAS_MODES = ("stability_assist", "prograde", "retrograde", "normal", "anti_normal", "radial", "anti_radial",
             "maneuver", "target", "anti_target")  # the members of kRPC's SASMode
_PART_GROUPS = ("legs", "gear", "parachutes", "rcs", "brakes")
_MAX_WAIT = 120.0


class FlightError(RuntimeError):
    """A flight tool was called wrongly, or the game refused the command."""


def _connect() -> Any:
    import krpc  # imported here so the module works without the launcher extra

    return krpc.connect(name="craftwright")


def _schema(properties: Mapping[str, Any], required: tuple[str, ...] = ()) -> dict[str, Any]:
    return {"type": "object", "additionalProperties": False, "properties": dict(properties or {}), "required": list(required)}


def _tool(name: str, description: str, properties: Mapping[str, Any] | None = None,
          required: tuple[str, ...] = ()) -> dict[str, Any]:
    return {"name": name, "description": description, "parameters": _schema(properties, required)}


_TOOLS: tuple[dict[str, Any], ...] = (
    _tool("status", "Read the vessel's state. Returns altitude (m above sea level), vertical and horizontal "
                    "speed (m/s), orbital speed (m/s), apoapsis and periapsis (m), eccentricity, inclination (deg), "
                    "time to apoapsis and periapsis (s), mass (t), current stage number, throttle (0..1), SAS on/off "
                    "and mode, thrust and maximum thrust (kN), dynamic pressure (kPa), g-force, air density (kg/m3), "
                    "the fraction of each resource on the vessel that is left (0..1), universal time (s), whether "
                    "the autopilot is engaged, pitch, heading and roll (deg), the body it is at and its situation."),
    _tool("set_throttle", "Set the main throttle. 0 is off, 1 is full thrust.",
          {"value": {"type": "number", "minimum": 0, "maximum": 1, "description": "Throttle from 0 to 1."}}, ("value",)),
    _tool("stage", "Activate the next stage of the craft (ignites engines, fires decouplers, deploys parachutes, "
                   "depending on what is in that stage). Returns the new current stage number."),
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
                           "hand the vessel back to SAS.",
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
    _tool("wait", "Wait for some real seconds while the game keeps running, then return the vessel's state as "
                  "status does. Use short waits and read the state in between: you cannot see what happens while "
                  "you wait.",
          {"seconds": {"type": "number", "minimum": 1, "maximum": _MAX_WAIT, "description": "Seconds to wait (1 to 120)."}},
          ("seconds",)),
    _tool("set_time_warp", "Set the game's time warp. rails is the on-rails warp factor (0 for none, 1 to 7); "
                           "physics is the physics warp factor (0 for none, 1 to 3). A factor given as 0 is left "
                           "unchanged, so set rails=0 and physics=0 does nothing. The game may lower the factor you "
                           "ask for (for example near a planet); the factor it settled on is returned.",
          {"rails": {"type": "integer", "minimum": 0, "maximum": 7, "description": "On-rails warp factor, 0 to 7."},
           "physics": {"type": "integer", "minimum": 0, "maximum": 3, "description": "Physics warp factor, 0 to 3."}}),
    _tool("set_target", "Set the navigation target to a celestial body by name, or clear it.",
          {"body": {"type": "string", "description": "Name of a body, e.g. Mun, Minmus, Duna. Omit to clear the target."}}),
    _tool("end_flight", "End the flight with a reason. After this every other tool refuses.",
          {"reason": {"type": "string", "description": "Why the flight is over, in a sentence."}}, ("reason",)),
)
_BY_NAME = {t["name"]: t for t in _TOOLS}


class Session:
    """The LLM's controls for the vessel that is active in the running game.

    ``connect`` returns a kRPC connection; it is called on the first tool call, not in
    ``__init__``. Every game call is wrapped: a refusal by the game comes back as
    :class:`FlightError` with the game's own message.
    """

    def __init__(self, connect: Callable[[], Any] | None = None, *, sleep: Callable[[float], None] = time.sleep) -> None:
        self._connect = connect or _connect
        self._sleep = sleep
        self._conn: Any = None
        self._ended: str | None = None

    # -- plumbing -------------------------------------------------------------------------------

    @property
    def tools(self) -> tuple[dict[str, Any], ...]:
        return _TOOLS

    @property
    def connected(self) -> bool:
        return self._conn is not None

    @property
    def paused(self) -> bool:
        return bool(self._game(lambda: self._connection().krpc.paused, "read the game's pause state"))

    def set_paused(self, paused: bool) -> None:
        """Pause or resume the game. Not a tool: the agent loop uses it between turns."""
        self._game(lambda: setattr(self._connection().krpc, "paused", bool(paused)), "change the game's pause state")

    def close(self) -> None:
        conn, self._conn = self._conn, None
        if conn is not None:
            try:
                conn.close()
            except Exception:  # closing a connection that is already gone is not an error
                pass

    def _connection(self) -> Any:
        if self._conn is None:
            try:
                self._conn = self._connect()
            except ImportError as exc:
                raise FlightError("the krpc package is not installed: pip install 'ksp-craftwright[launcher]'") from exc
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
            raise FlightError(f"the game refused to {what}: {exc}") from exc

    def _vessel(self) -> Any:
        vessel = self._game(lambda: self._connection().space_center.active_vessel, "report the active vessel")
        if vessel is None:
            raise FlightError("no active vessel: launch a craft first")
        return vessel

    # -- dispatch -------------------------------------------------------------------------------

    def call(self, name: str, arguments: Mapping[str, Any]) -> Any:
        """Run a tool by name with a JSON object of arguments."""
        if self._ended is not None and name != "end_flight":
            raise FlightError("the flight has ended")
        handler = getattr(self, f"_{name}", None) if name in _BY_NAME else None
        if handler is None or name.startswith("__"):
            raise FlightError(f"unknown tool {name!r}; available: {', '.join(_BY_NAME)}")
        args = dict(arguments)
        for key in args:
            if key not in _BY_NAME[name]["parameters"]["properties"]:
                raise FlightError(f"{name}: no argument named {key!r}")
        for key in _BY_NAME[name]["parameters"]["required"]:
            if key not in args:
                raise FlightError(f"{name}: missing required argument {key!r}")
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

        def fuel() -> dict[str, float]:
            out: dict[str, float] = {}
            for res in self._game(lambda: list(resources.names), "list the resources"):
                amount = self._game(lambda r=res: resources.amount(r), f"read {res}")
                cap = self._game(lambda r=res: resources.max(r), f"read {res}")
                if cap > 0:
                    out[res] = round(amount / cap, 3)
            return out

        return {
            "vessel": self._game(lambda: v.name, "read the vessel name"),
            "situation": self._game(lambda: _enum_name(v.situation), "read the situation"),
            "body": self._game(lambda: orbit.body.name, "read the body"),
            "met": round(self._game(lambda: v.met, "read the mission time"), 1),
            "altitude": round(self._game(lambda: flight.mean_altitude, "read the altitude"), 1),
            "vertical_speed": round(self._game(lambda: flight.vertical_speed, "read the vertical speed"), 2),
            "horizontal_speed": round(self._game(lambda: flight.horizontal_speed, "read the horizontal speed"), 2),
            "speed": round(self._game(lambda: flight.speed, "read the speed"), 2),
            "orbital_speed": round(self._game(lambda: orbit.orbital_speed, "read the orbital speed"), 2),
            "apoapsis": round(self._game(lambda: orbit.apoapsis_altitude, "read the apoapsis"), 1),
            "periapsis": round(self._game(lambda: orbit.periapsis_altitude, "read the periapsis"), 1),
            "eccentricity": round(self._game(lambda: orbit.eccentricity, "read the eccentricity"), 5),
            "inclination": round(self._game(lambda: orbit.inclination, "read the inclination"), 3),
            "time_to_apoapsis": round(self._game(lambda: orbit.time_to_apoapsis, "read the time to apoapsis"), 1),
            "time_to_periapsis": round(self._game(lambda: orbit.time_to_periapsis, "read the time to periapsis"), 1),
            "mass": round(self._game(lambda: v.mass, "read the mass"), 3),
            "stage": int(self._game(lambda: control.current_stage, "read the stage")),
            "throttle": round(self._game(lambda: control.throttle, "read the throttle"), 3),
            "sas": bool(self._game(lambda: control.sas, "read SAS")),
            "sas_mode": self._game(lambda: _enum_name(control.sas_mode), "read the SAS mode"),
            "thrust": round(self._game(lambda: v.thrust, "read the thrust"), 2),
            "max_thrust": round(self._game(lambda: v.max_thrust, "read the maximum thrust"), 2),
            "dynamic_pressure": round(self._game(lambda: flight.dynamic_pressure, "read the dynamic pressure"), 3),
            "g_force": round(self._game(lambda: flight.g_force, "read the g-force"), 3),
            "atmosphere_density": round(self._game(lambda: flight.atmosphere_density, "read the air density"), 5),
            "fuel": self._game(fuel, "read the fuel"),
            "ut": round(self._game(lambda: sc.ut, "read the universal time"), 1),
            "autopilot": bool(self._game(lambda: auto.engaged, "read the autopilot")),
            "pitch": round(self._game(lambda: flight.pitch, "read the pitch"), 2),
            "heading": round(self._game(lambda: flight.heading, "read the heading"), 2),
            "roll": round(self._game(lambda: flight.roll, "read the roll"), 2),
        }

    def _set_throttle(self, args: Mapping[str, Any]) -> dict[str, Any]:
        value = _number(args, "value", 0.0, 1.0)
        control = self._game(lambda: self._vessel().control, "read the controls")
        self._game(lambda: setattr(control, "throttle", value), "set the throttle")
        return {"throttle": value}

    def _stage(self, args: Mapping[str, Any]) -> dict[str, Any]:
        control = self._game(lambda: self._vessel().control, "read the controls")
        self._game(lambda: control.activate_next_stage(), "activate the next stage")
        return {"stage": int(self._game(lambda: control.current_stage, "read the stage"))}

    def _set_sas(self, args: Mapping[str, Any]) -> dict[str, Any]:
        enabled = _boolean(args, "enabled")
        mode = args.get("mode")
        if enabled and mode is None:
            raise FlightError("set_sas: 'mode' is required when enabling SAS")
        if mode is not None and mode not in SAS_MODES:
            raise FlightError(f"set_sas: unknown mode {mode!r}; choose one of {', '.join(SAS_MODES)}")
        control = self._game(lambda: self._vessel().control, "read the controls")
        if mode is not None:
            self._game(lambda: setattr(control, "sas_mode", _sas_mode(mode)), f"set the SAS mode to {mode}")
        self._game(lambda: setattr(control, "sas", enabled), "set SAS")
        return {"sas": enabled, "sas_mode": self._game(lambda: _enum_name(control.sas_mode), "read the SAS mode")}

    def _set_autopilot(self, args: Mapping[str, Any]) -> dict[str, Any]:
        pitch = _number(args, "pitch", -90.0, 90.0)
        heading = _number(args, "heading", 0.0, 360.0)
        roll = _number(args, "roll", -180.0, 180.0) if "roll" in args else 0.0
        engage = _boolean(args, "engage") if "engage" in args else True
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
        changed: dict[str, bool] = {}
        for group in _PART_GROUPS:
            if group in args:
                value = _boolean(args, group)
                self._game(lambda g=group, v=value: setattr(control, g, v), f"set {group}")
                changed[group] = value
        if not changed:
            raise FlightError(f"set_parts: give at least one of {', '.join(_PART_GROUPS)}")
        return changed

    def _add_maneuver_node(self, args: Mapping[str, Any]) -> dict[str, Any]:
        ut = _number(args, "ut")
        prograde = _number(args, "prograde") if "prograde" in args else 0.0
        normal = _number(args, "normal") if "normal" in args else 0.0
        radial = _number(args, "radial") if "radial" in args else 0.0
        control = self._game(lambda: self._vessel().control, "read the controls")
        node = self._game(lambda: control.add_node(ut, prograde, normal, radial), "add a maneuver node")
        return {
            "delta_v": round(self._game(lambda: node.delta_v, "read the node"), 2),
            "remaining_delta_v": round(self._game(lambda: node.remaining_delta_v, "read the node"), 2),
            "time_to": round(self._game(lambda: node.time_to, "read the node"), 1),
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
        seconds = _number(args, "seconds", 1.0, _MAX_WAIT)
        self._sleep(seconds)
        return self._status({})

    def _set_time_warp(self, args: Mapping[str, Any]) -> dict[str, Any]:
        rails = int(_number(args, "rails", 0, 7)) if "rails" in args else 0
        physics = int(_number(args, "physics", 0, 3)) if "physics" in args else 0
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


# ---- argument checks and enum names ----------------------------------------------------------


def _number(args: Mapping[str, Any], key: str, low: float | None = None, high: float | None = None) -> float:
    value = args.get(key)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise FlightError(f"{key} must be a number, got {value!r}")
    value = float(value)
    if value != value or value in (float("inf"), float("-inf")):
        raise FlightError(f"{key} must be a finite number")
    if low is not None and value < low or high is not None and value > high:
        raise FlightError(f"{key} must be between {low:g} and {high:g}, got {value:g}")
    return value


def _boolean(args: Mapping[str, Any], key: str) -> bool:
    value = args.get(key)
    if not isinstance(value, bool):
        raise FlightError(f"{key} must be true or false, got {value!r}")
    return value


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
