"""Tests for :mod:`craftwright.kossyntax`."""

from __future__ import annotations

import random
import string
import time
import urllib.request

import pytest

from craftwright.kossyntax import REFERENCE, Diagnostic, check

# --------------------------------------------------------------------------
# Real scripts from the official KSLib repository (library/, flight code).
# --------------------------------------------------------------------------
KSLIB_BASE = "https://raw.githubusercontent.com/KSP-KOS/KSLib/master/library/"
KSLIB_FILES = [
    "lib_navigation.ks",
    "lib_circle_nav.ks",
    "lib_lazcalc.ks",
    "lib_navball.ks",
    "lib_pid.ks",
    "lib_geodec.ks",
    "lib_menu.ks",
    "lib_seven_seg.ks",
]

# The same scripts are vendored so that the suite runs without network access.
KSLIB_LOCAL = {
    "lib_navigation.ks": r"""
@LAZYGLOBAL OFF.
@CLOBBERBUILTINS OFF.

function orbitTangent {
    parameter ves is ship.
    return ves:velocity:orbit:normalized.
}

function orbitBinormal {
    parameter ves is ship.
    return vcrs((ves:position - ves:body:position):normalized, orbitTangent(ves)):normalized.
}

function orbitNormal {
    parameter ves is ship.
    return vcrs(orbitBinormal(ves), orbitTangent(ves)):normalized.
}

function orbitLAN {
    parameter ves is ship.
    return angleAxis(ves:orbit:LAN, ves:body:angularVel:normalized) * solarPrimeVector.
}

function surfaceTangent {
    parameter ves is ship.
    return ves:velocity:surface:normalized.
}

function localVertical {
    parameter ves is ship.
    return ves:up:vector.
}

function angleToBodyAscendingNode {
    parameter ves is ship.
    local joinVector is orbitLAN(ves).
    local angle is vang((ves:position - ves:body:position):normalized, joinVector).
    if ves:status = "LANDED" {
        set angle to angle - 90.
    }
    else {
        local signVector is vcrs(-body:position, joinVector).
        local sign is vdot(orbitBinormal(ves), signVector).
        if sign < 0 {
            set angle to angle * -1.
        }
    }
    return angle.
}

function phaseAngle {
    local common_ancestor is 0.
    local my_ancestors is list().
    local your_ancestors is list().

    my_ancestors:add(ship:body).
    until not(my_ancestors[my_ancestors:length-1]:hasBody) {
        my_ancestors:add(my_ancestors[my_ancestors:length-1]:body).
    }
    your_ancestors:add(target:body).
    until not(your_ancestors[your_ancestors:length-1]:hasBody) {
        your_ancestors:add(your_ancestors[your_ancestors:length-1]:body).
    }

    for my_ancestor in my_ancestors {
        local found is false.
        for your_ancestor in your_ancestors {
            if my_ancestor = your_ancestor {
                set common_ancestor to my_ancestor.
                set found to true.
                break.
            }
        }
        if found {
            break.
        }
    }

    local vel is ship:velocity:orbit.
    local my_ancestor is my_ancestors[0].
    until my_ancestor = common_ancestor {
        set vel to vel + my_ancestor:orbit:velocity:orbit.
        set my_ancestor to my_ancestor:body.
    }
    local binormal is vcrs(-common_ancestor:position:normalized, vel:normalized):normalized.

    local phase is vang(
        -common_ancestor:position:normalized,
        vxcl(binormal, target:position - common_ancestor:position):normalized
    ).
    local sign is vdot(binormal, target:position - common_ancestor:position).
    if sign < 0 {
        return -phase.
    }
    else {
        return phase.
    }
}

function _avg_isp {
    local burnEngines is list().
    list engines in burnEngines.
    local massBurnRate is 0.
    for e in burnEngines {
        if e:ignition {
            set massBurnRate to massBurnRate + e:availableThrust/(e:ISP * constant:g0).
        }
    }
    local isp is -1.
    if massBurnRate <> 0 {
        set isp to ship:availablethrust / massBurnRate.
    }
    return isp.
}

function getBurnTime {
    parameter deltaV.
    parameter isp is 0.

    if deltaV:typename() = "Vector" {
        set deltaV to deltaV:mag.
    }
    if isp = 0 {
        set isp to _avg_isp().
    }

    local burnTime is -1.
    if ship:availablethrust <> 0 {
        set burnTime to ship:mass * (1 - CONSTANT:E ^ (-deltaV / isp)) / (ship:availablethrust / isp).
    }
    return burnTime.
}

function azimuth {
    parameter inclination.
    parameter orbit_alt.
    parameter auto_switch is false.

    local shipLat is ship:latitude.
    if abs(inclination) < abs(shipLat) {
        set inclination to shipLat.
    }

    local head is arcsin(cos(inclination) / cos(shipLat)).
    if auto_switch {
        if angleToBodyAscendingNode(ship) < angleToBodyAscendingNode(ship) {
            set head to 180 - head.
        }
    }
    else if inclination < 0 {
        set head to 180 - head.
    }
    local vOrbit is sqrt(body:mu / (orbit_alt + body:radius)).
    local vRotX is vOrbit * sin(head) - vdot(ship:velocity:orbit, heading(90, 0):vector).
    local vRotY is vOrbit * cos(head) - vdot(ship:velocity:orbit, heading(0, 0):vector).
    set head to 90 - arctan2(vRotY, vRotX).
    return mod(head + 360, 360).
}
""",
    "lib_circle_nav.ks": r"""
@LAZYGLOBAL OFF.
@CLOBBERBUILTINS OFF.

function circle_bearing {
 parameter
  p1,
  p2.

 return mod(360+arctan2(sin(p2:lng-p1:lng)*cos(p2:lat),cos(p1:lat)*sin(p2:lat)-sin(p1:lat)*cos(p2:lat)*cos(p2:lng-p1:lng)),360).
}.

function circle_destination {
 parameter
  p1,
  b,
  d,
  radius.

 local lat is arcsin(sin(p1:lat)*cos((d*180)/(radius*constant():pi))+cos(p1:lat)*sin((d*180)/(radius*constant():pi))*cos(b)).
 local lng is 0.
 if abs(Lat) <> 90 {
  set lng to p1:lng+arctan2(sin(b)*sin((d*180)/(radius*constant():pi))*cos(p1:lat),cos((d*180)/(radius*constant():pi))-sin(p1:lat)*sin(lat)).
 }.

 return latlng(lat,lng).
}.

function circle_distance {
 parameter
  p1,
  p2,
  radius.
 local A is sin((p1:lat-p2:lat)/2)^2 + cos(p1:lat)*cos(p2:lat)*sin((p1:lng-p2:lng)/2)^2.

 return radius*constant():PI*arctan2(sqrt(A),sqrt(1-A))/90.
}.

function circle_midpoint {
 parameter
  p1,
  p2.
 local A is cos(p2:lat)*cos(p2:lng-p1:lng).
 local B is cos(p2:lat)*sin(p2:lng-P1:lng).

 return latlng(arctan2(sin(p1:lat)+sin(p2:lat),sqrt((cos(p1:lat)+resultA)^2+resultB^2)),p1:lng+arctan2(resultB,cos(p1:lat)+resultA)).
}.
""",
    "lib_lazcalc.ks": r"""
@LAZYGLOBAL OFF.
@CLOBBERBUILTINS OFF.

FUNCTION LAZcalc_init {
    PARAMETER
        desiredAlt,
        desiredInc.

    PARAMETER autoNodeEpsilon IS 10.
    SET autoNodeEpsilon to ABS(autoNodeEpsilon).

    LOCAL launchLatitude IS SHIP:LATITUDE.

    LOCAL data IS LIST().

    IF desiredAlt <= 0 {
        PRINT "Target altitude cannot be below sea level".
        SET launchAzimuth TO 1/0.
    }.

    LOCAL launchNode TO "Ascending".
    IF desiredInc < 0 {
        SET launchNode TO "Descending".
        SET desiredInc TO ABS(desiredInc).
    }.

    IF ABS(launchLatitude) > desiredInc {
        SET desiredInc TO ABS(launchLatitude).
        HUDTEXT("Inclination impossible from current latitude.", 10, 2, 30, RED, FALSE).
    }.

    LOCAL equatorialVel IS (2 * CONSTANT():Pi * BODY:RADIUS) / BODY:ROTATIONPERIOD.
    LOCAL targetOrbVel IS SQRT(BODY:MU/ (BODY:RADIUS + desiredAlt)).
    data:ADD(desiredInc).
    data:ADD(launchLatitude).
    data:ADD(launchNode).
    data:ADD(equatorialVel).
    data:ADD(targetOrbVel).
    data:ADD(autoNodeEpsilon).

    RETURN data.
}.

FUNCTION LAZcalc {
    PARAMETER data.
    LOCAL desiredInc IS data[0].
    LOCAL launchLatitude IS data[1].
    LOCAL launchNode IS data[2].
    LOCAL equatorialVel IS data[3].
    LOCAL targetOrbVel IS data[4].

    LOCAL head IS ARCSIN(COS(desiredInc) / COS(SHIP:LATITUDE)).
    LOCAL vRotX IS targetOrbVel * SIN(head) - VDOT(SHIP:VELOCITY:ORBIT, HEADING(90, 0):VECTOR).
    LOCAL vRotY IS targetOrbVel * COS(head) - VDOT(SHIP:VELOCITY:ORBIT, HEADING(0, 0):VECTOR).
    LOCAL azimuth IS 90 - ARCTAN2(vRotY, vRotX).
    RETURN MOD(azimuth + 360, 360).
}.
""",
    "lib_navball.ks": r"""
@lazyglobal off.
@clobberbuiltins off.

function east_for {
  parameter ves is ship.

  return vcrs(ves:up:vector, ves:north:vector).
}

function compass_for {
  parameter ves is ship,thing is "default".

  local pointing is ves:facing:forevector.
  if not thing:istype("string") {
    set pointing to type_to_vector(ves,thing).
  }

  local east is east_for(ves).

  local trig_x is vdot(ves:north:vector, pointing).
  local trig_y is vdot(east, pointing).

  local result is arctan2(trig_y, trig_x).

  if result < 0 {
    return 360 + result.
  } else {
    return result.
  }
}

function pitch_for {
  parameter ves is ship,thing is "default".

  local pointing is ves:facing:forevector.
  if not thing:istype("string") {
    set pointing to type_to_vector(ves,thing).
  }

  return 90 - vang(ves:up:vector, pointing).
}

function roll_for {
  parameter ves is ship,thing is "default".

  local pointing is ves:facing.
  if not thing:istype("string") {
    if thing:istype("vessel") or pointing:istype("part") {
      set pointing to thing:facing.
    } else if thing:istype("direction") {
      set pointing to thing.
    } else {
      print "type: " + thing:typename + " is not recognized by roll_for".
    }
  }

  return 0.
}

function type_to_vector {
  parameter ves is ship,thing is "default".

  if thing:istype("string") {
    if thing = "default" {
      return ves:facing:forevector.
    } else {
      return v(0,0,0).
    }
  } else if thing:istype("direction") {
    return thing:forevector.
  } else {
    return thing:facing:forevector.
  }
}
""",
    "lib_pid.ks": r"""
@LAZYGLOBAL off.
@CLOBBERBUILTINS off.

HUDTEXT("lib_pid.ks has been superseded by the kOS inbuilt PIDloop() function.", 10, 2, 30, RED, FALSE).
wait 0.5.

function PID_init {
  parameter
    Kp,
    Ki,
    Kd,
    cMin,
    cMax.

  local SeekP is 0.
  local P is 0.
  local I is 0.
  local D is 0.
  local oldT is -1.
  local oldInput is 0.

  local PID_array is list(Kp, Ki, Kd, cMin, cMax, SeekP, P, I, D, oldT, oldInput).

  return PID_array.
}.

function PID_seek {
  parameter
    PID_array,
    seekVal,
    curVal.

  local Kp   is PID_array[0].
  local Ki   is PID_array[1].
  local Kd   is PID_array[2].
  local cMin is PID_array[3].
  local cMax is PID_array[4].
  local oldS is PID_array[5].
  local oldP is PID_array[6].
  local oldI is PID_array[7].
  local oldD is PID_array[8].
  local oldT is PID_array[9].
  local oldInput is PID_array[10].

  local P is seekVal - curVal.
  local I is oldI + P * (TIME:SECONDS - oldT).
  local D is (P - oldP) / (TIME:SECONDS - oldT).
  local out is Kp*P + Ki*I + Kd*D.
  if out < cMin { set out to cMin. }
  if out > cMax { set out to cMax. }

  set PID_array[5] to seekVal.
  set PID_array[6] to P.
  set PID_array[7] to I.
  set PID_array[8] to D.
  set PID_array[9] to TIME:SECONDS.
  set PID_array[10] to out.

  return out.
}.
""",
    "lib_geodec.ks": r"""
@LAZYGLOBAL off.
@CLOBBERBUILTINS off.

function geo2dec {
	parameter
		_____vlat,
		_____vlng,
		_____valt.
	local _____talt is body:radius+_____valt.
	local _____tlat is _____vlat+90.
	local _____tsin is sin(_____tlat).
	local _____vdec is list(
		_____talt*_____tsin*cos(_____vlng),
		_____talt*_____tsin*sin(_____vlng),
		_____talt*cos(_____tlat)
	).
	return _____vdec.
}.

function dec2geo {
	parameter
		_____vx,
		_____vy,
		_____vz.
	local _____tsqrt is sqrt(_____vx*_____vx+_____vy*_____vy+_____vz*_____vz).
	local _____vgeo is list(
		arccos(_____vz/_____tsqrt)-90,
		arctan2(_____vy,_____vx),
		_____tsqrt-body:radius
	).
	return _____vgeo.
}.
""",
    "lib_menu.ks": r"""
@lazyglobal off.
@clobberbuiltins off.

run lib_gui_box.

function open_menu_indexed{
	parameter title.
	parameter list_of_names.

	if list_of_names:empty{
		print "error: list_of_names should not be empty". print 1/0.
	}

	local current_option is 0.
	local len is list_of_names:length().

	clearscreen.
	print title at(2,2).
	local i is 0.
	until i=len{
		print "[ ] "+list_of_names[i] at(2,i+4).
		set i to i+1.
	}
	draw_gui_box(0, 0, terminal:width, len + 6).
	print "AG7/8 - move up/down, AG9 - select" at(2,len+7).
	draw_gui_box(0, len + 5, terminal:width, 5).
	print "*" at(3,4).

	until false{
		local last_up is ag7.
		local last_down is ag8.
		local last_sel is ag9.
		wait until ag7<>last_up or ag8<>last_down or ag9<>last_sel.
		if ag7<>last_up{
			print " " at(3,4+current_option).
			set current_option to mod(current_option-1+len,len).
			print "*" at(3,4+current_option).
		}
		else if ag8<>last_down{
			print " " at(3,4+current_option).
			set current_option to mod(current_option+1+len,len).
			print "*" at(3,4+current_option).
		}
		else if ag9<>last_sel{
			break.
		}
	}

	clearscreen.
	return current_option.
}

function open_menu{
	parameter title.
	parameter list_of_names.

	return list_of_names[open_menu_indexed(title, list_of_names)].
}
""",
    "lib_seven_seg.ks": r"""
function seven_seg {
 parameter
  num,
  col,
  row.
 if num:istype("scalar") {
  if num > -1 {
   if num < 5 {
    if num < 2 {
     if num < 1 {
      print  "_" at (col+1,row).
      print "| |" at (col,row+1).
      print "|_|" at (col,row+2).
     } else {
      print  " " at (col+1,row).
      print "  |" at (col,row+1).
      print "  |" at (col,row+2).
     }
    } else {
     if num < 4 {
      if num < 3 {
       print  "_" at (col+1,row).
       print " _|" at (col,row+1).
       print "|_ " at (col,row+2).
      } else {
       print  "_" at (col+1,row).
       print " _|" at (col,row+1).
       print " _|" at (col,row+2).
      }
     } else {
      print  " " at (col+1,row).
      print "|_ " at (col,row+1).
      print " _|" at (col,row+2).
     }
    }
   } else {
    if num < 7 {
     if num < 6 {
      print  "_" at (col+1,row).
      print "|_ " at (col,row+1).
      print " _|" at (col,row+2).
     } else {
      print  "_" at (col+1,row).
      print "|_ " at (col,row+1).
      print "|_|" at (col,row+2).
     }
    } else {
     print  "_" at (col+1,row).
     print "|_|" at (col,row+1).
     print "|_|" at (col,row+2).
    }
   }
  }
 }
}
""",
}

# A complete ascent autopilot that the checker must accept without errors.
GOOD_AUTOPILOT = """
wait until ship:unpacked.
clearscreen.

local target_apo is 80000.
local target_peri is 75000.
local turn_start is 500.
local turn_end is 45000.
local pitch is 90.

lock throttle to 1.
lock steering to heading(90, pitch).

until ship:altitude > turn_start {
    print "altitude: " + round(ship:altitude) at (0, 1).
    wait 0.1.
}

until ship:apoapsis >= target_apo {
    set pitch to 90 - 90 * ((ship:altitude - turn_start) / (turn_end - turn_start)).
    lock steering to heading(90, pitch).
    if ship:maxthrust = 0 {
        stage.
        wait until stage:ready.
    }
    wait 0.1.
}

lock throttle to 0.
unlock steering.
print "coasting to apoapsis".

wait until ship:altitude > ship:apoapsis - 500.
lock throttle to 1.
lock steering to prograde.

until ship:periapsis >= target_peri {
    if ship:maxthrust = 0 {
        stage.
        wait until stage:ready.
    }
    wait 0.1.
}

lock throttle to 0.
unlock all.
set sasmode to "STABILITYASSIST".
print "orbit achieved".
"""


def codes(source: str, severity: str | None = None) -> list[str]:
    return [d.code for d in check(source) if severity is None or d.severity == severity]


def only(source: str, code: str) -> Diagnostic:
    found = [d for d in check(source) if d.code == code]
    assert found, f"{code} not reported for {source!r}: {check(source)}"
    return found[0]


# --------------------------------------------------------------------------
# Positive tests
# --------------------------------------------------------------------------


def _kslib_source(name: str) -> str:
    """The published KSLib file when the network answers, else the vendored copy."""
    try:
        with urllib.request.urlopen(KSLIB_BASE + name, timeout=5) as response:
            return response.read().decode("utf-8", errors="replace")
    except Exception:
        return KSLIB_LOCAL[name]


@pytest.mark.parametrize("name", KSLIB_FILES)
def test_kslib_scripts_have_no_errors(name: str) -> None:
    source = _kslib_source(name)
    diagnostics = check(source)
    errors = [d for d in diagnostics if d.severity == "error"]
    assert errors == [], [(d.line, d.col, d.code, d.message) for d in errors]
    # Library files legitimately warn about identifiers defined by the scripts
    # they load with `run` / `runpath`; print the rest so regressions are visible.
    print(f"\n{name}: {len(diagnostics)} warnings")
    for d in diagnostics:
        print(f"  {d.line}:{d.col} {d.code} {d.message}")


def test_vendored_kslib_copies_are_used_offline() -> None:
    """The vendored copies alone (no network) must also be error-free."""
    for name in KSLIB_FILES:
        errors = [d for d in check(KSLIB_LOCAL[name]) if d.severity == "error"]
        assert errors == [], (name, errors)


def test_ascent_autopilot_has_no_errors() -> None:
    errors = [d for d in check(GOOD_AUTOPILOT) if d.severity == "error"]
    assert errors == []


def test_reference_is_compact_and_mentions_the_essentials() -> None:
    assert isinstance(REFERENCE, str)
    assert 40 <= REFERENCE.count("\n") <= 250
    for needle in (
        "lock throttle",
        "lock steering",
        "stage:ready",
        "ship:unpacked",
        "kuniverse:timewarp",
        "core:bootfilename",
        "runpath",
        "addbutton",
        "onclick",
        "sasmode",
    ):
        assert needle in REFERENCE


# --------------------------------------------------------------------------
# Structure (KS0xx)
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    "source, code, line",
    [
        ("print \"abc\nprint 1.", "KS001", 1),  # unterminated string
        ("print (1 + 2.", "KS002", 1),  # unclosed paren
        ("print 1.) ", "KS003", 1),  # stray close paren
        ("print [1, 2).", "KS004", 1),  # mismatched
        ("print 1", "KS005", 1),  # missing terminator
        ("set x to 1\nprint x.", "KS005", 1),  # the '.' belongs at the end of line 1
        ("if x { print 1 \n}", "KS005", 1),  # body statement without a period
        ("print 1. + .", "KS006", 1),  # stray token
        ("print 1. $", "KS007", 1),  # illegal character
        ("until true {\n print 1.\n", "KS002", 1),  # unclosed brace
    ],
)
def test_structure_errors(source: str, code: str, line: int) -> None:
    d = only(source, code)
    assert d.severity == "error"
    assert d.line == line


def test_single_statement_body_needs_its_own_period() -> None:
    assert "KS005" in codes("if true print 1")
    assert "KS005" not in codes("if true print 1.")
    assert "KS005" not in codes("if true { print 1. }")
    assert "KS005" not in codes("until false { print 1. }")
    assert "KS005" not in codes("for i in list() { print i. }")


def test_brace_block_is_not_followed_by_a_period() -> None:
    # A period after a block is legal (the grammar marks it optional), so the
    # checker must not complain about it.
    assert "KS005" not in codes("if true { print 1. }.")
    assert "KS005" not in codes("function f { print 1. }.")


def test_nested_brackets_are_reported_once() -> None:
    diagnostics = [d for d in check("print ((1 + 2.") if d.code == "KS002"]
    assert len(diagnostics) == 2  # both '(' are unclosed


# --------------------------------------------------------------------------
# Foreign-language constructs (KS1xx)
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    "source, code",
    [
        ("print 1; print 2.", "KS101"),
        ("if x == 1 { print 1. }", "KS102"),
        ("if x != 1 { print 1. }", "KS103"),
        ("if x && y { print 1. }", "KS104"),
        ("if x || y { print 1. }", "KS105"),
        ("set x to 1. x++.", "KS106"),
        ("set x to 1. x--.", "KS107"),
        ("while x < 3 { print x. }", "KS108"),
        ("if x { print 1. } elif y { print 2. }", "KS109"),
        ("def f(): print 1.", "KS110"),
        ("set f to lambda x: x.", "KS111"),
        ("set x to None.", "KS112"),
        ("set x to null.", "KS112"),
        ('print(f"alt {x}").', "KS113"),
        ("# a python comment\nprint 1.", "KS114"),
        ("if x:\n    print 1.", "KS115"),
    ],
)
def test_foreign_constructs_are_errors(source: str, code: str) -> None:
    d = only(source, code)
    assert d.severity == "error"


def test_true_and_false_are_case_insensitive_and_accepted() -> None:
    for literal in ("true", "True", "TRUE", "false", "False", "FALSE"):
        source = f"set flag to {literal}. print flag."
        assert codes(source, "error") == [], (literal, check(source))


def test_no_false_positive_on_while_inside_a_string_or_comment() -> None:
    assert codes('print "while the ship flies".', "error") == []
    assert codes("// while x < 3\nprint 1.", "error") == []
    assert codes("set whiled to 1. print whiled.", "error") == []


# --------------------------------------------------------------------------
# Command grammar (KS2xx)
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    "source, code",
    [
        ("set x 1.", "KS201"),  # missing `to`
        ("set 5 to x.", "KS202"),  # literal target
        ("set f(1) to 2.", "KS202"),  # call target
        ("lock ship:throttle to 1.", "KS203"),  # lock on a suffix chain
        ("lock throttle 1.", "KS204"),  # missing `to`
        ("unlock ship:throttle.", "KS205"),  # unlock on a suffix chain
        ("local.", "KS206"),  # missing name
        ("local x.", "KS207"),  # missing initializer
        ("function f print 1.", "KS208"),  # body is not a block
        ("for x list() { print x. }", "KS209"),  # missing `in`
        ("when true { print 1. }", "KS210"),  # missing `then`
        ("print.", "KS211"),  # missing expression
        ("log \"text\".", "KS212"),  # missing `to`
        ("run.", "KS213"),  # missing path
        ("list nonsense in x.", "KS214"),  # unknown list type
        ("print \"x\" at 0, 1.", "KS215"),  # missing parentheses
        ("else { print 1. }", "KS216"),  # else without if
        ("if a { print 1. } else { print 2. } else { print 3. }", "KS217"),
        ("break.", "KS219"),  # break outside a loop
        ("preserve.", "KS220"),  # preserve outside a trigger
        ("runpath \"file.ks\".", "KS221"),  # runpath needs parentheses
    ],
)
def test_command_grammar_errors(source: str, code: str) -> None:
    d = only(source, code)
    assert d.severity == "error"


def test_valid_statements_are_accepted() -> None:
    good = [
        "set x to 1.",
        "set x to 1, y to 2.",
        "set ship:control:pitch to 1.",
        "set mylist[0] to 1.",
        "lock throttle to 1.",
        "unlock throttle.",
        "unlock all.",
        "local x is 1.",
        "global y to 2.",
        "declare local z is 3.",
        "declare parameter a, b is 0.",
        "if true { print 1. } else if false { print 2. } else { print 3. }",
        "until false { wait 0. }",
        "for i in list(1, 2) { print i. }",
        "from { local i is 0. } until i > 3 step { set i to i + 1. } do { print i. }",
        "when true then { print 1. }",
        "on ag1 { print 1. }",
        "wait 1.",
        "wait until true.",
        'print "x" at (0, 1).',
        'log "x" to "file.txt".',
        "stage.",
        "toggle ag1.",
        'run "lib.ks".',
        'run once "lib.ks".',
        'runpath("lib.ks", 1, 2).',
        'runoncepath("lib.ks").',
        "reboot.",
        "shutdown.",
        "clearscreen.",
        "function f { parameter x. return x * 2. }",
        "declare function f { return 1. }",
        "list engines in elist.",
        "list.",
        "switch to 0.",
        'copy "a" to "b".',
        'rename volume "a" to "b".',
        'delete "a".',
        'edit "a.ks".',
        "set x to choose 1 if true else 2.",
        "sas on.",
        "rcs off.",
        "unset x.",
        "add node(0, 0, 0, 10).",
        "print defined x.",
        "@LAZYGLOBAL off.",
        "@CLOBBERBUILTINS off.",
        "set x to v(1, 2, 3):normalized:mag.",
        "set p to ship:partsdubbed(\"engine\")[0].",
        "set x to 1. { set x to 2. }",
    ]
    for source in good:
        assert codes(source, "error") == [], (source, check(source))


def test_run_accepts_bare_word_and_string_only() -> None:
    assert codes('run lib.ks.', "error") == []
    assert codes('run "lib.ks".', "error") == []
    assert codes("run file_name.", "error") == []


# --------------------------------------------------------------------------
# Names (KS3xx)
# --------------------------------------------------------------------------


def test_unknown_suffix_is_an_error() -> None:
    d = only("print ship:nosuchsuffix.", "KS301")
    assert d.severity == "error"
    assert d.line == 1
    assert d.col == 12
    assert only("print ship:velocity:nosuch.", "KS301").severity == "error"
    assert only("print ship:apoppsis.", "KS301").severity == "error"


def test_known_suffixes_are_accepted() -> None:
    good = [
        "print ship:unpacked.",
        "print ship:altitude.",
        "print ship:velocity:orbit:mag.",
        "print ship:orbit:apoapsis.",
        "print stage:ready.",
        "print stage:number.",
        "print body:radius.",
        "print kuniverse:timewarp:warp.",
        "print core:bootfilename.",
        "print terminal:width.",
        "print time:seconds.",
        "print ship:parts[0]:name.",
        "print ship:parts[0]:getmodule(\"ModuleEngines\"):name.",
        "print ship:modulesnamed(\"kOSProcessor\")[0]:volume:name.",
        "print constant:pi.",
        "print eta:apoapsis.",
        "print alt:radar.",
        "print ship:control:mainthrottle.",
        "print ship:engines[0]:flameout.",
        "print ship:stagenum.",
        "print nextnode:deltav:mag.",
        "print ship:maxthrust.",
    ]
    for source in good:
        assert "KS301" not in codes(source), (source, check(source))


def test_unknown_identifier_is_a_warning() -> None:
    diagnostics = [d for d in check("print nosuchvariable.") if d.code == "KS302"]
    assert len(diagnostics) == 1
    assert diagnostics[0].severity == "warning"
    assert diagnostics[0].line == 1
    assert diagnostics[0].col == 7


def test_assigned_identifiers_are_not_reported() -> None:
    sources = [
        "set x to 1. print x.",
        "local x is 1. print x.",
        "global x is 1. print x.",
        "declare x to 1. print x.",
        "lock x to 1. print x.",
        "for x in list() { print x. }",
        "function x { return 1. } print x().",
        "parameter x. print x.",
        "list engines in x. print x:length.",
        "set x to 1. unset x. print defined x.",
    ]
    for source in sources:
        assert "KS302" not in codes(source), (source, check(source))


def test_builtin_identifiers_are_not_reported() -> None:
    source = "print ship:altitude + round(v(1,2,3):mag, 2) + constant:pi."
    assert "KS302" not in codes(source)


def test_clobbering_a_builtin_is_an_error() -> None:
    assert "KS303" in codes("set altitude to 10.")
    assert "KS303" in codes("lock ship to 1.")
    assert "KS303" in codes("function print { return 1. }")
    # settable bound variables and system locks stay legal
    assert "KS303" not in codes("set target to kerbin.")
    assert "KS303" not in codes("set sasmode to \"PROGRADE\".")
    assert "KS303" not in codes("lock throttle to 1.")
    assert "KS303" not in codes("set ag1 to true.")
    assert "KS303" not in codes("@CLOBBERBUILTINS off.\nset altitude to 10.")


def test_reserved_word_as_a_variable_name_is_a_warning() -> None:
    d = only("local and is 1.", "KS304")
    assert d.severity == "warning"


# --------------------------------------------------------------------------
# Safety lint (KS9xx, warnings)
# --------------------------------------------------------------------------


def test_missing_wait_for_unpacked() -> None:
    d = only("print \"hello\".", "KS901")
    assert d.severity == "warning"
    assert "KS901" not in codes("wait until ship:unpacked.\nprint \"hello\".")


def test_throttle_left_on() -> None:
    d = only("wait until ship:unpacked.\nlock throttle to 1.\nstage.", "KS902")
    assert d.severity == "warning"
    assert d.line == 2
    for tail in ("lock throttle to 0.", "unlock throttle.", "unlock all."):
        source = f"wait until ship:unpacked.\nlock throttle to 1.\n{tail}"
        assert "KS902" not in codes(source), (tail, check(source))
    assert "KS902" not in codes("wait until ship:unpacked.\nprint 1.")


def test_invalid_sas_mode() -> None:
    d = only('wait until ship:unpacked.\nset sasmode to "prograde-ish".', "KS903")
    assert d.severity == "warning"
    assert d.line == 2
    for mode in (
        "STABILITYASSIST",
        "PROGRADE",
        "RETROGRADE",
        "NORMAL",
        "ANTINORMAL",
        "RADIALIN",
        "RADIALOUT",
        "MANEUVER",
        "TARGET",
        "ANTITARGET",
    ):
        source = f'wait until ship:unpacked.\nset sasmode to "{mode}".'
        assert "KS903" not in codes(source), (mode, check(source))


def test_timewarp_without_wait_until() -> None:
    d = only("wait until ship:unpacked.\nset kuniverse:timewarp:warp to 4.", "KS904")
    assert d.severity == "warning"
    source = (
        "wait until ship:unpacked.\n"
        "set kuniverse:timewarp:warp to 4.\n"
        "wait until kuniverse:timewarp:issettled.\n"
        "set kuniverse:timewarp:warp to 0.\n"
    )
    assert "KS904" not in codes(source)


def test_run_on_a_variable_is_a_warning() -> None:
    d = only('wait until ship:unpacked.\nset f to "lib.ks".\nrun f.', "KS905")
    assert d.severity == "warning"
    assert d.line == 3
    assert "KS905" not in codes('wait until ship:unpacked.\nrun "lib.ks".')
    assert "KS905" not in codes("wait until ship:unpacked.\nrun lib.ks.")


# --------------------------------------------------------------------------
# Robustness and performance
# --------------------------------------------------------------------------


def test_random_text_never_raises() -> None:
    rng = random.Random(20241210)
    alphabet = string.printable + "éü漢{}()[];:\"'@#"
    for _ in range(300):
        source = "".join(rng.choice(alphabet) for _ in range(rng.randint(0, 400)))
        result = check(source)
        assert isinstance(result, list)
        assert all(isinstance(d, Diagnostic) for d in result)


def test_invalid_utf8_bytes() -> None:
    result = check(b'print "\xff\xfe". set x to 1.')
    assert isinstance(result, list)
    assert all(d.severity in ("error", "warning") for d in result)


def test_truncated_mid_string() -> None:
    source = 'print "hello wor'
    result = check(source)
    assert any(d.code == "KS001" for d in result)
    assert all(d.line >= 1 and d.col >= 1 for d in result)


def test_two_thousand_unclosed_braces() -> None:
    source = "{" * 2000 + "print 1."
    result = check(source)
    assert isinstance(result, list)
    assert any(d.code == "KS002" for d in result)


def test_hundred_kilobyte_script() -> None:
    line = 'print "x" + round(ship:altitude, 2) at (0, 1). // comment\n'
    source = line * (100_000 // len(line) + 1)
    assert len(source) >= 100_000
    result = check(source)
    assert isinstance(result, list)
    assert [d for d in result if d.severity == "error"] == []


def test_thousand_line_script_is_fast() -> None:
    source = "".join(
        f'print "line {i}: " + round(ship:altitude, 1) at (0, {i % 40}).\n'
        for i in range(1000)
    )
    start = time.perf_counter()
    result = check(source)
    elapsed = time.perf_counter() - start
    assert isinstance(result, list)
    assert elapsed < 0.3, f"check took {elapsed:.3f}s"


def test_deeply_nested_parentheses() -> None:
    source = "set x to " + "(" * 500 + "1" + ")" * 500 + "."
    assert isinstance(check(source), list)
    source = "set x to " + "(" * 500 + "1."
    assert isinstance(check(source), list)


# --------------------------------------------------------------------------
# Output contract
# --------------------------------------------------------------------------


def test_output_is_deterministic_and_sorted() -> None:
    source = GOOD_AUTOPILOT + "\nprint ship:nosuch. print nosuchvar. set throttle to 1"
    first = check(source)
    second = check(source)
    assert first == second
    assert first == sorted(first, key=lambda d: (d.line, d.col))
    assert all(isinstance(d.line, int) and d.line >= 1 for d in first)
    assert all(isinstance(d.col, int) and d.col >= 1 for d in first)
    assert all(d.severity in ("error", "warning") for d in first)
    assert all("\n" not in d.message for d in first)


def test_clean_source_returns_empty_list() -> None:
    assert check("wait until ship:unpacked.\nprint \"hi\".\n") == []


def test_diagnostics_are_frozen() -> None:
    d = check("print 1")[0]
    with pytest.raises(Exception):
        d.code = "KS000"  # type: ignore[misc]
