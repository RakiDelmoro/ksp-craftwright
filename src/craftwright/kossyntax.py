"""Static checker for kOS (Kerboscript) flight scripts.

Target: kOS 1.6.0.1 on KSP 1.12.5.  Standard library only.

``check(source)`` tokenises the script the way the kOS scanner does
(``src/kOS.Safe/Compilation/KS/Scanner.cs``), parses it with the grammar from
``src/kOS.Safe/Compilation/KS/kRISC.tpg`` (mirrored in ``doc/source/language/*.rst``)
and reports:

* KS0xx  structure (brackets, strings, statement terminators, stray tokens)
* KS1xx  C / Python constructs that do not exist in Kerboscript
* KS2xx  command grammar for the statements an autopilot uses
* KS3xx  names (unknown suffix = error, unknown identifier = warning)
* KS9xx  safety lint (warnings)

The checker never raises: any internal failure is reported as ``KS999``.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

__all__ = ["Diagnostic", "check", "REFERENCE"]


@dataclass(frozen=True, slots=True)
class Diagnostic:
    line: int  # 1-based
    col: int  # 1-based
    code: str  # stable code, e.g. "KS101"
    message: str  # one line, names the fix
    severity: str  # "error" | "warning"


# --------------------------------------------------------------------------
# Name tables.  Every table is a module-level frozenset; the comment above it
# names the kOS 1.6.0.1 sources it was generated from
# (https://github.com/KSP-KOS/KOS/tree/1.6.0.1).
# --------------------------------------------------------------------------


def _words(text: str) -> frozenset[str]:
    return frozenset(text.split())


#@@DATA-BEGIN@@
# --------------------------------------------------------------------------
# Generated tables (see the comment above each one for its source).
# --------------------------------------------------------------------------
_KEYWORD_TEXT = """
    add all and at break choose clearscreen clobberbuiltins compile copy declare defined
    delete do edit else false file for from function global if in is lazyglobal list local lock
    log not off on once or parameter preserve print reboot remove rename return run runoncepath
    runpath set shutdown stage step switch then to toggle true unlock unset until volume wait
    when
"""

_FUNCTION_TEXT = """
    ABS ADD ADDALARM ALLWAYPOINTS ANGLEAXIS ANGLEDIFF ARCCOS ARCSIN ARCTAN ARCTAN2 AT BODY
    BODYATMOSPHERE BODYEXISTS BOUNDS BUILDLIST CAREER CD CEILING CHAR CHDIR CLEARGUIS
    CLEARSCREEN CLEARVECDRAWS CONSTANT COPYPATH COPY_DEPRECATED COS CREATE CREATEDIR CREATEORBIT
    DEBUGDUMP DEBUGFREEZEGAME DELETEALARM DELETEPATH DELETE_DEPRECATED DROPPRIORITY EDIT EXISTS
    FLOOR GETVOICE GUI HEADING HIGHLIGHT HSV HSVA HUDTEXT LATLNG LEX LEXICON LIST LISTALARMS LN
    LOG10 LOGFILE LOOKDIRUP MAKEBUILTINDELEGATE MAX MIN MOD MOVEPATH NODE NOTE OPEN ORBITAT PATH
    PIDLOOP POSITIONAT PRINT PRINTAT PRINTLIST PROCESSOR PROFILERESULT Q QUEUE R RANDOM
    RANDOMSEED RANGE READJSON REBOOT REMOVE RENAME_FILE_DEPRECATED RENAME_VOLUME_DEPRECATED RGB
    RGBA ROTATEFROMTO ROUND RUN RUNONCEPATH RUNPATH SCRIPTPATH SELECTAUTOPILOTMODE SHUTDOWN SIN
    SLIDENOTE SQRT STACK STAGE STOPALLVOICES SWITCH TAN TIME TIMESPAN TIMESTAMP TOGGLEFLYBYWIRE
    TRANSFER TRANSFERALL UNCHAR UNIQUESET V VANG VCRS VDOT VECDRAW VECDRAWARGS VECTORANGLE
    VECTORCROSSPRODUCT VECTORDOTPRODUCT VECTOREXCLUDE VELOCITYAT VESSEL VOLUME VXCL WARPTO
    WAYPOINT WRITEJSON
"""

_BOUND_SETTABLE_TEXT = """
    ABORT AG1 AG10 AG2 AG3 AG4 AG5 AG6 AG7 AG8 AG9 BAYS BRAKES CHUTES CHUTESSAFE DEPLOYDRILLS
    DRILLS FUELCELLS GEAR INTAKES ISRU LADDERS LEGS LIGHTS MAPVIEW NAVMODE PANELS RADIATORS RCS
    SAS SASMODE SHIPNAME STEERING TARGET THROTTLE VESSELNAME WARP WARPMODE WHEELSTEERING
    WHEELSTEERINGPID WHEELTHROTTLE
"""

_BOUND_READONLY_TEXT = """
    ABLATOR ACTIVESHIP ADDONS AIRSPEED ALLNODES ALT ALTITUDE ANGULARMOMENTUM ANGULARVEL
    ANGULARVELOCITY APOAPSIS ARCHIVE AVAILABLETHRUST BLACK BLUE BODY CONFIG CONSTANT
    CONTROLCONNECTION CORE CYAN DONOTHING ELECTRICCHARGE ENCOUNTER ETA EVA_PROPELLANT FACING
    GEOPOSITION GRAY GREEN GREY GROUNDSPEED HASNODE HASTARGET HEADING HOMECONNECTION INTAKEAIR
    KUNIVERSE LATITUDE LIQUIDFUEL LOADDISTANCE LONGITUDE MAGENTA MASS MAXTHRUST MISSIONTIME
    MONOPROPELLANT NEXTNODE NORTH OBT OPCODESLEFT ORBIT ORE OXIDIZER PERIAPSIS PROFILERESULT
    PROGRADE PURPLE RED RETROGRADE SENSOR SENSORS SESSIONTIME SHIP SOLARPRIMEVECTOR SOLIDFUEL
    SRFPROGRADE SRFRETROGRADE STAGE STATUS STEERINGMANAGER SURFACESPEED TERMINAL TIME UP
    VELOCITY VERSION VERTICALSPEED WHITE XENONGAS YELLOW
"""

_STRUCTURE_TEXT = """
    ACTIVERESOURCE ADDON ADDONS AGGREGATERESOURCE AGXADDON ALT ARCHIVE ATMOSPHERE BODY BOOLEAN
    BOUNDS BOX BUILTINDELEGATE BUTTON CAREER COLLECTION CONFIG CONFIGKEY CONNECTION CONSTANT
    CONSUMEDRESOURCE CONSUMEDRESOURCERCS CONTROL CORE CRAFTTEMPLATE CREWMEMBER DECOUPLER
    DELEGATE DELTAV DIRECTION DOCKINGPORT ELEMENT ENGINE ENUMERABLE FILECONTENT GEOCOORDINATES
    GIMBAL GUI HIGHLIGHT HSVA IRADDON IRCONTROLGROUP IRSERVO ITERATOR KACADDON KACALARM
    KOSDELEGATE KOSPROCESSOR KUNIVERSE LABEL LAUNCHCLAMP LEXICON LIST LOADDISTANCE LOADDISTANCES
    LOCALVOLUME MANEUVERNODE MESSAGE MESSAGEQUEUE NODE NODELEGATE NOTE ORBIT ORBITABLE
    ORBITABLEVELOCITY ORBITETA PART PARTMODULE PATH PIDLOOP POPUPMENU QUEUE RANGE RCS RESOURCE
    RESOURCETRANSFER RGBA RTADDON RTADDONANTENNAMODULE SCALAR SCIENCECONTAINERMODULE SCIENCEDATA
    SCIENCEEXPERIMENTMODULE SCRIPTSSHOULDNTSEETHISTYPE_KOSPASSTHRURETURN SCROLLBOX SENSOR
    SEPARATOR SITUATIONLOADDISTANCE SKIN SLIDER SPACING STACK STAGE STEERINGMANAGER STRING
    STRUCTURE STYLE STYLERECTOFFSET STYLESTATE TERMINAL TERMINALINPUT TEXTFIELD TIMEBASE
    TIMESPAN TIMESTAMP TIMEWARP TIPDISPLAY TRADDON TRANSFER UNIQUESET USERDELEGATE VECDRAW
    VECTOR VERSION VERSIONINFO VESSEL VESSELALTITUDE VESSELSENSORS VOICE VOLUME VOLUMEDIRECTORY
    VOLUMEFILE VOLUMEITEM WAYPOINT WIDGET
"""

_SUFFIX_TEXT = """
    A ABSCENTER ABSMAX ABSMIN ABSORIGIN ACC ACCELERATION ACQUIREFORCE ACQUIRERANGE ACQUIRETORQUE
    ACTION ACTIVATE ACTIVE ACTIVEVESSEL ACTIVE_ON ACTUATION ADBIDX ADD ADDBUTTON ADDCHECKBOX
    ADDHBOX ADDHLAYOUT ADDHSLIDER ADDLABEL ADDOPTION ADDPOPUPMENU ADDRADIOBUTTON ADDSCROLLBOX
    ADDSPACING ADDSTACK ADDTEXTFIELD ADDTIPDISPLAY ADDVBOX ADDVLAYOUT ADDVSLIDER ADIABATICINDEX
    ADJUSTTORQUE AGL AGX AIRSPEED ALARMS ALIGN ALLACTIONNAMES ALLACTIONS ALLEVENTNAMES ALLEVENTS
    ALLFIELDNAMES ALLFIELDS ALLHIDDENFIELDNAMES ALLHIDDENFIELDS ALLMODULES ALLOWRESTART
    ALLOWSHUTDOWN ALLSERVOS ALLTAGGEDPARTS ALPHA ALTITUDE ALTITUDEOF ALTITUDEPOSITION
    ALTITUDEPRESSURE ALTITUDETEMPERATURE ALTITUDEVELOCITY ALTTEMP AMOUNT ANGLEERROR
    ANGULARACCELERATION ANGULARMOMENTUM ANGULARVEL ANGULARVELOCITY ANTENNAHASCONNECTION APOAPSIS
    AQUIREFORCE AQUIRERANGE AQUIRETORQUE ARCH ARGUMENTOFPERIAPSIS ASL ATEND ATM ATMTOKPA ATTACK
    AUDIOERR AUTOSWITCH AVAILABLE AVAILABLETHRUST AVAILABLETHRUSTAT AVERAGEDURATION AVOGADRO B
    BACKSPACE BEARING BG BINARY BIND BLIZZY BLUE BODY BOLTZMANN BOOTFILENAME BORDER BOTTOM
    BOTTOMALT BOTTOMALTRADAR BOUND BOUNDS BRIGHTNESS BUILD BURNTIME BURNVECTOR C CALENDAR CALL
    CANCELWARP CANDOACTIONS CANMAKENODES CANQUICKSAVE CANREVERT CANREVERTTOEDITOR
    CANREVERTTOLAUNCH CANTRACKOBJECTS CAPACITY CASE CASESENSITIVE CHANGED CHANGEEXTENSION
    CHANGENAME CHANGERATE CHARHEIGHT CHARWIDTH CHILDREN CID CLEAR CLEARTARGET CLOBBERBUILTINS
    CLOCK CLUSTERED COLLECTALL COLOR COLORUPDATER COLOUR COLOURUPDATER COM COMBINE CONFIG
    CONFIGSPEED CONFIRMED CONNECTION CONSUMEDRESOURCE CONSUMEDRESOURCES CONTAINS CONTENT CONTROL
    CONTROLFROM CONTROLPART CONTROLTORQUE COPY CORRECTEDVEC CORRECTEDVECTOR COST CRAFTLIST
    CREATE CREATEDIR CREW CREWCAPACITY CURRENT CURRENTSPEED CURRENTVOLUME CUSTOMAXIS
    CUSTOMAXISCOUNT DATA DATAAMOUNT DAY DAYS DEACTIVATE DEADBAND DEADZONE DEBUGEACHOPCODE
    DEBUGLOG DECAY DECOUPLEDIN DECOUPLER DECOUPLERS DEFAULTFONTSIZE DEFAULTHEIGHT
    DEFAULTLOADDISTANCE DEFAULTWIDTH DEGTORAD DELAY DELETE DELETERIGHT DELTAV DELTAVASL
    DELTAVVACUUM DENSITY DEPLOY DEPLOYED DESCENTANGLES DESCENTGRADES DESCENTMODES DESCRIPTION
    DESTINATION DIRECTION DISPLAY DISPOSE DISTANCE DOACTION DOCKEDSHIPNAME DOCKINGPORTS
    DOCKWATCHERS DOEVENT DOWNCURSORONE DRAGGABLE DRYMASS DTERM DUMP DUMPDATA DURATION
    DYNAMICPRESSURE E ECCENTRICITY EDITOR EJECTIONFORCE ELEMENT ELEMENTS EMPTY ENABLED
    ENABLETORQUEADJUST ENDCURSOR ENDFREQUENCY ENDSWITH ENGINES ENTER EPOCH EPSILON ERROR
    ERRORSUM ESCAPING ETA EXCLUSIVE EXISTS EXPANDED EXPERIENCE EXPERIENCEVALUE EXTENSION EXTENTS
    EXTRADELAY FACING FILEPATH FILES FIND FINDAT FINDLAST FINDLASTAT FLAMEOUT FLYING FOCUSED
    FOCUSED_ON FONT FONTSIZE FORCEACTIVE FORCECALC FORCESETACTIVEVESSEL FORE FOREBYTHROTTLE
    FOREENABLED FOREVECTOR FORMAT FORWARDKEY FREESPACE FREQUENCY FUELCROSSFEED FUELFLOW
    FUELSTABILITY FULL FULLTHRUST FURTHESTCORNER G G0 GENDER GEOPOSITION GEOPOSITIONLATLNG
    GEOPOSITIONOF GET GETCHAR GETCRAFT GETFIELD GETHIDDENFIELD GETMODULE GETMODULEBYINDEX
    GETTARGET GETVERSION GETVERSIONMAJOR GETVERSIONMINOR GETVERSIONPATCH GIMBAL GOAL GRAV GREEN
    GROUNDED GROUNDSPEED GROUNDSTATIONS GROUPS GUI H HALWAYS HAS HASACTION HASADDON HASBODY
    HASCHAR HASCONNECTION HASDATA HASEVENT HASEXTENSION HASFIELD HASGIMBAL HASHIDDENFIELD
    HASIMPACT HASKEY HASKSCCONNECTION HASLOCALCONTROL HASMODULE HASNEXTPATCH HASOBT HASOCEAN
    HASORBIT HASPARENT HASPARTER HASPARTNER HASPHYSICS HASSENDER HASSOLIDSURFACE HASSUFFIX
    HASTARGET HASVALUE HEADING HEIGHT HEX HIDE HIGHLIGHT HOMECURSOR HOUR HOURS HOURSPERDAY HOVER
    HOVER_ON HSTRETCH HTML HUE ID IDEALGAS IGNITION IGNITIONS IGNOREERROR IMAGE IMPACTPOS
    INCLINATION INDEX INDEXOF INHERITANCE INOPERABLE INPUT INSERT INVERSE INVERTED IPADDRESS IPU
    IR ISCONNECTED ISDEAD ISDECOUPLED ISFILE ISFREEMOVING ISINTEGER ISMOVING ISOPEN ISP ISPARENT
    ISPAT ISPLAYING ISSELECTED ISSERIALIZABLE ISSETTLED ISTYPE ISVALID ISVERTWO ISVERTWOFOUR
    ISVERTWOTWO ITERATOR ITERM JOIN KAC KD KERBALTYPE KEYDOWNLENGTH KEYS KI KP KPATOATM KSCDELAY
    LABEL LAN LANDED LASTINDEXOF LASTSAMPLETIME LAT LATITUDE LAUNCHCRAFT LAUNCHCRAFTFROM
    LAUNCHCRAFTWITHCREWFROM LAUNCHSITE LEFT LEFTCURSORONE LENGTH LEX LEXICON LIGHT LIGHTSOFF
    LIGHTSON LIMIT LIST LNG LOAD LOADDISTANCE LOADED LOCK LOCKED LONGITUDE
    LONGITUDEOFASCENDINGNODE LOOP LOOPBACK MAG MAINTHROTTLE MAJOR MARGIN MASS MASSFLOW
    MATCHESPATTERN MAX MAXCFGPOSITION MAXFUELFLOW MAXMASSFLOW MAXOUTPUT MAXPOSITION
    MAXPOSSIBLETHRUST MAXPOSSIBLETHRUSTAT MAXSTOPPINGTIME MAXTHRUST MAXTHRUSTAT MAXVISIBLE
    MEANANOMALYATEPOCH MEASUREDTORQUE MESSAGE MESSAGES MIN MINCFGPOSITION MINOR MINOUTPUT
    MINPOSITION MINTHROTTLE MINUTE MINUTES MODE MODES MODULES MODULESINGROUP MODULESNAMED MOI
    MOLARMASS MOVECENTER MOVELEFT MOVENEXTPRESET MOVEPREVPRESET MOVERIGHT MOVETO MU MULTIMODE
    NAME NEARSURFACE NEUTRAL NEUTRALIZE NEUTRALIZECUSTOMAXES NEXT NEXTDECOUPLER NEXTNODE
    NEXTPATCH NEXTPATCHETA NEXTSEPARATOR NODEPOSITION NODETYPE NORMAL NORMALIZED NORMAL_ON NORTH
    NOTES NUMBER OBEYHIDEUI OBT ON ONCHANGE ONCLICK ONCONFIRM ONRADIOCHANGE ONTOGGLE OPEN
    OPTIONS OPTIONSUFFIX ORBIT ORBITINGCHILDREN ORIGINBODY ORIGINEDITOR OUTPUT OVERFLOW OXYGEN
    PACK PADDING PADLEFT PADRIGHT PAGEDOWNCURSOR PAGEUPCURSOR PARENT PART PARTCOUNT PARTNER
    PARTS PARTSDUBBED PARTSDUBBEDPATERN PARTSDUBBEDPATTERN PARTSERVOS PARTSINGROUP PARTSNAMED
    PARTSNAMEDPATTERN PARTSTAGGED PARTSTAGGEDPATTERN PARTSTITLED PARTSTITLEDPATTERN PATCH
    PATCHES PATCHLIMIT PAUSE PEEK PERIAPSIS PERIOD PHYSICSDELTAT PHYSICSRATELIST PI
    PILOTCUSTOMAXIS PILOTCUSTOMAXISCOUNT PILOTFORE PILOTMAINTHROTTLE PILOTNEUTRAL PILOTPITCH
    PILOTPITCHTRIM PILOTROLL PILOTROLLTRIM PILOTROTATION PILOTSTARBOARD PILOTTOP
    PILOTTRANSLATION PILOTWHEELSTEER PILOTWHEELSTEERTRIM PILOTWHEELTHROTTLE
    PILOTWHEELTHROTTLETRIM PILOTYAW PILOTYAWTRIM PITCH PITCHANGLE PITCHENABLED PITCHERROR
    PITCHPID PITCHTORQUEADJUST PITCHTORQUEFACTOR PITCHTRIM PITCHTS PLANNEDVEC PLANNEDVECTOR PLAY
    POINTY POP PORTFACING POSITION POSITIONERROR POSSIBLETHRUST POSSIBLETHRUSTAT
    POWERCONSUMPTION POWERREQUIREMENT PRELAUNCH PRES PRESSED PRESSUREFED PRIMARYMODE PROGRADE
    PTERM PUSH Q QUICKLOAD QUICKLOADFROM QUICKSAVE QUICKSAVELIST QUICKSAVETO R RADAR RADIALOUT
    RADIOVALUE RADIUS RADTODEG RAILSRATELIST RANGE RATE RATELIST RATIO RAWTORQUE RCS READALL
    READY REALTIME REALWORLDTIME RECEIVEDAT RED REENGAGEDDISTANCE REENGAGEDISTANCE RELCENTER
    RELEASE RELMAX RELMIN RELORIGIN REMAINING REMOVE REMOVESYMMETRY RENAMEABLE REPEAT
    REPEATPERIOD REPLACE REQUIREDFLOW RERUNNABLE RESET RESETDESCENTPROFILE RESETPIDS
    RESETTODEFAULT RESIZEWATCHERS RESOURCE RESOURCES RESOURCESLEX RESPONSESPEED RETROGRADE
    RETURN REVERSE REVERSEITERATOR REVERSEKEY REVERTTO REVERTTOEDITOR REVERTTOLAUNCH RICHTEXT
    RIGHT RIGHTCURSORONE RIGHTVECTOR ROLL ROLLANGLE ROLLCONTROLANGLERANGE ROLLENABLED ROLLERROR
    ROLLPID ROLLTORQUEADJUST ROLLTORQUEFACTOR ROLLTRIM ROLLTS ROOT ROOTPART ROTATION
    ROTATIONANGLE ROTATIONEPSILONMAX ROTATIONPERIOD RSTATEVECTOR RT S SAFE SATURATION SCALE
    SCIENCEVALUE SEALEVELISP SEALEVELPRESSURE SECOND SECONDS SEGMENTS SELECTIONCOLOR
    SEMIMAJORAXIS SEMIMINORAXIS SENDER SENDMESSAGE SENSORS SENTAT SEPARATEDIN SEPARATOR
    SEPARATORS SERVOS SETCUSTOMAXIS SETFIELD SETPOINT SETTARGET SHIP SHIPNAME SHOW
    SHOWANGULARVECTORS SHOWFACINGVECTORS SHOWONLY SHOWSTEERINGSTATS SHUTDOWN SIZE SIZECLASS SKIN
    SLISP SOICHANGEWATCHERS SOIRADIUS SPEED SPLASHED SPLIT SQRMAGNITUDE SRFPROGRADE
    SRFRETROGRADE STAGE STAGED STAGEDELTAV STAGENUM STARBOARD STARBOARDENABLED START STARTSWITH
    STARTTRACKING STARTUPDATER STARVECTOR STAT STATE STATUS STEP STOP STOPTRACKING STRING STYLE
    SUBLIST SUBORBITAL SUBSTRING SUFFIXNAMES SUPPRESSAUTOPILOT SURFACE SURFACESPEED SUSTAIN
    SWITCHVESSELWATCHERS SYMMETRYCOUNT SYMMETRYPARTNER SYMMETRYTYPE TAG TAKEPRESS TARGET
    TARGETABLE TARGETBODY TARGETTORQUE TELNET TEMP TEMPO TERMVELOCITY TERRAINHEIGHT TEXT
    TEXTCOLOR TEXTUPDATER THROTTLELOCK THRUST THRUSTLIMIT THRUSTVECTORS TIME TIMETILLIMPACT
    TIMEWARP TITLE TOGGLE TOGGLEABLE TOGGLEMODE TOLOWER TONUMBER TOOLTIP TOP TOPENABLED
    TOPVECTOR TORQUEEPSILONMAX TORQUEEPSILONMIN TORQUEPSILONMAX TORQUEPSILONMIN TOSCALAR
    TOSTRING TOUPPER TOURIST TPORT TR TRAIT TRANSFERRED TRANSITION TRANSLATION TRANSMIT
    TRANSMITVALUE TRIM TRIMEND TRIMSTART TRUEANOMALY TYPE TYPENAME UCP UID ULLAGE UNDOCK
    UNDOCKWATCHERS UNLOAD UNPACK UNPACKED UP UPCURSORONE UPDATE UPVECTOR V VACUUM VACUUMISP
    VALUE VALUES VALWAYS VEC VECTOR VECTORUPDATER VECUPDATER VELOCITY VERBOSE VERSION
    VERTICALSPEED VESSEL VISIBLE VISP VISUALBEEP VOLUME VSTATEVECTOR VSTRETCH WARP WARPTO WAVE
    WETMASS WHEELSTEER WHEELSTEERTRIM WHEELTHROTTLE WHEELTHROTTLETRIM WIDGETS WIDTH WIPING
    WORDWRAP WRITE WRITECSVFILES WRITELN X Y YAW YAWANGLE YAWENABLED YAWERROR YAWPID
    YAWTORQUEADJUST YAWTORQUEFACTOR YAWTRIM YAWTS YEAR YEARS Z
"""

_MODULE_TEXT = """
    KOSPROCESSOR MODULEABLATOR MODULEACTIVERADIATOR MODULEAEROSURFACE MODULEALTERNATOR
    MODULEANALYSISRESOURCE MODULEANCHOREDDECOUPLER MODULEANIMATEGENERIC MODULEANIMATEHEAT
    MODULEANIMATIONGROUP MODULEASTEROID MODULEASTEROIDANALYSIS MODULEASTEROIDDRILL
    MODULEASTEROIDINFO MODULEASTEROIDRESOURCE MODULEBIOMESCANNER MODULECARGOBAY MODULECARGOPART
    MODULECOLORCHANGER MODULECOMET MODULECOMETANALYSIS MODULECOMETDRILL MODULECOMETINFO
    MODULECOMETRESOURCE MODULECOMMAND MODULECONDUCTIONMULTIPLIER MODULECONTROLSURFACE
    MODULECOREHEAT MODULEDATATRANSMITTER MODULEDECOUPLE MODULEDEPLOYABLEANTENNA
    MODULEDEPLOYABLEPART MODULEDEPLOYABLERADIATOR MODULEDEPLOYABLESOLARPANEL MODULEDOCKINGNODE
    MODULEDRAGMODIFIER MODULEENGINES MODULEENGINESFX MODULEENVIROSENSOR MODULEEVACHUTE
    MODULEEXPERIENCEMANAGEMENT MODULEFUELJETTISON MODULEGENERATOR MODULEGIMBAL MODULEGPS
    MODULEGRAPPLENODE MODULEGROUNDPART MODULEINVENTORYPART MODULEJETTISON MODULEKERBNETACCESS
    MODULELIFTINGSURFACE MODULELIGHT MODULEORBITALSCANNER MODULEORBITALSURVEYOR
    MODULEOVERHEATDISPLAY MODULEPARACHUTE MODULEPARTFIREWORK MODULEPARTVARIANTS
    MODULEPROBECONTROLPOINT MODULEPROCEDURALFAIRING MODULERCSFX MODULEREACTIONWHEEL
    MODULERESOURCECONVERTER MODULERESOURCEDRAIN MODULERESOURCEHARVESTER MODULERESOURCEINTAKE
    MODULERESOURCESCANNER MODULESAS MODULESCIENCECONTAINER MODULESCIENCECONVERTER
    MODULESCIENCEEXPERIMENT MODULESCIENCELAB MODULESTATUSLIGHT MODULESTRUCTURALNODE
    MODULESTRUCTURALNODETOGGLE MODULESURFACEFX MODULETESTSUBJECT MODULETOGGLECROSSFEED
    MODULETRIPLOGGER MODULEWHEELBASE MODULEWHEELBOGEY MODULEWHEELBRAKES MODULEWHEELDAMAGE
    MODULEWHEELDEPLOYMENT MODULEWHEELLOCK MODULEWHEELMOTOR MODULEWHEELMOTORSTEERING
    MODULEWHEELSTEERING MODULEWHEELSUSPENSION
"""

_FIELD_TEXT = """
    ALLOWSHUTDOWN ATMCHANGEFLOW AUTOCUTSPEED CANOPYNAME CAPNAME CHUTEMAXTEMP
    CHUTETHERMALMASSPERAREA CLAMPMINAIRPRESSURE CLAMPPROPRECEIVED DEPLOYALTITUDE DEPLOYMENTSPEED
    DIRECTTHROTTLEEFFECTNAME DISENGAGEEFFECTNAME DRAWGAUGE EJECTIONFORCE ENGAGEEFFECTNAME
    ENGINEACCELERATIONSPEED ENGINEDECELERATIONSPEED ENGINEID ENGINESPOOLIDLE ENGINESPOOLTIME
    ENGINETYPE EXHAUSTDAMAGE EXHAUSTDAMAGEDISTANCEOFFSET EXHAUSTDAMAGEMULTIPLIER EXPLOSIVENODEID
    FLAMEOUTBAR FLAMEOUTEFFECTNAME FLOWCAPMULT FLOWMULTCAP FULLYDEPLOYEDANIMATION
    FULLYDEPLOYEDDRAG FXOFFSET HEATPRODUCTION IGNITIONTHRESHOLD IGNOREFORISP INVERTCANOPY
    ISOMNIDECOUPLER KEY LOCALPOSITION MACHHEATMULT MACHHEATMULTBASE MACHLIMIT MAXTHRUST MENUNAME
    MINAIRPRESSURETOOPEN MINRESTOLEAVE MINTHRUST NONTHRUSTMOTOR POWEREFFECTNAME RATIO
    RESOURCEFLOWMODE RUNNINGEFFECTNAME SEMIDEPLOYEDANIMATION SEMIDEPLOYEDDRAG
    SEMIDEPLOYMENTSPEED SPOOLEFFECTNAME STAGINGDISABLETEXT STAGINGENABLED STAGINGENABLETEXT
    STOWEDDRAG THROTTLELOCKED THRUSTVECTORTRANSFORMNAME USEATMCURVE USEENGINERESPONSETIME
    USEVELCURVE USEVELOCITYCURVE
"""

_RESOURCE_TEXT = """
    ABLATOR ELECTRICCHARGE EVA_PROPELLANT INTAKEAIR LIQUIDFUEL MONOPROPELLANT ORE OXIDIZER
    SOLIDFUEL XENONGAS
"""

_BODY_TEXT = """
    BOP DUNA EELOO EVE GILLY IKE JOOL KERBIN LAYTHE MINMUS MOHO MUN POL SUN TYLO VALL
"""

_LIST_TEXT = """
    BODIES DOCKINGPORTS ELEMENTS ENGINES FILES FONTS PARTS PROCESSORS RCS RESOURCES SENSORS
    TARGETS VOLUMES
"""
#@@DATA-END@@

# Reserved words of the scanner/grammar:
# src/kOS.Safe/Compilation/KS/kRISC.tpg (terminals), src/kOS.Safe/Compilation/KS/Scanner.cs
# and doc/source/language/syntax.rst ("Instructions and Keywords").
KEYWORDS = _words(_KEYWORD_TEXT)

# Built-in functions: every ``[Function("name")]`` attribute in
# src/kOS.Safe/Function/*.cs, src/kOS/Function/*.cs, src/kOS.Safe/Encapsulation/*.cs,
# src/kOS.Safe/Persistence/*.cs, plus every ``.. function::`` directive in
# doc/source/{math,commands,structures}/**.rst and the function sections of
# doc/source/commands/files.rst.
FUNCTIONS = _words(_FUNCTION_TEXT)

# Bound variables, split the way kOS's AssertNoSetBuiltinViolation does
# (src/kOS.Safe/Compilation/KS/Compiler.cs BuiltInIdentifierType):
#   BOUND_SETTABLE  has an AddSetter (SET may target it: set target to ... .)
#   BOUND_READONLY  has only an AddGetter (SET / LOCK / FUNCTION on it is refused)
# Source: AddGetter/AddSetter/AddBoundVariable in src/kOS/Binding/*.cs, the ship-suffix
# shortcut list in src/kOS/Suffixed/VesselTarget.cs, the alias table and resource list in
# doc/source/bindings.rst, and the stock resource names in ksp-data/GameData/Squad/Resources/*.cfg.
BOUND_SETTABLE = _words(_BOUND_SETTABLE_TEXT)
BOUND_READONLY = _words(_BOUND_READONLY_TEXT)
BOUND_VARIABLES = BOUND_SETTABLE | BOUND_READONLY

# Structure names: ``[KOSNomenclature("...")]`` in src/kOS.Safe and src/kOS plus every
# ``.. structure::`` directive in doc/source/structures/**/*.rst.
STRUCTURES = _words(_STRUCTURE_TEXT)

# Suffixes: every ``AddSuffix(...)`` / ``AddGlobalSuffix(...)`` name in
# src/kOS.Safe/Encapsulation and src/kOS/Suffixed (all structures), every
# ``.. attribute::`` / ``.. method::`` directive and ``:attr:``/``:meth:`` role in
# doc/source/structures/**/*.rst and doc/source/addons/*.rst, the colour table of
# doc/source/structures/misc/colors.rst and the addon ids in src/kOS/AddOns/*/Addon.cs.
SUFFIXES = _words(_SUFFIX_TEXT)

# Part module names found in ksp-data/GameData/Squad/Parts/**/*.cfg
# (``MODULE { name = ... }``).  kOS exposes modules through Part:MODULES (a list of these
# names), Part:GETMODULE("name") and Vessel:MODULESNAMED("name")
# (doc/source/general/parts_and_partmodules.rst); the names are whitelisted so that a
# module name written as a suffix is not reported.
PART_MODULE_NAMES = _words(_MODULE_TEXT)

# KSPField names of the stock modules an autopilot touches, read from
# ksp-data/GameData/Squad/Parts/**/*.cfg for ModuleEngines, ModuleEnginesFX,
# ModuleDecouple, ModuleParachute and kOSProcessor
# (doc/source/general/parts_and_partmodules.rst, doc/source/general/kospartmodule.rst).
PART_MODULE_FIELDS = _words(_FIELD_TEXT)

# Resource names usable as ``ship:<resource>`` / ``stage:<resource>`` suffixes
# (doc/source/bindings.rst "Resource Types", ksp-data/GameData/Squad/Resources/*.cfg).
RESOURCES = _words(_RESOURCE_TEXT)

# Celestial body names, which kOS registers as bound variables
# (src/kOS/Binding/BindingsUniverse.cs); names taken from doc/source/**/*.rst.
BODY_NAMES = _words(_BODY_TEXT)

# ``LIST <type>`` keywords: the ``switch (listType)`` cases of
# src/kOS/Function/BuildList.cs (doc/source/commands/list.rst).
LIST_TYPES = _words(_LIST_TEXT)

# SAS modes accepted by ``SET SASMODE TO "<mode>".``
# doc/source/commands/flight/systems.rst (SASMODE): PROGRADE, RETROGRADE, NORMAL,
# ANTINORMAL, RADIALOUT, RADIALIN, TARGET, ANTITARGET, MANEUVER, STABILITYASSIST,
# STABILITY; a null or empty string defaults to stability assist.
SAS_MODES = frozenset(
    {
        "STABILITYASSIST",
        "STABILITY",
        "PROGRADE",
        "RETROGRADE",
        "NORMAL",
        "ANTINORMAL",
        "RADIALIN",
        "RADIALOUT",
        "MANEUVER",
        "TARGET",
        "ANTITARGET",
        "",
    }
)

# ``LOCK``-only flight controls (doc/source/bindings.rst "Controls that must be used
# with LOCK", src/kOS.Safe/Compilation/KS/UserFunction.cs systemLocks).
SYSTEM_LOCKS = frozenset({"THROTTLE", "STEERING", "WHEELTHROTTLE", "WHEELSTEERING"})

# Words that mean something else in Python / C / Java and that an LLM tends to emit.
_PYTHON_WORDS = {
    "while": ("KS108", "kOS has no 'while' loop; use 'until <not condition> { }'"),
    "elif": ("KS109", "kOS has no 'elif'; write 'else if'"),
    "def": ("KS110", "kOS has no 'def'; write 'function <name> { }'"),
    "lambda": ("KS111", "kOS has no 'lambda'; use an anonymous function '{ ... }' or a delegate 'name@'"),
    "none": ("KS112", "kOS has no 'None'; use 'false' or an empty string"),
    "null": ("KS112", "kOS has no 'null'; use 'false' or an empty string"),
}

# Two-character sequences that are not Kerboscript tokens.
_BAD_OPERATORS = {
    ";": ("KS101", "kOS has no ';' statement separator; end every statement with '.'"),
    "==": ("KS102", "kOS equality is a single '='; write 'a = b'"),
    "!=": ("KS103", "kOS not-equal is '<>'; write 'a <> b'"),
    "&&": ("KS104", "kOS has no '&&'; write 'and'"),
    "||": ("KS105", "kOS has no '||'; write 'or'"),
    "++": ("KS106", "kOS has no '++'; write 'set x to x + 1.'"),
    "--": ("KS107", "kOS has no '--'; write 'set x to x - 1.'"),
}

# Words the expression grammar always reads as operators/booleans, so they cannot
# be used as variable names (kRISC.tpg: expr / unary_expr / and_expr / or_expr / atom).
_RESERVED_NAMES = frozenset({"true", "false", "not", "and", "or", "choose", "defined"})

KNOWN_NAMES = (
    KEYWORDS
    | FUNCTIONS
    | BOUND_VARIABLES
    | STRUCTURES
    | BODY_NAMES
    | LIST_TYPES
    | {w.upper() for w in _PYTHON_WORDS}
)

KNOWN_SUFFIXES = SUFFIXES | PART_MODULE_NAMES | PART_MODULE_FIELDS | RESOURCES | BODY_NAMES

# Names kOS 1.4+ refuses to let a script clobber (doc/source/language/variables.rst
# "Clobbering Built-in names"; src/kOS.Safe/Compilation/KS/Compiler.cs
# AssertNoSetBuiltinViolation / AssertNoLockBuiltinViolation / AssertNoFuncBuiltinViolation).
#   SET: built-in functions, read-only bound variables AND the system locks
#        (so `set throttle to 0.` is a compile error; use `lock throttle to 0.`)
#   LOCK / FUNCTION: built-in functions and read-only bound variables
#   FUNCTION additionally: the four system locks
CLOBBERABLE = FUNCTIONS | BOUND_READONLY
CLOBBERABLE_SET = CLOBBERABLE | SYSTEM_LOCKS
CLOBBERABLE_FUNCTION = CLOBBERABLE | SYSTEM_LOCKS

_MAX_DEPTH = 100


# --------------------------------------------------------------------------
# Tokenizer (mirrors src/kOS.Safe/Compilation/KS/Scanner.cs)
# --------------------------------------------------------------------------

_WS = re.compile(r"\s+")
_STRING = re.compile(r'@?"("""|[^"])*"')
_DOUBLE = re.compile(r"(?:\d+(?:_\d*)*)?\.\d+(?:_\d*)*")
_INTEGER = re.compile(r"\d[_\d]*")
_SCI = re.compile(r"e[+-]?\d[_\d]*", re.IGNORECASE)
_FILEIDENT = re.compile(r"[^\W\d]\w*(?:\.[^\W\d]\w*)*")
_IDENT = re.compile(r"[^\W\d]\w*")

_KEYWORD_LIST = sorted(
    {
        "set", "to", "is", "if", "else", "until", "step", "do", "lock", "unlock", "print",
        "at", "on", "toggle", "wait", "when", "then", "off", "stage", "clearscreen", "add",
        "remove", "log", "break", "preserve", "declare", "defined", "local", "global",
        "parameter", "function", "return", "switch", "copy", "from", "rename", "volume",
        "file", "delete", "edit", "run", "runpath", "runoncepath", "once", "compile", "list",
        "reboot", "shutdown", "for", "unset", "choose", "in", "all", "not", "and", "or",
        "true", "false", "lazyglobal", "clobberbuiltins",
    },
    key=len,
    reverse=True,
)
_KW = re.compile(r"(?:" + "|".join(_KEYWORD_LIST) + r")\b", re.IGNORECASE)

_TWO_CHAR = ("<>", ">=", "<=", "==", "!=", "&&", "||", "++", "--")
_ONE_CHAR = "+-*/^=<>(){}[],:.#@"

_OPEN = {"(": ")", "{": "}", "[": "]"}
_CLOSE = {")": "(", "}": "{", "]": "["}


class _Tok:
    __slots__ = ("kind", "text", "line", "col", "pos", "end", "match")

    def __init__(self, kind: str, text: str, line: int, col: int, pos: int, end: int):
        self.kind = kind  # kw | ident | file | num | str | op | bad
        self.text = text
        self.line = line
        self.col = col
        self.pos = pos
        self.end = end
        self.match = -1

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return f"<{self.kind} {self.text!r} {self.line}:{self.col}>"


def _is_word(tok: _Tok | None) -> bool:
    return tok is not None and tok.kind in ("ident", "kw", "file")


def _is_bool(tok: _Tok | None) -> bool:
    return tok is not None and tok.kind == "kw" and tok.text in ("TRUE", "FALSE")


def _name(tok: _Tok) -> str:
    return tok.text.lower()


class _Checker:
    def __init__(self, source: str):
        self.src = source
        self.diags: list[Diagnostic] = []
        self.toks: list[_Tok] = []
        self.n = 0
        self.i = 0
        self.eof = (1, 1)
        self.depth = 0
        self.loop_depth = 0
        self.trigger_depth = 0
        self.nowarn = 0
        self.assigned: set[str] = set()
        self.lex_vars: set[str] = set()
        self.uses: list[tuple[str, _Tok, bool]] = []
        self.suffix_uses: list[tuple[str, _Tok, _Tok | None]] = []
        self.pywords: list[tuple[str, _Tok, bool]] = []
        self.flagged: set[int] = set()
        self.clobber_ok = False
        self.last_eoi = False
        self.prev_stmt: str | None = None
        self.stmt_start = 0
        # lint state
        self.waits_until = False  # a `wait until` has been seen (anywhere)
        self.throttle: list[tuple[_Tok, bool]] = []
        self.warp_sets: list[tuple[_Tok, int, bool]] = []
        self.wait_until_at: list[int] = []
        self.sasmode: list[tuple[_Tok, str]] = []
        self.run_warnings: list[_Tok] = []
        self.saw_unpacked = False

    # -- diagnostics -------------------------------------------------------
    def err(self, code: str, tok, message: str, severity: str = "error") -> None:
        if isinstance(tok, tuple):
            line, col = tok
        elif tok is None:
            line, col = self.eof
        else:
            line, col = tok.line, tok.col
        self.diags.append(Diagnostic(line, col, code, message, severity))

    # -- tokenizing --------------------------------------------------------
    def tokenize(self) -> None:
        src = self.src
        n = len(src)
        i = 0
        line = 1
        line_start = 0
        toks = self.toks
        while i < n:
            m = _WS.match(src, i)
            if m:
                seg = m.group()
                nl = seg.count("\n")
                if nl:
                    line += nl
                    line_start = m.start() + seg.rfind("\n") + 1
                i = m.end()
                continue
            if src.startswith("//", i):
                j = src.find("\n", i)
                i = n if j < 0 else j
                continue
            col = i - line_start + 1
            c = src[i]
            if c == '"' or (c == "@" and src.startswith('@"', i)):
                m = _STRING.match(src, i)
                if m:
                    toks.append(_Tok("str", m.group(), line, col, i, m.end()))
                    i = m.end()
                    continue
                self.err("KS001", (line, col), 'string is not terminated; add a closing \'"\' (use "" for a quote inside a string)')
                j = src.find("\n", i)
                i = n if j < 0 else j
                continue
            if c.isdigit() or (c == "." and i + 1 < n and src[i + 1].isdigit()):
                m = _DOUBLE.match(src, i) or _INTEGER.match(src, i)
                if m:
                    end = m.end()
                    m2 = _SCI.match(src, end)
                    if m2:
                        end = m2.end()
                    toks.append(_Tok("num", src[i:end], line, col, i, end))
                    i = end
                    continue
            mk = _KW.match(src, i)
            mf = _FILEIDENT.match(src, i)
            mi = _IDENT.match(src, i)
            best = None
            best_len = 0
            best_prio = 99
            for prio, mm in ((0, mk), (1, mi), (2, mf)):
                if mm and (mm.end() - i > best_len or (mm.end() - i == best_len and prio < best_prio)):
                    best = mm
                    best_len = mm.end() - i
                    best_prio = prio
            if best is not None:
                text = best.group()
                if best_prio == 0:
                    toks.append(_Tok("kw", text.upper(), line, col, i, best.end()))
                elif best_prio == 1:
                    toks.append(_Tok("ident", text, line, col, i, best.end()))
                else:
                    toks.append(_Tok("file", text, line, col, i, best.end()))
                i = best.end()
                continue
            two = src[i:i + 2]
            if two in _TWO_CHAR:
                toks.append(_Tok("op", two, line, col, i, i + 2))
                i += 2
                continue
            if c in _ONE_CHAR:
                toks.append(_Tok("op", c, line, col, i, i + 1))
                i += 1
                continue
            toks.append(_Tok("bad", c, line, col, i, i + 1))
            i += 1
        self.eof = (line, n - line_start + 1)
        self.n = len(toks)

    def match_brackets(self) -> None:
        stack: list[tuple[_Tok, int]] = []
        toks = self.toks
        for idx, t in enumerate(toks):
            if t.kind != "op":
                continue
            if t.text in _OPEN:
                stack.append((t, idx))
            elif t.text in _CLOSE:
                if not stack:
                    self.err("KS003", t, f"stray '{t.text}' with no matching '{_CLOSE[t.text]}'")
                    continue
                top, top_idx = stack.pop()
                if top.text != _CLOSE[t.text]:
                    self.err(
                        "KS004",
                        t,
                        f"'{t.text}' closes '{top.text}' opened at line {top.line}, col {top.col}; use matching brackets",
                    )
                top.match = idx
                t.match = top_idx
        for t, _ in stack:
            self.err(
                "KS002",
                t,
                f"'{t.text}' is never closed; add '{_OPEN[t.text]}'",
            )
        for t in toks:
            if t.match < 0:
                t.match = self.n

    # -- token helpers -----------------------------------------------------
    def cur(self) -> _Tok | None:
        return self.toks[self.i] if self.i < self.n else None

    def nxt(self, k: int = 1) -> _Tok | None:
        j = self.i + k
        return self.toks[j] if j < self.n else None

    def at_op(self, text: str) -> bool:
        t = self.cur()
        return t is not None and t.kind == "op" and t.text == text

    def at_kw(self, *names: str) -> bool:
        t = self.cur()
        return t is not None and t.kind == "kw" and t.text in names

    def accept_op(self, text: str) -> bool:
        if self.at_op(text):
            self.i += 1
            return True
        return False

    def accept_kw(self, *names: str) -> bool:
        if self.at_kw(*names):
            self.i += 1
            return True
        return False

    def expect_op(self, text: str) -> bool:
        if self.accept_op(text):
            return True
        t = self.cur()
        if t is not None and t.kind == "op" and t.text in _CLOSE:
            return False  # already reported by the bracket pass
        self.err("KS006", t, f"expected '{text}'")
        return False

    def plain_name(self) -> _Tok | None:
        """The token at the cursor when it is a bare identifier (not a suffix chain)."""
        t = self.cur()
        if t is None or t.kind != "ident":
            return None
        nx = self.nxt()
        if nx is not None and nx.kind == "op" and nx.text in (":", "[", "(", "@", "#"):
            return None
        return t

    def skip_to_kw(self, *names: str) -> None:
        """Skip tokens up to (not including) one of ``names`` or the statement end."""
        while self.i < self.n:
            t = self.toks[self.i]
            if t.kind == "op" and t.text in (".", "}"):
                return
            if t.kind == "kw" and t.text in names:
                return
            self.i += 1

    def skip_to_eoi(self) -> None:
        while self.i < self.n:
            t = self.toks[self.i]
            if t.kind == "op" and t.text in (".", "}"):
                if t.text == ".":
                    self.i += 1
                return
            self.i += 1

    def expect_eoi(self, what: str = "statement") -> bool:
        t = self.cur()
        if t is not None and t.kind == "op" and t.text == ".":
            self.i += 1
            self.last_eoi = True
            return True
        self.last_eoi = False
        if t is not None and t.kind == "op" and t.text == ";":
            self.bad_op(t)
            self.i += 1
            self.last_eoi = True
            return True
        # point at the last token of the statement: that is where the '.' goes
        where = self.toks[self.i - 1] if self.i > 0 else t
        self.err("KS005", where if where is not None else None, f"{what} does not end with '.'; add a period")
        return False

    def accept_eoi(self) -> bool:
        if self.at_op("."):
            self.i += 1
            self.last_eoi = True
            return True
        return False

    def unexpected(self, tok: _Tok | None) -> None:
        if tok is None:
            self.err("KS006", None, "unexpected end of file; a statement is incomplete")
            return
        if not any(self.toks[j].pos in self.flagged for j in range(self.stmt_start, min(self.i + 1, self.n))):
            self.err("KS006", tok, f"unexpected '{tok.text}'; this is not valid Kerboscript here")
        self.i += 1
        while self.i < self.n:
            t = self.toks[self.i]
            if t.kind == "op" and t.text in (".", "}"):
                if t.text == ".":
                    self.i += 1
                return
            if t.kind == "kw" and t.text in _STMT_STARTERS:
                return
            self.i += 1

    # -- names -------------------------------------------------------------
    def use(self, tok: _Tok) -> None:
        name = _name(tok)
        self.uses.append((name, tok, self.nowarn > 0))
        low = name
        if low in _PYTHON_WORDS and self.nowarn == 0:
            self.pywords.append((low, tok, False))

    def declare(
        self,
        tok: _Tok,
        clobber: bool = False,
        allow_system_lock: bool = False,
        for_function: bool = False,
        for_set: bool = False,
    ) -> None:
        name = _name(tok)
        self.assigned.add(name)
        if self._value_is_lexicon():
            self.lex_vars.add(name)
        elif self._value_is_unknown_call():
            self.lex_vars.add(name)
        if tok.kind == "kw" and name in _RESERVED_NAMES:
            self.err(
                "KS304",
                tok,
                f"'{tok.text}' is a Kerboscript operator word; using it as a variable name breaks expressions",
                "warning",
            )
        if clobber and not self.clobber_ok:
            upper = name.upper()
            if for_set:
                table = CLOBBERABLE_SET
            elif for_function:
                table = CLOBBERABLE_FUNCTION
            else:
                table = CLOBBERABLE
            if upper in table and not (allow_system_lock and upper in SYSTEM_LOCKS):
                if for_set and upper in SYSTEM_LOCKS:
                    self.err(
                        "KS303",
                        tok,
                        f"'{tok.text}' is a flight control that kOS only accepts with 'lock': "
                        f"write 'lock {tok.text.lower()} to <value>.' instead of 'set'",
                    )
                else:
                    self.err(
                        "KS303",
                        tok,
                        f"kOS 1.4+ refuses to let '{tok.text}' clobber a built-in name; rename it "
                        "(or add '@CLOBBERBUILTINS off.' at the top of the file)",
                    )

    # -- structure ---------------------------------------------------------
    def parse(self) -> None:
        while self.i < self.n:
            self.stmt_start = self.i
            before = self.i
            kind = self.instruction()
            if self.i == before:
                self.i += 1
            self.prev_stmt = kind

    def instruction(self) -> str:
        self.last_eoi = False
        t = self.cur()
        if t is None:
            self.err("KS005", None, "statement does not end with '.'; add a period")
            return "eof"
        if t.kind == "op":
            if t.text == ".":
                self.i += 1
                self.last_eoi = True
                return "empty"
            if t.text == "{":
                return self.block()
            if t.text == "@":
                return self.directive()
            if t.text == "#":
                self.err("KS114", t, "kOS has no '#' comments; start comments with '//'")
                self.i += 1
                while self.i < self.n and self.toks[self.i].line == t.line:
                    self.i += 1
                return "bad"
            if t.text in _CLOSE:
                self.i += 1  # already reported by the bracket pass
                return "bad"
            if t.text == "(":
                return self.ident_led()
            self.unexpected(t)
            return "bad"
        if t.kind == "bad":
            self.i += 1
            return "bad"
        if t.kind == "kw":
            name = t.text
            if name == "ELSE":
                if self.prev_stmt == "ifelse":
                    self.err("KS217", t, "a second 'else' after an if/else; use 'else if' for a third case")
                else:
                    self.err("KS216", t, "'else' without a matching 'if' block; it must directly follow the if body")
                self.i += 1
                self.instruction()
                self.accept_eoi()
                return "bad"
            handler = getattr(self, _STMT[name], None) if name in _STMT else None
            if handler is not None:
                if name in ("STAGE", "CLEARSCREEN"):
                    nx = self.nxt()
                    if nx is not None and nx.kind == "op" and nx.text in ("(", ":", "["):
                        return self.ident_led()
                return handler()
            if name in ("TRUE", "FALSE"):
                return self.ident_led()
            return self.ident_led()
        return self.ident_led()

    def block(self) -> str:
        t = self.cur()
        assert t is not None
        if self.depth >= _MAX_DEPTH:
            self.err("KS006", t, f"blocks nested more than {_MAX_DEPTH} deep")
            self.i = t.match + 1 if t.match < self.n else self.n
            self.last_eoi = False
            return "block"
        self.depth += 1
        self.i += 1
        close = t.match
        saved = self.prev_stmt
        self.prev_stmt = None
        while self.i < self.n and self.i != close:
            if self.at_op("}"):
                self.i += 1
                continue
            self.stmt_start = self.i
            before = self.i
            kind = self.instruction()
            if self.i == before:
                self.i += 1
            self.prev_stmt = kind
        if self.i == close and close < self.n:
            self.i += 1
        self.prev_stmt = saved
        self.depth -= 1
        self.last_eoi = False
        return "block"

    def directive(self) -> str:
        at = self.cur()
        self.i += 1
        t = self.cur()
        if t is None or t.kind != "kw" or t.text not in ("LAZYGLOBAL", "CLOBBERBUILTINS"):
            self.err("KS006", at, "only '@LAZYGLOBAL' and '@CLOBBERBUILTINS' compiler directives exist")
            return "bad"
        if t.text == "CLOBBERBUILTINS":
            self.clobber_ok = True
        self.i += 1
        if not self.accept_kw("ON", "OFF"):
            self.err("KS006", self.cur(), f"'@{t.text}' must be followed by 'on' or 'off'")
        self.expect_eoi("compiler directive")
        return "directive"

    # -- statements --------------------------------------------------------
    def st_set(self) -> str:
        self.i += 1
        self.varidentifier(target=True)
        if not self.accept_kw("TO"):
            self.err("KS201", self.cur(), "expected 'to' after the set target: 'set <target> to <expression>.'")
        self.expr_or_err("expected the value to assign")
        while self.accept_op(","):
            self.varidentifier(target=True)
            if not self.accept_kw("TO"):
                self.err("KS201", self.cur(), "expected 'to' after the set target")
            self.expr_or_err("expected the value to assign")
        self.expect_eoi()
        return "set"

    def st_lock(self) -> str:
        # `lock` reached through declare_stmt (LOCK / LOCAL LOCK / DECLARE LOCK)
        self.i += 1
        t = self.plain_name()
        if t is not None:
            self.i += 1
            self.declare(t, clobber=True, allow_system_lock=True)
            self.note_target(t, [])
        else:
            self.err("KS203", self.cur(), "lock target must be a plain variable name: 'lock <name> to <expression>.'")
            self.skip_to_eoi()
            self.last_eoi = True
            return "lock"
        if not self.accept_kw("TO"):
            self.err("KS204", self.cur(), "expected 'to' after the lock name: 'lock <name> to <expression>.'")
        self.expr_or_err("expected the locked expression")
        self.expect_eoi()
        return "lock"

    def st_unlock(self) -> str:
        self.i += 1
        t = self.cur()
        if t is not None and t.kind == "kw" and t.text == "ALL":
            self.i += 1
            self.throttle.append((t, True))
        elif self.plain_name() is not None:
            t = self.cur()
            assert t is not None
            self.i += 1
            if _name(t) == "throttle":
                self.throttle.append((t, True))
        else:
            self.err("KS205", t, "unlock takes a plain variable name or 'all': 'unlock <name>.'")
            self.skip_to_eoi()
            self.i += 1  # consume the terminator
            self.last_eoi = True
            return "unlock"
        self.expect_eoi()
        return "unlock"

    def st_declare(self) -> str:
        t = self.cur()
        assert t is not None
        if t.text == "PARAMETER":
            return self.declare_parameter()
        if t.text == "FUNCTION":
            return self.declare_function()
        if t.text == "LOCK":
            return self.st_lock()
        self.i += 1
        if t.text == "DECLARE" and self.at_kw("LOCAL", "GLOBAL"):
            self.i += 1
        if self.at_kw("PARAMETER"):
            return self.declare_parameter()
        if self.at_kw("FUNCTION"):
            return self.declare_function()
        if self.at_kw("LOCK"):
            return self.st_lock()
        return self.declare_identifiers()

    def declare_identifiers(self) -> str:
        while True:
            t = self.cur()
            if t is None or not _is_word(t) or _is_bool(t):
                self.err("KS206", t, "expected a variable name after the declare/local/global keyword")
                break
            self.i += 1
            self.declare(t)
            if not self.accept_kw("TO", "IS"):
                self.err(
                    "KS207",
                    self.cur(),
                    "a declaration needs an initializer: 'local <name> to <expression>.'",
                )
                break
            self.expr_or_err("expected the initial value")
            if not self.accept_op(","):
                break
        self.expect_eoi()
        return "declare"

    def declare_parameter(self) -> str:
        self.i += 1
        while True:
            t = self.cur()
            if t is None or not _is_word(t) or _is_bool(t):
                self.err("KS206", t, "expected a parameter name after 'parameter'")
                break
            self.i += 1
            self.declare(t)
            if self.accept_kw("TO", "IS"):
                self.expr_or_err("expected the default value")
            if not self.accept_op(","):
                break
        self.expect_eoi()
        return "parameter"

    def declare_function(self) -> str:
        self.i += 1
        t = self.cur()
        if t is None or not _is_word(t) or _is_bool(t) or t.kind == "file":
            self.err("KS206", t, "expected a function name: 'function <name> { ... }'")
        else:
            self.i += 1
            self.declare(t, clobber=True, for_function=True)
        if not self.at_op("{"):
            self.err("KS208", self.cur(), "a function body must be a '{ }' block")
            self.instruction()
            self.accept_eoi()
            return "function"
        self.block()
        self.accept_eoi()
        return "function"

    def st_if(self) -> str:
        self.i += 1
        self.expr_or_err("expected a condition after 'if'")
        self.instruction()
        self.accept_eoi()
        if self.at_kw("ELSE"):
            self.i += 1
            self.instruction()
            self.accept_eoi()
            return "ifelse"
        return "if"

    def st_until(self) -> str:
        self.i += 1
        self.expr_or_err("expected a condition after 'until'")
        self.loop_depth += 1
        self.instruction()
        self.loop_depth -= 1
        self.accept_eoi()
        return "until"

    def st_for(self) -> str:
        self.i += 1
        t = self.cur()
        if t is None or not _is_word(t) or _is_bool(t):
            self.err("KS206", t, "expected the loop variable after 'for'")
        else:
            self.i += 1
            self.declare(t)
        if not self.accept_kw("IN"):
            self.err("KS209", self.cur(), "expected 'in' in a for loop: 'for <item> in <list> { }'")
        self.varidentifier()
        self.loop_depth += 1
        self.instruction()
        self.loop_depth -= 1
        self.accept_eoi()
        return "for"

    def st_from(self) -> str:
        self.i += 1
        if not self.at_op("{"):
            self.err("KS006", self.cur(), "a 'from' loop needs a '{ }' initializer block: 'from { } until <cond> step { } do { }'")
        else:
            self.block()
        if not self.accept_kw("UNTIL"):
            self.err("KS211", self.cur(), "expected 'until <condition>' in the from loop")
        self.expr_or_err("expected the loop condition")
        if not self.accept_kw("STEP"):
            self.err("KS006", self.cur(), "expected 'step { }' in the from loop")
        if not self.at_op("{"):
            self.err("KS006", self.cur(), "the 'step' clause needs a '{ }' block")
        else:
            self.block()
        if not self.accept_kw("DO"):
            self.err("KS006", self.cur(), "expected 'do' before the from-loop body")
        self.loop_depth += 1
        self.instruction()
        self.loop_depth -= 1
        self.accept_eoi()
        return "from"

    def st_when(self) -> str:
        self.i += 1
        self.expr_or_err("expected a condition after 'when'")
        if not self.accept_kw("THEN"):
            self.err("KS210", self.cur(), "expected 'then' after the when condition: 'when <cond> then { }'")
        self.trigger_depth += 1
        self.instruction()
        self.trigger_depth -= 1
        self.accept_eoi()
        return "when"

    def st_on(self) -> str:
        self.i += 1
        self.varidentifier()
        self.trigger_depth += 1
        self.instruction()
        self.trigger_depth -= 1
        self.accept_eoi()
        return "on"

    def st_toggle(self) -> str:
        self.i += 1
        t = self.cur()
        if t is not None and _is_word(t) and not _is_bool(t) and t.kind != "file" and not self.at_op("("):
            self.i += 1
            self.declare(t, clobber=True)
        else:
            self.varidentifier(target=True)
        self.expect_eoi()
        return "toggle"

    def st_wait(self) -> str:
        self.i += 1
        is_until = self.accept_kw("UNTIL")
        self.expr_or_err("expected a time or condition after 'wait'")
        self.expect_eoi()
        if is_until:
            self.waits_until = True
            self.wait_until_at.append(self.i)
        return "wait"

    def st_print(self) -> str:
        self.i += 1
        self.expr_or_err("expected an expression after 'print'")
        if self.accept_kw("AT"):
            if not self.accept_op("("):
                self.err("KS215", self.cur(), "print ... at needs parentheses: 'print <expr> at (col, row).'")
            self.expr_or_err("expected the column")
            if not self.accept_op(","):
                self.err("KS215", self.cur(), "print ... at needs two values: 'at (col, row)'")
            self.expr_or_err("expected the row")
            self.expect_op(")")
        self.expect_eoi()
        return "print"

    def st_log(self) -> str:
        self.i += 1
        self.expr_or_err("expected the text to log")
        if not self.accept_kw("TO"):
            self.err("KS212", self.cur(), "expected 'to <path>' in a log statement: 'log <expr> to <path>.'")
        self.nowarn += 1
        self.expr_or_err("expected the file path")
        self.nowarn -= 1
        self.expect_eoi()
        return "log"

    def st_return(self) -> str:
        self.i += 1
        t = self.cur()
        if t is not None and not (t.kind == "op" and t.text == "."):
            if not self.expr():
                self.err("KS211", t, "expected a value after 'return' (or just 'return.')")
        self.expect_eoi()
        return "return"

    def st_break(self) -> str:
        t = self.cur()
        self.i += 1
        if self.loop_depth == 0:
            self.err("KS219", t, "'break' is only valid inside an until/for/from loop")
        self.expect_eoi()
        return "break"

    def st_preserve(self) -> str:
        t = self.cur()
        self.i += 1
        if self.trigger_depth == 0:
            self.err("KS220", t, "'preserve' is only valid inside a when/then or on trigger body")
        self.expect_eoi()
        return "preserve"

    def st_simple(self) -> str:
        name = self.cur().text  # type: ignore[union-attr]
        self.i += 1
        self.expect_eoi()
        return name.lower()

    def st_expr_stmt(self) -> str:
        name = self.cur().text  # type: ignore[union-attr]
        self.i += 1
        if name in ("ADD", "REMOVE"):
            self.expr_or_err(f"expected an expression after '{name.lower()}'")
            self.expect_eoi()
            return name.lower()
        self.nowarn += 1
        if name == "SWITCH":
            if not self.accept_kw("TO"):
                self.err("KS201", self.cur(), "expected 'to' after 'switch': 'switch to <volume>.'")
            self.expr_or_err("expected the volume")
            self.nowarn -= 1
            self.expect_eoi()
            return name.lower()
        self.expr_or_err(f"expected a path after '{name.lower()}'")
        if name == "COPY":
            if not self.accept_kw("FROM", "TO"):
                self.err("KS212", self.cur(), "expected 'from' or 'to' in a copy statement")
            self.expr_or_err("expected the second path")
        elif name == "RENAME":
            if self.at_kw("VOLUME", "FILE"):
                self.i += 1
            self.expr_or_err("expected the source path")
            if not self.accept_kw("TO"):
                self.err("KS201", self.cur(), "expected 'to' in a rename statement")
            self.expr_or_err("expected the destination path")
        elif name == "DELETE":
            if self.accept_kw("FROM"):
                self.expr_or_err("expected the path")
        elif name == "COMPILE":
            if self.accept_kw("TO"):
                self.expr_or_err("expected the destination path")
        self.nowarn -= 1
        self.expect_eoi()
        return name.lower()

    def st_run(self) -> str:
        self.i += 1
        self.accept_kw("ONCE")
        t = self.cur()
        if t is None:
            self.err("KS213", None, "expected a file name after 'run'")
        elif t.kind in ("str", "file"):
            self.i += 1
        elif _is_word(t) and not _is_bool(t):
            self.i += 1
            if _name(t) in self.assigned:
                self.run_warnings.append(t)
        else:
            self.err(
                "KS213",
                t,
                "run needs a literal file name: 'run \"name.ks\".' or 'run name.ks.' (use runpath() for an expression)",
            )
            self.expr_or_err("expected a file name")
        if self.accept_op("("):
            if not self.at_op(")"):
                self.arglist()
            self.expect_op(")")
        if self.accept_kw("ON"):
            self.expr_or_err("expected a volume after 'on'")
        self.expect_eoi()
        return "run"

    def st_runpath(self) -> str:
        name = self.cur().text  # type: ignore[union-attr]
        self.i += 1
        if not self.accept_op("("):
            self.err("KS221", self.cur(), f"'{name.lower()}' needs parentheses: '{name.lower()}(\"path.ks\", args).'")
            self.expr_or_err("expected the path")
            self.expect_eoi()
            return name.lower()
        self.nowarn += 1
        self.expr_or_err("expected the path")
        self.nowarn -= 1
        if self.accept_op(","):
            self.arglist()
        self.expect_op(")")
        self.expect_eoi()
        return name.lower()

    def st_list(self) -> str:
        self.i += 1
        t = self.cur()
        if _is_word(t) and not _is_bool(t):
            assert t is not None
            self.i += 1
            if t.text.upper() not in LIST_TYPES:
                self.err(
                    "KS214",
                    t,
                    "unknown list type; use one of " + ", ".join(sorted(LIST_TYPES)),
                )
            if self.accept_kw("IN"):
                v = self.cur()
                if v is None or not _is_word(v) or _is_bool(v) or v.kind == "file":
                    self.err("KS214", v, "expected a variable name after 'in': 'list <type> in <variable>.'")
                else:
                    self.i += 1
                    self.declare(v, clobber=True, for_set=True)
        self.expect_eoi()
        return "list"

    def st_unset(self) -> str:
        self.i += 1
        t = self.cur()
        if t is not None and t.kind == "kw" and t.text == "ALL":
            self.i += 1
        elif self.plain_name() is not None:
            self.i += 1
        else:
            self.err("KS205", self.cur(), "unset takes a plain variable name or 'all'")
            self.skip_to_eoi()
            self.last_eoi = True
            return "unset"
        self.expect_eoi()
        return "unset"

    def ident_led(self) -> str:
        if not self.suffix():
            self.unexpected(self.cur())
            return "bad"
        self.accept_kw("ON", "OFF")
        self.expect_eoi()
        return "expr"

    # -- expressions -------------------------------------------------------
    def expr_or_err(self, what: str) -> bool:
        t = self.cur()
        if t is None:
            self.err("KS211", None, what)
            return False
        ok = self.expr()
        if not ok:
            self.err("KS211", t, what)
        return ok

    def expr(self) -> bool:
        t = self.cur()
        if t is None:
            return False
        if t.kind == "op" and t.text == "{":
            self.block()
            return True
        if t.kind == "kw" and t.text == "CHOOSE":
            self.i += 1
            self.expr_or_err("expected the true value after 'choose'")
            if not self.accept_kw("IF"):
                self.err("KS211", self.cur(), "choose needs 'if': 'choose <a> if <cond> else <b>'")
            self.expr_or_err("expected the condition")
            if not self.accept_kw("ELSE"):
                self.err("KS211", self.cur(), "choose needs 'else': 'choose <a> if <cond> else <b>'")
            self.expr_or_err("expected the false value")
            return True
        return self.or_expr()

    def and_expr(self) -> bool:
        if not self.compare_expr():
            return False
        while True:
            t = self.cur()
            if t is not None and t.kind == "op" and t.text == "&&":
                self.bad_op(t)
                self.i += 1
                if not self.compare_expr():
                    self.err("KS211", self.cur(), "expected an operand after 'and'")
                    return True
                continue
            if not self.at_kw("AND"):
                return True
            self.i += 1
            if not self.compare_expr():
                self.err("KS211", self.cur(), "expected an operand after 'and'")
                return True

    def bad_op(self, tok: _Tok) -> None:
        code, msg = _BAD_OPERATORS[tok.text]
        self.err(code, tok, msg)
        self.flagged.add(tok.pos)

    def or_expr(self) -> bool:
        if not self.and_expr():
            return False
        while True:
            t = self.cur()
            if t is not None and t.kind == "op" and t.text == "||":
                self.bad_op(t)
                self.i += 1
                if not self.and_expr():
                    self.err("KS211", self.cur(), "expected an operand after 'or'")
                    return True
                continue
            if not self.at_kw("OR"):
                return True
            self.i += 1
            if not self.and_expr():
                self.err("KS211", self.cur(), "expected an operand after 'or'")
                return True

    def compare_expr(self) -> bool:
        if not self.arith_expr():
            return False
        while True:
            t = self.cur()
            if t is not None and t.kind == "op" and t.text in ("==", "!="):
                self.bad_op(t)
                self.i += 1
                if not self.arith_expr():
                    self.err("KS211", self.cur(), f"expected an operand after '{t.text}'")
                    return True
            elif t is not None and t.kind == "op" and t.text in ("<>", ">=", "<=", "=", ">", "<"):
                self.i += 1
                if not self.arith_expr():
                    self.err("KS211", self.cur(), f"expected an operand after '{t.text}'")
                    return True
            else:
                return True

    def arith_expr(self) -> bool:
        if not self.multdiv_expr():
            return False
        while True:
            t = self.cur()
            if t is not None and t.kind == "op" and t.text in ("++", "--"):
                self.bad_op(t)
                self.i += 1
                if not self.multdiv_expr():
                    self.err("KS211", self.cur(), f"expected an operand after '{t.text}'")
                    return True
            elif t is not None and t.kind == "op" and t.text in ("+", "-"):
                self.i += 1
                if not self.multdiv_expr():
                    self.err("KS211", self.cur(), f"expected an operand after '{t.text}'")
                    return True
            else:
                return True

    def multdiv_expr(self) -> bool:
        if not self.unary_expr():
            return False
        while True:
            t = self.cur()
            if t is not None and t.kind == "op" and t.text in ("*", "/"):
                self.i += 1
                if not self.unary_expr():
                    self.err("KS211", self.cur(), f"expected an operand after '{t.text}'")
                    return True
            else:
                return True

    def unary_expr(self) -> bool:
        t = self.cur()
        if t is not None and t.kind == "op" and t.text in ("+", "-"):
            self.i += 1
            return self.unary_expr()
        if t is not None and t.kind == "kw" and t.text == "NOT":
            self.i += 1
            return self.unary_expr()
        if t is not None and t.kind == "kw" and t.text == "DEFINED":
            self.i += 1
            self.nowarn += 1
            ok = self.unary_expr()
            self.nowarn -= 1
            return ok
        return self.factor()

    def factor(self) -> bool:
        if not self.suffix():
            return False
        while self.at_op("^"):
            self.i += 1
            if not self.suffix():
                self.err("KS211", self.cur(), "expected an operand after '^'")
                return True
        return True

    def varidentifier(self, target: bool = False) -> bool:
        """Parse a ``varidentifier`` (assignment target / trigger source)."""
        start = self.i
        ok = self.suffix(target=target)
        if not ok:
            if target:
                self.err("KS202", self.cur(), "set target must be a variable, suffix chain or index: 'set <name> to <value>.'")
            return False
        if target:
            t = self.toks[start]
            plain = self.i == start + 1 and not self._chain
            if not _is_word(t) or _is_bool(t):
                self.err("KS202", t, "set target must be a variable, a suffix chain or an index, not a literal")
            elif self._saw_call:
                self.err("KS202", t, "set target cannot be a function call or delegate; assign to a variable, suffix or index")
            elif plain:
                self.declare(t, clobber=True, for_set=True)
            self.note_target(t, list(self._chain))
        return True

    def note_target(self, root: _Tok, chain: list[str]) -> None:
        """Record lint facts about an assignment / lock target."""
        names = [_name(root)] + chain
        end = names[-1]
        if end == "sasmode" and names[0] == "sasmode":
            val = self._value_tok()
            if val is not None and val.kind == "str":
                raw = val.text
                if raw.startswith("@"):
                    raw = raw[1:]
                self.sasmode.append((root, raw[1:-1].replace('"""', '"')))
        if end == "warp" and names[0] in ("warp", "kuniverse"):
            self.warp_sets.append((root, self.i, self._next_is_zero()))
        if end not in ("throttle", "mainthrottle", "pilotmainthrottle"):
            return
        if names != ["throttle"]:
            return  # only the cooked `throttle` control is linted
        self.throttle.append((root, self._next_is_zero()))

    def _value_is_unknown_call(self) -> bool:
        """True when the value is a call to a function this file does not define.

        A lexicon key may be any identifier (``myLex:some_key``), so the suffix check
        cannot know the keys of a lexicon built by a library function.  Calls to
        functions that are neither built in nor declared in the file are therefore
        treated as possibly returning a lexicon.
        """
        val = self._value_tok()
        if val is None or val.kind != "ident":
            return False
        j = self._value_index()
        if j + 1 >= self.n or not (self.toks[j + 1].kind == "op" and self.toks[j + 1].text == "("):
            return False
        name = _name(val)
        return name.upper() not in KNOWN_NAMES and name not in self.assigned

    def _value_index(self) -> int:
        j = self.i
        if j < self.n and self.toks[j].kind == "kw" and self.toks[j].text in ("TO", "IS"):
            j += 1
        return j

    def _value_is_lexicon(self) -> bool:
        """True when the value about to be parsed is a Lexicon constructor.

        A Lexicon may be indexed with the suffix syntax (``myLex:key``,
        doc/source/language/syntax.rst "Suffixes as Lexicon keys"), so an unknown
        suffix on such a variable is a key, not an error.
        """
        val = self._value_tok()
        if val is None or not _is_word(val):
            return False
        return _name(val) in ("lexicon", "lex", "readjson")

    def _value_tok(self) -> _Tok | None:
        j = self.i
        if j < self.n and self.toks[j].kind == "kw" and self.toks[j].text in ("TO", "IS"):
            j += 1
        return self.toks[j] if j < self.n else None

    def _next_is_zero(self) -> bool:
        j = self.i
        if j < self.n and self.toks[j].kind == "kw" and self.toks[j].text in ("TO", "IS"):
            j += 1
        while j < self.n and self.toks[j].kind == "op" and self.toks[j].text in ("+", "-"):
            j += 1
        if j >= self.n or self.toks[j].kind != "num":
            return False
        text = self.toks[j].text.replace("_", "")
        nxt = self.toks[j + 1] if j + 1 < self.n else None
        if nxt is not None and nxt.kind == "op" and nxt.text == ".":
            text = text.rstrip(".")
        try:
            return float(text) == 0.0
        except ValueError:
            return False

    def suffix(self, target: bool = False) -> bool:
        self._saw_call = False
        self._last_suffix = None
        self._chain = []
        self._root = None
        self._root_tok = None
        if not self.suffixterm(root=True, target=target):
            return False
        self._root = self._root_tok
        while True:
            t = self.cur()
            if t is None or not (t.kind == "op" and t.text == ":"):
                return True
            nx = self.nxt()
            if nx is None or nx.line != t.line:
                if not target:
                    self.err(
                        "KS115",
                        t,
                        "kOS has no ':' block header and no indentation blocks; use '{ }' and end statements with '.'",
                    )
                    self.i += 1
                    return True
                self.err("KS301", t, "expected a suffix name after ':'")
                self.i += 1
                return True
            if not (_is_word(nx) or nx.kind in ("num", "str") or (nx.kind == "op" and nx.text == "(")):
                if nx.kind == "op" and nx.text in ("{", ".", ")", "}", "]", ","):
                    self.err("KS301", t, "expected a suffix name after ':'")
                    self.i += 1
                    return True
                self.err("KS301", t, "expected a suffix name after ':'")
                self.i += 1
                return True
            self.i += 1
            name_tok = self.cur()
            assert name_tok is not None
            if _is_word(name_tok) and not _is_bool(name_tok):
                self.i += 1
                low = _name(name_tok)
                self.suffix_uses.append((low, name_tok, self._root))
                if low in _PYTHON_WORDS:
                    self.pywords.append((low, name_tok, True))
                self._last_suffix = name_tok
                self._chain.append(low)
                self.trailers(target)
            else:
                self.err("KS301", name_tok, "a suffix after ':' must be a name")
                self.i += 1
                self._last_suffix = None
                return True

    def suffixterm(self, root: bool, target: bool = False) -> bool:
        self._root_tok = None
        if not self.atom(root=root):
            return False
        self.trailers(target)
        return True

    def trailers(self, target: bool) -> None:
        while True:
            t = self.cur()
            if t is None or t.kind != "op":
                return
            if t.text == "(":
                self.i += 1
                if not self.at_op(")"):
                    self.arglist()
                self.expect_op(")")
                self._saw_call = True
            elif t.text == "@":
                self.i += 1
                self._saw_call = True
            elif t.text == "[":
                if self.depth >= _MAX_DEPTH:
                    self.err("KS006", t, f"expressions nested more than {_MAX_DEPTH} deep")
                    self.i = t.match + 1 if t.match < self.n else self.n
                    return
                self.depth += 1
                self.i += 1
                self.expr_or_err("expected an index expression")
                if self.i == t.match and t.match < self.n:
                    self.i += 1
                self.depth -= 1
            elif t.text == "#":
                nx = self.nxt()
                if nx is not None and (_is_word(nx) or nx.kind == "num"):
                    self.i += 2
                else:
                    self.err("KS114", t, "kOS has no '#' comments; '#' is only an old-style list index and needs a name or number after it")
                    self.i += 1
                    return
            else:
                return

    def arglist(self) -> None:
        self.expr_or_err("expected an argument")
        while self.accept_op(","):
            self.expr_or_err("expected an argument")

    def atom(self, root: bool = True) -> bool:
        t = self.cur()
        if t is None:
            return False
        if t.kind in ("num", "str"):
            self.i += 1
            return True
        if t.kind == "op" and t.text == "(":
            if self.depth >= _MAX_DEPTH:
                self.err("KS006", t, f"expressions nested more than {_MAX_DEPTH} deep")
                self.i = t.match + 1 if t.match < self.n else self.n
                return True
            self.depth += 1
            self.i += 1
            self.expr_or_err("expected an expression after '('")
            if self.i == t.match and t.match < self.n:
                self.i += 1
            self.depth -= 1
            return True
        if _is_word(t):
            self.i += 1
            if _is_bool(t):
                return True
            if root:
                self._root_tok = t
                self.use(t)
            else:
                self.suffix_uses.append((_name(t), t, self._root))
            return True
        return False

    # -- post checks -------------------------------------------------------
    def finish(self) -> None:
        for idx, t in enumerate(self.toks):
            if t.kind == "bad":
                if t.text in _BAD_OPERATORS:
                    code, msg = _BAD_OPERATORS[t.text]
                    self.err(code, t, msg)
                    self.flagged.add(idx)
                else:
                    self.err("KS007", t, f"unexpected character {t.text!r}; kOS source is Kerboscript, not Python or C")
                    self.flagged.add(t.pos)
            elif t.kind in ("ident", "kw"):
                if _name(t) in _PYTHON_WORDS:
                    self.pywords.append((_name(t), t, False))
            if t.text in _BAD_OPERATORS and t.pos not in self.flagged:
                code, msg = _BAD_OPERATORS[t.text]
                self.err(code, t, msg)
                self.flagged.add(t.pos)
        # f-strings: an f / rf / fr prefix glued to a string literal
        for idx in range(self.n - 1):
            t = self.toks[idx]
            nx = self.toks[idx + 1]
            if t.kind == "ident" and nx.kind == "str" and t.end == nx.pos and t.text.lower() in ("f", "rf", "fr"):
                self.err("KS113", t, "kOS has no f-strings; write 'print \"a\" + b.' or 'print \"a: \" + b.'")
                self.flagged.add(t.pos)
        # python words that are not variables of this script
        seen_py: set[int] = set()
        for low, tok, is_suffix in self.pywords:
            if low in self.assigned:
                continue
            key = tok.pos
            if key in seen_py:
                continue
            seen_py.add(key)
            code, msg = _PYTHON_WORDS[low]
            self.err(code, tok, msg)
            self.flagged.add(tok.pos)
        # names
        for name, tok, nowarn in self.uses:
            if nowarn or name in self.assigned or name.upper() in KNOWN_NAMES:
                continue
            if tok.pos in seen_py:
                continue
            self.err("KS302", tok, f"'{tok.text}' is never assigned in this file and is not a kOS built-in", "warning")
        for name, tok, root in self.suffix_uses:
            if name.upper() in KNOWN_SUFFIXES:
                continue
            if root is not None:
                root_name = _name(root)
                # A lexicon key may be any identifier, and a value that comes from a
                # library loaded with runpath() cannot be typed here, so an unknown
                # suffix on such a root is not reported (the root itself is reported
                # as an unknown identifier).
                if root_name in self.lex_vars or (
                    root_name not in self.assigned and root_name.upper() not in KNOWN_NAMES
                ):
                    continue
            self.err(
                "KS301",
                tok,
                f"'{tok.text}' is not a known kOS suffix; check the spelling against the structure documentation",
            )
        # safety lint
        if not self.saw_unpacked:
            self.err(
                "KS901",
                (1, 1),
                "script never waits for ship:unpacked; add 'wait until ship:unpacked.' before steering or staging",
                "warning",
            )
        if self.throttle and not self.throttle[-1][1]:
            tok = self.throttle[-1][0]
            self.err(
                "KS902",
                tok,
                "throttle is left locked above 0; end the script with 'lock throttle to 0.' or 'unlock throttle.' / 'unlock all.'",
                "warning",
            )
        for tok, mode in self.sasmode:
            if mode.upper() not in SAS_MODES:
                self.err(
                    "KS903",
                    tok,
                    "invalid SAS mode " + repr(mode) + "; use one of " + ", ".join(sorted(m for m in SAS_MODES if m)),
                    "warning",
                )
        for tok, index, is_zero in self.warp_sets:
            if is_zero:
                continue  # warping back to 1x needs no guard
            if any(j > index for j in self.wait_until_at):
                continue  # a later `wait until` brings the game back to physics
            self.err(
                "KS904",
                tok,
                "time warp is set without a later 'wait until' guard; add 'wait until <condition>.' and "
                "'set kuniverse:timewarp:warp to 0.' before the next physics-dependent step",
                "warning",
            )
        for tok in self.run_warnings:
            self.err(
                "KS905",
                tok,
                "'run' takes a literal file name; a bare word is used as the name itself, so use runpath(\"...\") for a variable",
                "warning",
            )

    def scan_unpacked(self) -> None:
        toks = self.toks
        for j in range(self.n - 2):
            a, b, c = toks[j], toks[j + 1], toks[j + 2]
            if _is_word(a) and a.text.lower() == "ship" and b.kind == "op" and b.text == ":" and _is_word(c) and c.text.lower() == "unpacked":
                self.saw_unpacked = True
                return


_STMT_STARTERS = frozenset(
    {
        "SET", "IF", "UNTIL", "FROM", "UNLOCK", "PRINT", "ON", "TOGGLE", "WAIT", "WHEN",
        "STAGE", "CLEARSCREEN", "ADD", "REMOVE", "LOG", "BREAK", "PRESERVE", "PARAMETER",
        "FUNCTION", "LOCK", "DECLARE", "LOCAL", "GLOBAL", "RETURN", "SWITCH", "COPY",
        "RENAME", "DELETE", "EDIT", "RUN", "RUNPATH", "RUNONCEPATH", "COMPILE", "LIST",
        "REBOOT", "SHUTDOWN", "FOR", "UNSET",
    }
)


# statement keyword -> handler name (see _Checker)
_STMT = {
    "SET": "st_set",
    "IF": "st_if",
    "UNTIL": "st_until",
    "FROM": "st_from",
    "UNLOCK": "st_unlock",
    "PRINT": "st_print",
    "ON": "st_on",
    "TOGGLE": "st_toggle",
    "WAIT": "st_wait",
    "WHEN": "st_when",
    "STAGE": "st_simple",
    "CLEARSCREEN": "st_simple",
    "ADD": "st_expr_stmt",
    "REMOVE": "st_expr_stmt",
    "LOG": "st_log",
    "BREAK": "st_break",
    "PRESERVE": "st_preserve",
    "PARAMETER": "st_declare",
    "FUNCTION": "st_declare",
    "LOCK": "st_declare",
    "DECLARE": "st_declare",
    "LOCAL": "st_declare",
    "GLOBAL": "st_declare",
    "RETURN": "st_return",
    "SWITCH": "st_expr_stmt",
    "COPY": "st_expr_stmt",
    "RENAME": "st_expr_stmt",
    "DELETE": "st_expr_stmt",
    "EDIT": "st_expr_stmt",
    "RUN": "st_run",
    "RUNPATH": "st_runpath",
    "RUNONCEPATH": "st_runpath",
    "COMPILE": "st_expr_stmt",
    "LIST": "st_list",
    "REBOOT": "st_simple",
    "SHUTDOWN": "st_simple",
    "FOR": "st_for",
    "UNSET": "st_unset",
}


def _run(source: str) -> list[Diagnostic]:
    checker = _Checker(source)
    checker.tokenize()
    checker.match_brackets()
    checker.scan_unpacked()
    checker.parse()
    checker.finish()
    out: list[Diagnostic] = []
    seen: set[tuple] = set()
    for d in checker.diags:
        key = (d.line, d.col, d.code, d.message, d.severity)
        if key in seen:
            continue
        seen.add(key)
        out.append(d)
    out.sort(key=lambda d: (d.line, d.col, d.code, d.message))
    return out




def check(source: str) -> list[Diagnostic]:
    """Return the diagnostics for ``source`` (never raises)."""
    try:
        if isinstance(source, (bytes, bytearray, memoryview)):
            text = bytes(source).decode("utf-8", errors="replace")
        elif isinstance(source, str):
            text = source
        else:
            text = str(source)
        return _run(text)
    except Exception as exc:  # pragma: no cover - defensive
        return [Diagnostic(1, 1, "KS999", f"internal checker error: {type(exc).__name__}: {exc}", "error")]


# --------------------------------------------------------------------------
# REFERENCE: verified kOS 1.6.0.1 syntax for ascent / orbit / deorbit autopilots.
# --------------------------------------------------------------------------

REFERENCE = r"""
# kOS 1.6.0.1 (KSP 1.12.5) reference for flight scripts. Every line is verified
# against the kOS 1.6.0.1 documentation; the doc path is given per group.

## Language basics — doc/source/language/syntax.rst, language/flow.rst, language/variables.rst
- Every statement ends with a period: `print "hi".`   Comments run from `//` to end of line.
- Identifiers and strings are case-insensitive; identifiers are letters/digits/underscore.
- Equality is `=`, not-equal is `<>`. Logic is `and`, `or`, `not`. There is no `==`, `!=`, `&&`, `||`, `;`, `while`, `elif`, `def`, `lambda`, `++`, `--`, `#` comment or indentation block.
- Blocks are `{ }`. The period after a `}` block is optional; a single-statement body (no braces) must end with its own `.`.
- `if <expr> { } else if <expr> { } else { }`   (never put a `.` between the if body and `else`)
- `until <expr> { }`   `for <item> in <list> { }`   `from { } until <expr> step { } do { }`
- `when <expr> then { }`   `on <var> { }`   (trigger bodies: `return true.` keeps the trigger alive; `preserve.` is the old way)
- `wait 1.5.`   `wait until <expr>.`   `wait 0.` (one physics tick)
- Variables: `set x to <expr>.`  `local x is <expr>.`  `global x is <expr>.`  `declare x to <expr>.`
  `lock <name> to <expr>.`  `unlock <name>.`  `unlock all.`  `unset x.`  `toggle ag1.`  `sas on.`  `rcs off.`
  `print defined x.`   multiple: `set a to 1, b to 2.`
- Functions: `function name { parameter a, b is 0.  return a + b. }`  call `name(1,2).`
  Delegates: `set widget:onclick to myfunc@.`  Anonymous: `local f is { parameter x. return x*2. }`
- Ternary: `set x to choose "high" if altitude > 20000 else "low".`
- Compiler directives (first lines of a file): `@LAZYGLOBAL off.`  `@CLOBBERBUILTINS off.`

## Throttle and steering — doc/source/commands/flight/cooked.rst, bindings.rst
- These four controls may only be used with `lock` (never `set`):
  `lock throttle to <0..1 expression>.`   `lock steering to <direction>.`
  `lock wheelthrottle to <-1..1>.`   `lock wheelsteering to <direction>.`
- Steering accepts: a vector `v(1,0,0)`, a direction `heading(90, 5)`, `r(pitch,yaw,roll)`, `up + r(0,0,0)`, `north + r(0,90,0)`, or the string `"kill"`.
- `unlock throttle.`   `unlock steering.`   `unlock all.`
- Do NOT use `sas on` together with `lock steering` (they conflict); `lock steering` is the autopilot.

## Staging — doc/source/structures/vessels/stage.rst
- `stage.` fires the next stage (same as `stage().`); it waits one tick by itself.
- `stage:ready` (boolean: craft may stage again), `stage:number` (current stage number),
  `stage:resources`, `stage:resourceslex`, `stage:nextdecoupler`, `stage:deltav`.
- Safe staging loop:  `until stage:ready { wait 0. }  stage.`
- `ship:stagenum`, `ship:deltav`, `ship:stagedeltav(n)`, `part:stage`.

## SAS and navball — doc/source/commands/flight/systems.rst
- `sas on.`  `sas off.`  `toggle sas.`  `set sas to true.`  `rcs on.`  `lights on.`  `gear on.`  `brakes on.`  `abort on.`  `ag1 on.` … `ag10 on.`
- `set sasmode to "PROGRADE".`  valid: STABILITYASSIST, PROGRADE, RETROGRADE, NORMAL, ANTINORMAL, RADIALIN, RADIALOUT, MANEUVER, TARGET, ANTITARGET.
- `set navmode to "ORBIT".`  valid: ORBIT, SURFACE, TARGET.

## ship: suffixes used for ascent and circularisation — doc/source/structures/vessels/vessel.rst, orbits/orbitable.rst
- `ship:altitude`, `ship:apoapsis`, `ship:periapsis`, `ship:verticalspeed`, `ship:groundspeed`, `ship:airspeed`,
  `ship:velocity:surface`, `ship:velocity:orbit`, `ship:mass`, `ship:maxthrust`, `ship:availablethrust`,
  `ship:dynamicpressure` (`ship:q`), `ship:body`, `ship:latitude`, `ship:longitude`, `ship:geoposition`,
  `ship:up`, `ship:north`, `ship:facing`, `ship:prograde`, `ship:retrograde`, `ship:srfprograde`,
  `ship:status`, `ship:unpacked`, `ship:loaded`, `ship:orbit` (`ship:obt`), `ship:sensors`, `ship:controlpart`,
  `ship:parts`, `ship:engines`, `ship:rcs`, `ship:resources`, `ship:dockingports`, `ship:rootpart`, `ship:termvelocity`.
- Bound shortcuts for the same values: `altitude`, `apoapsis`, `periapsis`, `verticalspeed`, `airspeed`, `velocity`, `body`, `mass`, `maxthrust`, `up`, `north`, `facing`, `prograde`, `retrograde`, `obt`, `status`.

## orbit: and eta: — doc/source/structures/orbits/orbit.rst, orbits/eta.rst
- `ship:orbit:apoapsis`, `:periapsis`, `:body`, `:period`, `:inclination`, `:eccentricity`, `:semimajoraxis`,
  `:semiminoraxis`, `:lan`, `:argumentofperiapsis`, `:trueanomaly`, `:meananomalyatepoch`, `:epoch`,
  `:transition`, `:position`, `:velocity`, `:nextpatch`, `:nextpatcheta`, `:eta`, `:hasnextpatch`, `:patches`.
- `eta:apoapsis`, `eta:periapsis`, `eta:nextnode`, `eta:transition`.
- `ship:orbit:velocity:orbit:x` / `:y` / `:z` / `:mag` (vector suffixes).

## body: — doc/source/structures/celestial_bodies/body.rst
- `body:name`, `body:radius`, `body:mu`, `body:mass`, `body:rotationperiod`, `body:rotationangle`,
  `body:hasocean`, `body:hassolidsurface`, `body:orbitingchildren`, `body:altitude`, `body:angularvel`,
  `body:atm` (`body:atmosphere:exists`, `:height`, `:sealevelpressure`, `:oxygen`), `body:soiradius`,
  `body:geopositionof(v)`, `body:geopositionlatlng(lat,lng)`, `body:altitudeof(v)`.
- Bodies are also bound variables: `kerbin`, `mun`, `minmus`, `duna`, `jool`, `sun`, …; also `body("Mun")`, `bodyexists("Mun")`.

## Time and time warp — doc/source/structures/misc/time.rst, misc/timewarp.rst, misc/kuniverse.rst
- `time:seconds`, `time:day`, `time:year`, `missiontime`, `sessiontime`.
- `set kuniverse:timewarp:mode to "RAILS".`  ("PHYSICS" or "RAILS")
- `set kuniverse:timewarp:warp to 4.`  (index 0..7)   `set kuniverse:timewarp:rate to 1000.`  `set warp to 0.`
- `kuniverse:timewarp:issettled`, `kuniverse:timewarp:warpto(time:seconds + 60)`, `kuniverse:timewarp:cancelwarp()`.
- Always return to `set kuniverse:timewarp:warp to 0.` before a physics-dependent `wait until`.

## Vectors, directions, math — doc/source/math/*.rst
- `v(x,y,z)`, `vdot`, `vcrs`, `vang`, `vxcl`, `heading(compass,pitch)`, `r(pitch,yaw,roll)`, `q(x,y,z,rot)`, `lookdirup`, `angleaxis`, `rotatefromto`, `latlng(lat,lng)`.
- Vector suffixes `:x :y :z :mag :normalized :sqrmagnitude :direction :vec`; direction suffixes `:pitch :yaw :roll :forevector :topvector :starvector :inverse`.
- Functions: `abs ceiling floor ln log10 mod min max random randomseed round sqrt char unchar sin cos tan arcsin arccos arctan arctan2 constant():pi constant():g0`.

## Maneuver nodes — doc/source/structures/vessels/node.rst
- `set n to node(time:seconds + 120, 0, 0, 50).`  `add n.`  `remove n.`  `nextnode`, `hasnode`, `allnodes`.
- Node suffixes: `:deltav :burnvector :eta :time :prograde :radialout :normal :orbit`.

## Boot file and processor — doc/source/general/boot.rst, structures/vessels/core.rst, kosprocessor.rst
- Start a boot script with `wait until ship:unpacked.` (KSP ignores control input until the vessel is unpacked).
- `set core:bootfilename to "myboot.ks".`  `core:vessel`, `core:element`, `core:version`, `core:tag`, `core:currentvolume`, `core:messages`.
- `print processor("tag"):connection:isconnected.`   `ship:modulesnamed("kOSProcessor")[0]:volume:name`.

## Running other programs — doc/source/commands/runprogram.rst
- `runpath("lib.ks", arg1, arg2).`   `runoncepath("lib.ks").`   `run once lib.`   `run "lib.ks"(1,2).`
- `run` accepts only a literal string or a bare word (`run myfile.ks.`); use `runpath()` for a variable.

## Terminal output and files — doc/source/commands/terminalgui.rst, commands/files.rst
- `print <expr>.`   `print <expr> at (col, row).`   `clearscreen.`   `log <expr> to "file.txt".`
- `terminal:width`, `terminal:height`, `terminal:input:getchar()`, `terminal:input:haschar`.
- `copypath(from, to).`  `movepath(from, to).`  `deletepath(path).`  `exists(path).`  `create(path).`  `createdir(path).`  `open(path).`
  `writejson(obj, path).`  `readjson(path).`  `path("0:/dir").`  `volume(1):name`  `switch to 0.`

## Parts, name tags and part modules — doc/source/general/nametag.rst, general/parts_and_partmodules.rst, structures/vessels/part.rst, partmodule.rst
- Name tags: `set p:tag to "my engine".`  `ship:partstagged("my engine")`, `ship:partsdubbed("...")`, `ship:partsnamed("...")`, `ship:partstitled("...")`, `part:tag`, `part:name`, `part:title`.
- `for p in ship:parts { print p:name. }`   `p:getmodule("ModuleEngines")`, `p:modules`, `p:hasmodule("...")`, `ship:modulesnamed("kOSProcessor")`.
- Module fields/events/actions: `m:setfield("deployAltitude", 1500).`  `m:getfield("...").`  `m:doevent("activate").`  `m:doaction("...", true).`  `m:allfields`, `m:allevents`, `m:allactions`.
- Engine/other part suffixes: `e:ignition`, `e:flameout`, `e:thrust`, `e:availablethrust`, `e:maxthrust`, `e:isp`, `e:thrustlimit`, `e:activate`, `e:shutdown`, `e:gimbal`.
- Lists: `list engines in elist.`   `list parts in plist.`   `list resources in rlist.`   (also `list bodies in`, `list files in`, `list volumes in`)

## GUI — doc/source/structures/gui.rst, structures/gui_widgets/*.rst
- `local g is gui(200).`  (width, optional height)   `local b is g:addbutton("OK").`   `g:addlabel("text").`   `g:addcheckbox("x", false).`
  `g:addtextfield("").`  `g:addpopupmenu().`  `g:addhslider(0,0,1).`  `g:addvbox().`  `g:addhbox().`  `g:addspacing(4).`
- `g:show().`   `g:hide().`   `clearguis().`   `g:x`, `g:y`, `g:draggable`, `g:skin`, `g:tooltip`.
- `set b:onclick to myfunc@.`   `b:pressed`, `b:takepress`, `b:toggle`, `b:onclick`, `b:ontoggle`, `b:exclusive`.
- Widget suffixes: `:text`, `:image`, `:tooltip`, `:visible`, `:enabled`, `:style`, `:parent`, `:gui`, `:dispose()`, `:show()`, `:hide()`.
- `set b:style:align to "CENTER".`  style suffixes: `:align :hstretch :vstretch :width :height :margin :padding :border :font :fontsize :textcolor :bg`.

## Safety rules for an autopilot
- First line of a boot script: `wait until ship:unpacked.`
- End with `lock throttle to 0.` or `unlock throttle.` / `unlock all.` (`set throttle to 0.` is a compile error: throttle is lock-only).
- Stage only when `stage:ready` is true; never call `stage.` twice in a row without a `wait 0.` or `until stage:ready`.
- Use only the SAS mode strings listed above; never combine `sas on` with `lock steering`.
""".strip()
