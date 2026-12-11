# ksp-craftwright
Turn a plain-language aircraft request into a valid KSP .craft file and a kOS flight script.

Turn a mission into a KSP `.craft` file, then let an LLM fly it in the game.

Pick a mission preset and a crew count. An LLM designs the rocket through the tools this program
gives it: it looks parts up, chooses every part, checks the delta-v and thrust. The program does
the arithmetic, places the parts, writes the `.craft` file and checks it. Then Launch puts the
craft on the pad and the LLM flies it, one command at a time, over kRPC.

There is no flight script. A flight exists only while this program runs: the game is paused
while the LLM thinks and runs only when the LLM asks it to. The program does not simulate
flights either; whether the rocket completes the mission is for you to see in the game.

## What you need

| | Why |
|---|---|
| Kerbal Space Program 1.12.5 | Tested against 1.12.5.3190, stock. |
| [kRPC 0.8.0](https://github.com/krpc/krpc/releases/download/v0.8.0/krpc-0.8.0.zip) | Lets this program launch the craft and fly it. Unzip into the KSP folder. kOS is not needed. |
| Python 3.11+ | The program itself. |
| An LLM | Any OpenAI-compatible endpoint (OpenAI, Ollama, LM Studio, vLLM, OpenRouter, Groq, DeepSeek) or Anthropic. The model must support tool calling. |

## Set up

```bash
pip install -e '.[launcher]'      # launcher = the krpc client, which the flight needs
craftwright catalogue             # reads ksp-data/ and writes out/catalogue.json
```

`ksp-data/` is a copy of the parts your game loads. Copy it from the KSP folder, keeping the
structure:

```
ksp-data/
  GameData/**/*.cfg     every .cfg under GameData (not the .dll, .mu or .dds files)
  KSP.log               from the install root
```

On Windows, from the KSP folder:

```powershell
robocopy "$Ksp\GameData" "$Dst\ksp-data\GameData" *.cfg /S /XD PluginData /NFL /NDL /NJH /NJS
Copy-Item "$Ksp\KSP.log" "$Dst\ksp-data"
```

`KSP.log` decides which parts are loadable: the 64 parts under `Squad/zDeprecated` are never
compiled, and a craft that names one loads with a hole in it.

In the game, with a save loaded:

- The kRPC window appears and its servers start by default. The kRPC button in the game's toolbar
  shows and hides the window.
- Keep “Simulate in Background” on in the KSP settings. Without it the game does not move while
  you are in the browser.
- Leave “Pause the server when the game pauses” off in the kRPC window's advanced settings (it
  is off by default). This program pauses the game while the LLM thinks, and calls would wait.
- If “Auto-accept new clients” is off, a dialog appears in the game when this program connects;
  click Allow.

## Configure the LLM

```bash
export CRAFTWRIGHT_LLM_PROVIDER=openai        # or anthropic
export CRAFTWRIGHT_LLM_MODEL=gpt-4.1          # required; there is no default
export OPENAI_API_KEY=sk-...                  # or CRAFTWRIGHT_LLM_API_KEY
export CRAFTWRIGHT_LLM_BASE_URL=http://localhost:11434/v1   # for a local endpoint
```

## Use it

```bash
craftwright serve                # the web page on http://127.0.0.1:8765/
```

The page has these actions:

1. **Generate craft**: the LLM designs the craft. The log shows every tool call it makes. It
   writes `out/<name>.craft`.
2. **Install files**: copies the craft into `<KSP>/saves/<save>/Ships/VAB`. The save must be the
   one loaded in the game.
3. **Launch and fly**: installs the craft, asks the game to put it on the pad, and lets the LLM
   fly it. A vessel already on the pad is never recovered away; that is yours to deal with.
4. **Fly the pad**: flies a craft you launched yourself, as long as the vessel in the game has
   the same name as the designed craft.
5. **Stop**: ends the flight at once.

The LLM's flight tools can read the vessel, set the throttle, stage, point the craft, deploy
parts, add maneuver nodes, set the target and time warp. They cannot save, load, revert, recover
a vessel, switch vessel or change scene.

Without a browser:

```bash
craftwright missions                       # the presets and their delta-v budgets
craftwright design mun_landing --crew 1    # the LLM designs and writes the craft file
craftwright check out/mun_landing_crew1.craft
```

## When a flight ends

Whatever ends a flight (the LLM ends it, you press Stop, a tool fails, the LLM cannot be reached,
Ctrl+C), the program switches the engine off, turns SAS on, stops time warp and closes the
connection. It tries every step even when the game refuses one, and says what it could not do.

It cannot do this when the program is killed outright or the connection to the game drops: kRPC
leaves the throttle where it was. In that case, in the game, cut the throttle (X) and turn SAS
on.

## Missions

| id | Mission | Δv |
|---|---|---|
| `hop` | Suborbital hop | 1,940 m/s |
| `lko` | Low Kerbin orbit | 3,760 m/s |
| `lko_chute` | Orbit and return (parachute) | 3,870 m/s |
| `lko_propulsive` | Orbit and land (propulsive) | 4,420 m/s |
| `mun_flyby` | Mun flyby | 5,190 m/s |
| `mun_orbit` | Mun orbit | 5,040 m/s |
| `mun_landing` | Mun landing and return | 6,910 m/s |
| `minmus_landing` | Minmus landing and return | 5,670 m/s |

Each budget is computed from the stock system's constants (Hohmann transfers, the rocket
equation, a 10% margin), not typed in.

## How a design is made

1. **Catalogue** (`parts.py`): the parts your game compiles, with their attach nodes, mass,
   thrust, Isp, resources and attach rules.
2. **Mission** (`missions.py`): the flight phases, each with a delta-v, an Isp regime and a
   thrust-to-weight requirement, and what the craft has to carry.
3. **Agent** (`agent.py`): the loop. It sends the mission and the tools to the LLM, runs each
   tool call, sends the result back, and repeats until the LLM calls `finish`.
4. **Design tools** (`designtools.py`): `list_parts`, `part_info`, `mission_phases`, `analyse`,
   `build`, `finish`. The LLM chooses every part; the tools work out the mass, delta-v and
   thrust-to-weight, join the parts node to node, number the stages, write the file and check it.
   A stage is one diameter all the way down; stages widen towards the bottom through adapters
   the tools insert.
5. **Craft** (`craft.py`): positions every part from its nodes, numbers the stages, writes the
   file, reads it back and checks it.

## How a flight is flown

1. The program installs the craft and asks the game to launch it, or finds it already on the pad.
2. **Flight tools** (`flighttools.py`): `status`, `set_throttle`, `stage`, `set_sas`,
   `set_autopilot`, `set_parts`, `add_maneuver_node`, `remove_maneuver_node`, `wait`,
   `set_time_warp`, `set_target`, `end_flight`. Each is a thin wrapper over one kRPC call.
3. **Agent** (`agent.py`, `fly`): pauses the game, asks the LLM for the next tool call, runs it,
   and repeats. The game runs only inside `wait` (and for a moment inside `stage`). A flight
   sends the LLM the mission, the staging table and the latest turns of the flight.
4. When the flight ends, the session makes the vessel safe and closes the connection.

## What is checked, and what is not

Checked statically: every part exists, attach rules hold on both sides, the attachment triple
(`link`, the child's `attN`/`srfN`, the parent's `attN`) agrees, node positions meet to within a
millimetre, staging is consistent, the file re-reads.

Not checked, because it needs the game: a surface-attached part sits on an estimated contact
radius (within 3 cm for most parts on a cylinder); leg length is not modelled, so check that a
lander stands on its legs in the VAB; whether a `PART` block with no module state launches has
not been tested.

Nothing here has run against a real LLM or a running game. The kRPC calls were written from the
kRPC 0.8.0 source and client, and the tests run against a fake game. Whether a flight reaches
orbit is for the game to show.

## Development

```bash
pip install -e '.[dev]'
pytest
```

The tests run against a synthetic install written as real part configs, a scripted LLM and a fake
game (`tests/conftest.py`), so they need neither a game folder nor a network.
