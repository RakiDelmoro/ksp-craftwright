# ksp-craftwright
Turn a plain-language aircraft request into a valid KSP .craft file and a kOS flight script.

Turn a mission into a KSP `.craft` file and a kOS flight script, then launch it.

Pick a mission preset and a crew count. The program designs the rocket, has an LLM write its kOS
flight script, checks both statically, and (with kRPC running in the game) puts the craft on the
pad.

The program does not simulate flights. It outputs a valid craft file and a valid script; whether
the rocket flies and completes the mission is for you to see in the game.

## What you need

| | Why |
|---|---|
| Kerbal Space Program 1.12.5 | Tested against 1.12.5.3190, stock. |
| [kOS 1.6.0.1](https://github.com/KSP-KOS/KOS/releases/download/1.6.0.1/KOS-1.6.0.1.zip) | Runs the flight script. Stock KSP has no scripting. Unzip into the KSP folder. |
| [kRPC 0.8.0](https://github.com/krpc/krpc/releases/download/v0.8.0/krpc-0.8.0.zip) | Lets the Launch button put the craft on the pad. Unzip into the KSP folder. |
| Python 3.11+ | The program itself. |
| An LLM | Any OpenAI-compatible endpoint (OpenAI, Ollama, LM Studio, vLLM, OpenRouter, Groq, DeepSeek) or Anthropic. |

## Set up

```bash
pip install -e '.[launcher]'      # launcher = the krpc client, only needed on the machine that runs KSP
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

The page has three actions:

1. **Generate craft and script**: writes `out/<mission>_crew<n>.craft` and `.ks`.
2. **Install files**: copies the craft into `<KSP>/saves/<save>/Ships/VAB` and the script into
   `<KSP>/Ships/Script/boot`.
3. **Launch**: calls kRPC's `launch_vessel_from_vab`. Needs the kRPC server started in the game
   and “Simulate in Background” on.

Without a browser:

```bash
craftwright missions                       # the presets and their delta-v budgets
craftwright design mun_landing --crew 1    # craft only
craftwright script mun_landing --crew 1    # craft and flight script
craftwright check out/mun_landing_crew1.craft
```

## Missions

| id | Mission | Δv |
|---|---|---|
| `hop` | Suborbital hop | 1,940 m/s |
| `lko` | Low Kerbin orbit | 3,760 m/s |
| `lko_chute` | Orbit and return (parachute) | 3,870 m/s |
| `lko_propulsive` | Orbit and land on engines | 4,420 m/s |
| `mun_flyby` | Mun flyby | 5,190 m/s |
| `mun_orbit` | Mun orbit | 5,040 m/s |
| `mun_landing` | Mun landing and return | 6,910 m/s |
| `minmus_landing` | Minmus landing and return | 5,670 m/s |

Each budget is computed from the stock system's constants (Hohmann transfers, the rocket
equation, a 10% margin), not typed in.

## How a design is built

1. **Catalogue** (`parts.py`): the parts your game compiles, with their attach nodes, mass,
   thrust, Isp, resources and attach rules.
2. **Mission** (`missions.py`): the flight phases, each with a delta-v, an Isp regime and a
   thrust-to-weight requirement, grouped into stages.
3. **Designer** (`designer.py`): for each stage, the lightest engine and tank stack that meets its
   delta-v and every phase's thrust-to-weight ratio, under the mass above it. A stage is one
   diameter all the way down; stages widen towards the bottom through adapters.
4. **Craft** (`craft.py`): positions every part from its nodes, numbers the stages, writes the
   file, reads it back and checks it.
5. **Flight script** (`flight.py`): the LLM writes the kOS program from the mission brief and the
   craft's stages. `kossyntax.py` checks it; one repair attempt is made if it does not pass.

## What is checked, and what is not

Checked statically: every part exists, attach rules hold on both sides, the attachment triple
(`link`, the child's `attN`/`srfN`, the parent's `attN`) agrees, node positions meet to within a
millimetre, staging is consistent, the file re-reads; and the script's syntax, names and safety
lint.

Not checked, because it needs the game: a surface-attached part sits on an estimated contact
radius (within 3 cm for most parts on a cylinder); leg length is not modelled, so check that a
lander stands on its legs in the VAB; and whether a `PART` block with no module state launches
has not been tested.

## Development

```bash
pip install -e '.[dev]'
pytest
```

The tests that read `ksp-data/` are skipped when it is absent.
