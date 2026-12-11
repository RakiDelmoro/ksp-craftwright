# ksp-craftwright
Turn a plain-language aircraft request into a valid KSP .craft file and a kOS flight script.

Turn a mission into a KSP `.craft` file and a kOS flight script, then launch it.

Pick a mission preset and a crew count. An LLM designs the rocket through the tools this program
gives it: it looks parts up, chooses every part, checks the delta-v and thrust, and writes the
kOS flight script. The program does the arithmetic, places the parts, writes both files and
checks them. With kRPC running in the game, Launch puts the craft on the pad and kOS flies it.

The program does not simulate flights. It outputs a valid craft file and a valid script; whether
the rocket flies and completes the mission is for you to see in the game.

## What you need

| | Why |
|---|---|
| Kerbal Space Program 1.12.5 | Tested against 1.12.5.3190, stock. |
| [kOS 1.6.0.1](https://github.com/KSP-KOS/KOS/releases/download/1.6.0.1/KOS-1.6.0.1.zip) | Runs the flight script. Stock KSP has no scripting. Unzip into the KSP folder. |
| [kRPC 0.8.0](https://github.com/krpc/krpc/releases/download/v0.8.0/krpc-0.8.0.zip) | Lets the Launch button put the craft on the pad. Unzip into the KSP folder. |
| Python 3.11+ | The program itself. |
| An LLM | Any OpenAI-compatible endpoint (OpenAI, Ollama, LM Studio, vLLM, OpenRouter, Groq, DeepSeek) or Anthropic. The model must support tool calling. |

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

The craft must carry a kOS computer, so `ksp-data/GameData/kOS` has to be there. If kOS was
installed after the last copy, copy that folder and the new `KSP.log` again.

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

1. **Generate craft and script**: the LLM designs the craft. The log shows every tool call it
   makes. It writes `out/<name>.craft` and `out/<name>.ks`.
2. **Install files**: copies the craft into `<KSP>/saves/<save>/Ships/VAB` and the script into
   `<KSP>/Ships/Script/boot`. The save must be the one loaded in the game.
3. **Launch**: calls kRPC's `launch_vessel_from_vab`. Needs the kRPC server started in the game
   and “Simulate in Background” on. A vessel already on the pad is never recovered away.

Without a browser:

```bash
craftwright missions                       # the presets and their delta-v budgets
craftwright design mun_landing --crew 1    # the LLM designs; writes the craft and its flight script
craftwright check out/mun_landing_crew1.craft
```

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
   `build`, `kos_reference`, `write_script`, `finish`. The LLM chooses every part; the tools
   work out the mass, delta-v and thrust-to-weight, join the parts node to node, number the
   stages, write the file and check it. A stage is one diameter all the way down; stages widen
   towards the bottom through adapters the tools insert.
5. **Craft** (`craft.py`): positions every part from its nodes, numbers the stages, writes the
   file, reads it back and checks it.
6. **Flight script**: the LLM writes the kOS program from the reference in `kossyntax.py` and
   the staging table `build` returns. `kossyntax.py` checks it; it also has to fit the disk of
   the craft's kOS computer.

## What is checked, and what is not

Checked statically: every part exists, attach rules hold on both sides, the attachment triple
(`link`, the child's `attN`/`srfN`, the parent's `attN`) agrees, node positions meet to within a
millimetre, staging is consistent, the file re-reads; the craft carries exactly one kOS computer
and it is not on a jettisoned stage; and the script's syntax, names, safety lint and size.

Not checked, because it needs the game: a surface-attached part sits on an estimated contact
radius (within 3 cm for most parts on a cylinder); leg length is not modelled, so check that a
lander stands on its legs in the VAB; whether a `PART` block with no module state launches has
not been tested; and nothing about the flight itself.

## Development

```bash
pip install -e '.[dev]'
pytest
```

The tests run against a synthetic install written as real part configs (`tests/conftest.py`) and
a scripted LLM, so they need neither a game folder nor a network. The tests that read a copied
`ksp-data/` are skipped when it is absent.
