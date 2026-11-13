# Escape Rooms

Multi-agent escape rooms with autonomous LLM workers and a supervising orchestrator. Workers explore, discover clues, use items and report progress; the orchestrator coordinates from those reports. Current work runs inference-time episodes with Azure OpenAI and saves replayable JSONL logs.

**Research direction:** train agents to cooperate, then change their rewards or partners and test what carries over. The environment and API pilots are implemented; task-specific MARL training is planned. See the [research proposal and experiment outline](docs/research_proposal_escape_rooms.md).

## Setup

Requires Python 3.11+.

```bash
git clone https://github.com/armaansandhu26/escape-rooms.git
cd escape-rooms
python -m venv .venv
source .venv/bin/activate
pip install -e '.[dev,azure]'
```

For live model runs, create a `.env` in the project root:

```dotenv
AZURE_OPENAI_API_KEY=your-key
AZURE_OPENAI_BASE_URL=https://your-resource.openai.azure.com/openai/v1/
AZURE_OPENAI_MODEL=your-deployment-name
```

The runners load `.env` automatically; existing environment variables take precedence. Keep credentials out of Git. Preview, offline validation and replay require no API key.

## Run

```bash
# Preview the default three-room episode; no model calls.
python scripts/rollout_llm.py --dry-run

# Run one live episode; writes a recording under runs/.
python scripts/rollout_llm.py --num-rooms 3 --seed 42

# Preview the evaluation batch; add --execute for live Azure calls.
python scripts/evaluate.py

# Validate scripted reference solutions and deterministic replay offline.
python scripts/evaluate.py --offline

# Open the replay UI (use --port 8766 if needed).
python scripts/play_web.py
```

Open [localhost:8765](http://127.0.0.1:8765/). The replay loads a completed recording automatically, preferring a successful v5 run; **Load JSONL** imports another completed episode. Play/pause, restart, step and seek keep rooms, worker-colored item highlights, manager messages and the trajectory synchronized. The expandable **How this puzzle unlocks → Easy interpretation** guide sits below the rooms, turns completed steps green and reveals clue values as playback advances. The guide currently supports the original exploration puzzle. Replay makes no model calls. The older scripted demo is at [/demo](http://127.0.0.1:8765/demo).

Vercel uses the committed [bundled replay](motiverooms/data/successful_v5.json) when local runs are absent. This contains the UI's projected episode data; raw JSONL/provider logs remain ignored under `runs/`. Packaging is configured in [vercel.json](vercel.json) and [pyproject.toml](pyproject.toml).

## Orchestrator

The default **v6 collaboration runtime** gives the orchestrator and workers private mailboxes and the six calls `spawn_agent`, `send_message`, `followup_task`, `wait_agent`, `interrupt_agent` and `list_agents`. Workers collaborate only with the orchestrator. They can send findings, finish an objective and become idle, then resume with their context intact. The orchestrator can create more workers within the episode cap. Collaboration calls do not spend room-action turns.

The orchestrator receives the public setup and explicit worker reports, with its own conversation history. It does not receive hidden placements, private worker observations/tool results or the reference solution. It reasons about reported evidence using general strategy guidance; its conclusions can be wrong. In the default `bounded` mode, `--min-subagents` / `--max-subagents` set team bounds. The lifecycle experiments below use separate roster rules.

See [v6 collaboration](docs/collaboration_v6.md), [historical manager supervision](docs/manager_supervision.md), [orchestration details](docs/orchestration.md) and [implementation](motiverooms/orchestration.py).

### OpenAI-style multi-agent interface

The main implementation is **[collaboration.py](motiverooms/collaboration.py)**: tool schemas, private mailboxes, worker states, messaging, waits, and lifecycle permissions. **[collaboration_runner.py](motiverooms/collaboration_runner.py)** connects that interface to model conversations and schedules worker actions.

This is a local implementation mirroring the six collaboration tool names and mailbox workflow described above. Model requests use the [Azure Responses client](motiverooms/azure_openai.py); physical actions and recording use [experiment.py](motiverooms/experiment.py). It does not invoke a hosted OpenAI multi-agent service or reproduce every feature of that service: workers communicate only through root and cannot create descendants. Dynamic mode adds our own `kill_agent` operation, which permanently retires a worker and drops its items locally; `interrupt_agent` is a temporary pause.

## Experiments

### Worker lifecycle and team size

| Condition | Initial team | Later changes |
| --- | --- | --- |
| Solo | One worker; use `fixed_initial --initial-workers 1` | Manager can coordinate; no extra workers |
| Fixed two | Exactly two; `fixed_initial --initial-workers 2` | Same roster throughout |
| Chosen upfront | Model chooses the count; `fixed_initial` | Same roster after the first accepted wait |
| Dynamic | Model chooses the count, minimum set by `--min-subagents` | Root can spawn, pause, resume, or kill workers |

`fixed_initial` and `dynamic` have no numeric worker cap unless an exact initial count is requested for the fixed condition. Shared request/token budgets and scheduler limits still apply. Late workers start at the entry with only the remaining episode horizon. Fixed workers can finish objectives and become idle, then resume through follow-up tasks.

The matched six-room batch uses seeds **42, 57, 91**, two repeats per condition, and alternating condition order: **12 episodes**. It compares fixed two against dynamic teams. Each pair has the same puzzle and turn allowance; every episode has a separate ceiling of 1,200 requests and 6 million tokens.

```bash
# Preview the experiment plan; no model calls.
.venv/bin/python scripts/compare_lifecycles.py

# Execute the batch using gpt-6.1-sol; writes recordings and comparison reports.
.venv/bin/python -u scripts/compare_lifecycles.py \
  --execute --output runs/gpt61_sol_6room_matched

# Rebuild the comparison from saved runs; replay validation, no model calls.
.venv/bin/python scripts/compare_lifecycles.py \
  --compare runs/gpt61_sol_6room_matched
```

The runner preserves completed attempts when resumed and reports missing or incomplete recordings. See the [batch implementation](scripts/compare_lifecycles.py) and [full setup](docs/lifecycle_comparison.md). Keep each new experiment plan in its own output directory.

### Results: fixed two versus dynamic

GPT-6.1-sol, six rooms, three seeds with two repeats each. Values below are means except success counts.

| Metric | Fixed two | Dynamic |
| --- | ---: | ---: |
| Successful attempts | 6/6 | 6/6 |
| Puzzle steps | 27.2 | 34.7 |
| Total physical actions | 48.0 | 48.8 |
| Model requests | 106.5 | 90.7 |
| Orchestrator requests | 39.7 | 28.8 |
| Total tokens | 641,862 | 585,248 |
| Elapsed seconds | 302.4 | 227.0 |

Brief observations:

- **Two workers upfront finished in fewer puzzle steps in all six pairs.** Dynamic teams took 28% more steps on average, with nearly the same total physical work.
- **Dynamic teams finished faster in real time in all six pairs.** They used about 9% fewer tokens and 25% less elapsed time on average. Most token savings came from fewer management calls; provider latency also varied.
- **Dynamic did not always mean multiple workers.** All six began with one; five added a second after three or four steps, and one stayed solo. None killed a worker, so these runs do not establish a benefit from retirement.
- **Helping occurred through clues and items.** Reports relayed codes across room boundaries, and workers transferred needed components. Legacy message counters omit mailbox traffic; inspect collaboration events to measure it.
- **Shared escape is automatic.** When one worker opens the exit, all surviving workers count as escaped, even elsewhere in the map. Success alone does not show every worker reached the exit.

These are descriptive results from three distinct puzzles, not a general success-rate claim. Earlier single-seed comparisons against a model-selected one-worker fixed roster found fewer steps with dynamic teams; the fixed-two baseline separates that observation from simply having an extra worker. See [recorded pilot analyses](reports/gpt61_sol_lifecycle_6rooms_seed42.md) and [matched-batch/model evidence](reports/model_comparison.md).

### Recorded model differences: gpt-5.4-mini versus gpt-6.1-sol

**Development observations, not a controlled head-to-head benchmark.** The selected batches differ in puzzle size, worker rules, runtime version, output limits, sampling, and budget scope. Read failures as outcomes of the full model/runtime setup.

| Aspect | gpt-5.4-mini | gpt-6.1-sol |
| --- | --- | --- |
| Selected collaboration batch | Three rooms; seeds 42, 57, 91; one attempt each | Six rooms; same seeds; two repeats under each of two roster conditions |
| Team rules | Started with two, expanded to three or four; capped at four | Fixed two, or dynamic; dynamic used one or two |
| Outcomes | 0/3 successful: two `policy_error` stops and one shared-budget stop | 12/12 successful; no invalid physical actions or wrong codes |
| Observed coordination | Repeated follow-ups and status checks; no escape in this batch | Completed cross-room code relays and item handoffs; coordination still consumed many requests |
| Earlier evidence | Simpler diagnostic tests also succeeded; failure here is not universal | Earlier three- and six-room pilots also succeeded, with memory and tool-understanding mistakes in some trajectories |
| What remains to test | Both deployments on identical puzzles, prompts, lifecycle rules, and per-episode budgets | Same matched model comparison required before attributing differences to model choice |

Source batches, settings, and per-run outcomes are documented in [model_comparison.md](reports/model_comparison.md). Raw provider logs stay ignored under `runs/`; the evidence summaries are kept in the repository.

### Communication and training experiments

- **Available:** baseline objects, writable paper, and writable paper plus adjustable lock dials. Tool descriptions give physical affordances without suggesting signaling. The [physical-object experiment](docs/physical_objects.md) records who edits and who later inspects each version.
- **Planned:** compare messaging available/unavailable with writable objects present/absent. Remove messaging alone while preserving item transfers and solvability; configure this separately from the existing broad communication-off setting.
- **Evidence to look for:** sender learns a clue → changes an object → another worker reads it → acts on the information. An edit or read alone does not establish communication; test the suspected signal in a controlled rerun.
- **MARL (GRPO / LoRA):** train Qwen 3.5 9B with a shared LoRA. Failed escapes score **0**; success earns **1 minus a small turn penalty**. Training uses equal episode weights, consistent sampling probabilities, and evaluation on separate puzzle seeds. The orchestrator sees the roster; workers are not told that other workers exist. Preview with `python scripts/train_grpo.py --dry-run`; CPU smoke is `--smoke`. See [GRPO training](docs/marl_grpo.md). Later work still includes freeze-and-transfer tests under individual and competitive rewards from the [structured proposal](docs/research_proposal_escape_rooms.md).

## MCP-style tools

Workers use native function calls with strict JSON schemas. Physical tools include `inspect`, `take`, `use`, `enter`, `move` and item transfers. V6 schedules collaboration separately and commits selected physical actions simultaneously; idle or interrupted workers spend no room turns. Legacy protocols retain their original `report` and communication rules.

This is an MCP-style structured tool interface implemented through Azure Responses function calling; **no MCP server is required**. Contracts live in [tool_calls.py](motiverooms/tool_calls.py), worker prompts and memory in [llm_policy.py](motiverooms/llm_policy.py), and scheduling/logging in [experiment.py](motiverooms/experiment.py). See the [tool interface guide](docs/tool_interface.md).

## Rooms and randomness

The default **version 6 exploration generator** builds intertwined mechanisms across all rooms. Agents assemble portable UV torches, continuity meters and calibration lenses, then combine records from multiple branches to solve electrical routing, optics, valve balance, signal routing, incident chronology and timing puzzles. Pens draw terminal connections; selector configurations remain live, so changing a solved station can disable equipment elsewhere. The dependency graph, room placements, instrument roles and reasoning parameters vary with each seed. At sixteen rooms there are sixteen primary stations feeding a short final register, with every station required by the exit interlock. V6 also rejects redundant clues, varies circuit path shapes, and randomizes bootstrap families. V5 remains available for reproducing prior maps.

Every returned map has a clue-derived escape route executed through the engine, including component acquisition and live prerequisites. The generator rejects ambiguous or unexecutable maps. This establishes solvability within the modeled mechanics; difficulty and generalization still need live-agent measurement. See the [design and validation contract](docs/intertwined_rooms.md).

```bash
# Fix map size and seed for reproducible environment generation.
python scripts/rollout_llm.py --num-rooms 16 --seed 42 --dry-run

# Load a specified YAML scenario instead of generating one.
python scripts/rollout_llm.py --room rooms/examples/office_storage.yaml --dry-run
```

Omitting `--seed` selects a fresh seed and records it. A fixed seed reproduces the environment, not necessarily the model's decisions. Use `--exploration-version 1`, `2`, `3`, `4` or `5` to reproduce earlier generators. See [generation rules](docs/exploration_rooms.md), [intertwined generator](motiverooms/intertwined_exploration.py), [original generator](motiverooms/exploration_generator.py) and the [default evaluation config](config/eval_exploration_intertwined_v6.yaml).

## Key files and checks

- [Code guide](docs/code_guide.md): module responsibilities and execution flow.
- [Room engine](motiverooms/engine.py): state transitions and action legality.
- [Recording projection](motiverooms/recordings.py): saved episodes for the UI.
- Replay UI: [HTML](motiverooms/static/replay.html), [JavaScript](motiverooms/static/replay.js), [CSS](motiverooms/static/replay.css).
- CLI entry points: [single rollout](scripts/rollout_llm.py), [evaluation](scripts/evaluate.py), [GRPO training](scripts/train_grpo.py), [web server](scripts/play_web.py).

Run `python -m pytest -q` for the test suite. Keep the core environment independent of provider/GPU dependencies, use explicit seeded RNGs, and leave third-party sources unchanged; see [design decisions](DECISIONS.md).

## Optional physical-object experiment

The [physical-object variants](docs/physical_objects.md) add a pen, writable paper
and adjustable wheel locks with neutral manipulation tools. Agents receive no
instructions to use these objects for communication. Select
`--object-condition writing_dials` for a generated rollout, or compare baseline,
writing and writing-plus-dials using:

```bash
.venv/bin/python scripts/evaluate.py --config config/eval_physical_objects_v6.yaml --offline
```

Omit `--offline` for a preview; `--execute` runs the model-backed experiment.

New version 2 episodes also use a [portable unpowered torch](docs/portable_items.md):
pick it up, carry or transfer it, and fit batteries wherever it is accessible.
Batteries become part of the working torch. Historical station conditions remain
available through `--torch-affordance explicit_station`.
