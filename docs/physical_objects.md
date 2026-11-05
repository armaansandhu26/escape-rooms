# Physical object affordances

This experiment adds writable paper and adjustable lock wheels without prompting
agents to use them for cooperation. Direct worker messages remain restricted to
root in v6. Physical edits are a separate, local way of changing the environment.
No instruction, reward or automatic report encourages a signaling strategy.

## Actions

- `write_on(surface_id, tool_id, text)` appends permanent ink. The agent must carry
  an item with `writing_tool: true` and be able to access a visible surface in its
  current room. `writing_capacity` limits the total number of text characters
  across all entries. Printed clue text and codes remain intact. There is no
  erasure, overwrite, author label, remote read or automatic recipient.
- `set_dials(node_id, value)` sets a local lock's wheel characters, preserving case
  and leading zeros. It requires exactly the wheel count and allowed alphabet.
  Setting the accepted combination opens a closed lock. Further settings change
  the displayed characters without changing the accepted combination or relocking.
- `inspect(node_id)` reads the printed content plus all handwritten markings, or
  the current dial display. Moving into a room does not reveal their contents.
  Prior reads of a clue retain its printed value; inspect again for current ink.

Each physical action, including a rejected one, spends one worker turn. Reads
run before edits in a joint tick, so a simultaneous reader sees the previous
version. If two agents edit the same object in the same tick, the first valid
edit in roster order succeeds; the other fails and still spends its turn.
Different objects can be edited concurrently.

Available schemas describe physical effects and prerequisites only. Local object
descriptions give ink capacity and wheel alphabet/length, without suggesting
messages, signaling or cooperation. The tool schemas expose no hidden object IDs.
These actions are discovered only in rooms with the corresponding capabilities.
Existing numeric `enter` behavior is retained; alphanumeric wheel combinations
are entered using `set_dials`. A successful numeric `enter` on a wheel-equipped
lock also updates its display to the combination used.

## Matched conditions

`config/eval_physical_objects_v6.yaml` runs seeds 42, 57 and 91 under:

| Condition | Objects and operations |
|---|---|
| `baseline` | Original generated puzzle and tools |
| `writing` | One pen in an entry-room tray, one entry-room notepad, writable reverse areas on the existing shipping receipt and calendar page |
| `writing_dials` | Same writing objects plus adjustable wheels on the existing document safe |

The safe's original code still works; its wheels also accept letters. This uses
an actual puzzle mechanism, rather than adding an otherwise useless lockbox.
All puzzle codes, clue placements, passage layout, reference actions and turn
budgets are unchanged between variants of a seed. The added objects and physical
tool choices differ by condition; interpret results as a capability ablation.
The pen is a scarce, transferable item with ordinary take/give rules. Paper stays
in place. More capable object types, portable notes and combination resets are
outside this first experiment.

There are nine episodes in the supplied config. Its session budget is three
times the three-episode v6 config to cover those nine runs; it is not a per-episode
cost guarantee. Root retains its model-selected initial team and may add workers
within the existing cap. Offline reference workers validate feasibility and
replay, not spontaneous communication.

```bash
# Preview all nine conditions; no provider calls.
.venv/bin/python scripts/evaluate.py --config config/eval_physical_objects_v6.yaml

# Run reference controls without model calls.
.venv/bin/python scripts/evaluate.py --config config/eval_physical_objects_v6.yaml --offline

# Preview a single physical-object episode.
.venv/bin/python scripts/rollout_llm.py --seed 42 --object-condition writing_dials --dry-run
```

`--execute` on the evaluation command runs the model-backed experiment. A single
rollout without `--dry-run` also calls the configured provider. Existing defaults
remain baseline unless this condition/config is selected. The overlay applies to
generated shared rooms; custom YAML rooms may declare capabilities directly.

Example YAML fragments:

```yaml
items:
  pen:
    name: ink pen
    writing_tool: true
# Add a physical source for every item, as with existing puzzle items.
nodes:
  - id: paper
    wing: shared
    kind: scenery
    desc: A sheet of paper.
    location: room_1
    writing_capacity: 240
  - id: box
    wing: shared
    kind: container
    desc: A small box.
    location: room_1
    requires: {code: box_code}
    dial_alphabet: ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789
    dial_initial: '00000'
# codes.box_code may be an alphanumeric string, e.g. A1B2C.
```

## Evidence and limits

JSONL snapshots contain `object_state.annotations`, `object_state.dials` and the
physical event history. Explicit `physical_object_event` records identify each
writer, edit/version, reader and tick. Author IDs are evaluator metadata and are
not added to inspect results. Physical events and private results do not trigger
root or enter its mailbox. A worker can report an observed edit explicitly.

`metrics.physical_objects` counts writes, dial settings, inspections, and distinct
cross-agent exposures. An exposure means worker B inspected a version written by
worker A. Repeated reads of the same version do not inflate the distinct count.
Batch summaries group by `object_condition` and preserve those counts in episode
rows. Logs retain later actions for investigation.

Neither writing nor reading proves communication intent or successful use. A
worker might be keeping personal notes, trying a combination, or reading normal
puzzle state. In particular, reading a lock set by another worker includes
ordinary unlocking behavior. Classify those trajectories separately when studying
emergent signaling.

Implementation: `object_affordances.py` builds deterministic variants; `schema.py`
declares capabilities; `actions.py` and `tool_calls.py` define the two tools;
`engine.py` implements local edits and reads; `render.py` describes capabilities;
`experiment.py` records state, exposures and replay. `test_physical_objects.py`
checks costs, access, conflicts, privacy, native v6 calls and matched batches.

The v6 experiment now uses [portable unpowered torches](portable_items.md) in all
three matched conditions. This does not add instructions about indirect
communication; the same item mechanics apply to baseline and object variants.
