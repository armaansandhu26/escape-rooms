# Intertwined mechanisms: exploration generators v5 and v6

V6 is the default generator. It combines portable instruments, live physical
configurations and a seed-dependent dependency graph. V1–V5 remain selectable
for historical experiments; saved rooms are never regenerated automatically.

## V6 quality corrections

V6 rejects valve, timing and optics instances whose remaining evidence uniquely
determines the answer after either record is removed. The check counts possible
configurations rather than relying on a parser to reject missing fields. Circuit,
signal and archive records remain necessary by construction and are checked with
an independent enumeration in the quality audit.

Circuits vary the accepted path length (two to four leads), alternate path length,
failed-edge position, and optional dead-end branch. The two component-producing
bootstrap stations vary across five families and their order; optics requires a
component and cannot bootstrap itself. Every returned map still passes the
clue-derived engine witness. Historical `version=5` uses the original RNG stream
and original templates, preserving its seeded maps.

The small-map minimum remains six stations to include all six mechanism families.
The generator still supports a solo solution: cooperation is useful to measure,
but is not mechanically mandatory. Use solo baselines and held-out compositions
when measuring coordination and generalization.

```bash
.venv/bin/python scripts/audit_generator_quality.py --version 6 \
  --sizes 1 3 8 16 20 --seeds 100 --template-samples 200 \
  --output reports/generator_quality_v6_2026-11-12.json
```

The sections below describe the shared mechanics; the v5 export and commands
explicitly marked v5 remain historical examples. Use `--version 5` with
`gen_intertwined.py` to reproduce its older exports.

## What changes between maps

A sixteen-room map has sixteen calibration stations. Every room has a primary
station; six authored mechanism families are represented. Families, badges,
room placements, corridor connections, instrument assignments, evidence
parameters and dependency edges vary with the seed. There is no repeated
four-room sector recipe. Several initial branches can be explored independently;
later stations merge evidence from earlier branches.

| Mechanism | Required reasoning | Physical operation |
| --- | --- | --- |
| Electrical routing | Find the unique intact directed path using coating specifications and a separate continuity report | Draw terminal connections with conductive ink |
| Optics | Invert a composition of rotation, reflection and channel reversal | Adjust four compass-arrow wheels |
| Cooling manifold | Satisfy both total opening and weighted delivered flow | Adjust three valve wheels |
| Signal receiver | Apply channel routing and a modular offset | Configure four receiver wheels |
| Incident archive | Combine partial precedence statements from different records | Configure badge digits chronologically |
| Shutter synchronizer | Intersect two periodic pulse streams inside an exposure window | Configure the tick selector |

Mechanism facts are split across two records. For merge nodes, those records
come from different predecessors when available. The badge on each record
matches its receiving apparatus, rather than exposing an answer or an internal
object ID. Hardware dependencies describe connected badges in ordinary text.

## Portable components

Three reusable instruments must be assembled with ordinary engine actions:

- `torch_body` + `battery_pack` → `uv_torch`: reveals fluorescent inspection films.
- `meter_body` + `meter_cell` → `working_meter`: activates electrical diagnostic readouts.
- `lens_mount` + `glass_lens` → `mounted_lens`: resolves blurred projection diagrams.

For example, take both torch components and call
`use(battery_pack, torch_body)`. The result is a portable working UV torch;
`use(uv_torch, fixture_id)` reveals that fixture's markings. Tools are not tied
to numeric station suffixes. The same instrument can be reused across the map.
A magnetic wand opens selected sliding catches. Two equivalent pens support
both conductive connections and ordinary annotations.

The battery pack and device bodies are discoverable in unlocked service drawers.
The glass lens and meter cell are recovered through two bootstrap stations.
Their consumers explicitly depend on those stations. This prevents component
cycles such as a lens trapped behind the projector which requires it.

## Observable state changes

The circuit board accepts actual leads, for example
`write_on(board_id, pen_a, A1-B2; B2-C3)`. Lead order and endpoint order do not
matter; missing, extra or repeated connections are not accepted. Wrong drawings
can be wiped and replaced. A successful drawing energizes its supply and
unlatches a diagnostic compartment.

Selector settings remain live after their compartments open. Altering a solved
mirror, valve or timing configuration can deactivate dependent apparatus.
Erasing a required electrical connection can remove power through multiple
branches. Restoring the original configuration restores operation. Previously
recovered paper records remain readable, but they cannot substitute for a
currently working supply.

The final phase display and exit interlock require every calibration station to
be operational. The exit combines four selected calibration marks with the live
output offset, producing a four-digit register value. Knowing or guessing that
value cannot bypass inactive systems.

Navigation itself stays open: room adjacency is generated independently of the
puzzle DAG. UV discovery is modeled as persistent discovery, not continuous
ray tracing; wheel values and conductive-ink connections are symbolic physical
configurations, not a general physics simulator.

## Solvability contract

Generation is constructive. Parents precede their children in a DAG, and
component-producing bootstrap stations need none of the components they hide.
All printed templates have a separate solver which receives only the displayed
task and supporting record texts. Ambiguous configurations are rejected.

The witness builder then acquires components, assembles tools, searches drawers,
reads reachable evidence, derives configurations, applies them, and opens the
exit through the real engine. It verifies current live states, rather than
merely accepting historical entries in `opened_nodes`. Every map returned by
the generator has passed this check. Saved metadata contains a room hash and
solvability certificate. Object overlays and single-agent exports are reverified
against their modified room definitions.

The proof establishes an executable escape from the starting state within the
recommended turn budget. It does not prove an optimal route or guarantee that
an agent with limited memory will solve it. Reversible experiments preserve a
solution, but repeated mistakes can still exhaust the action budget.

## Generate and test

```bash
# Reproduce a 16-room map with no model calls.
.venv/bin/python scripts/rollout_llm.py --exploration-version 5 --num-rooms 16 --seed 42 --dry-run

# Save a genuinely single-agent map and its evaluator-only certificate/reference.
.venv/bin/python scripts/gen_intertwined.py --version 5 --num-rooms 16 --seed 57 --agents 1 --output rooms/generated/intertwined_v5_16_seed57_solo.yaml

# Validate 50 seeds at several sizes; no model calls.
.venv/bin/python scripts/check_quality_generator.py --version 5 --sizes 1 4 8 16 --seeds 50

# Scripted evaluation through normal orchestration and replay logging.
.venv/bin/python scripts/evaluate.py --config config/eval_exploration_intertwined_v5.yaml --offline --output runs/intertwined_v5_check
```

When loading an exported YAML file, set `--turn-budget` to the recommendation
printed by the export script; file loading does not load evaluator sidecars.
Choose a fresh output path for each exported room. Do not supply the metadata
sidecar to an agent: it contains accepted solutions and the reference route.

The existing 16-room seed-42 solo export has a 249-action constructive witness
and recommends 505 turns. The reference is not optimized for travel. Larger
maps can require substantially more model calls than V4; keep call and token
limits separate from the physical action budget.

## Generalization and difficulty

These are finite authored grammars and can be learned. V5 varies their
composition, dependencies, instrument roles and transformations so a memorized
station order or code does not solve a new seed. This is not a guarantee of
being difficult for every model. Use held-out seeds and structural signatures,
measure success, wrong configurations, state-recovery ability and coordination,
and report results across multiple models and compositions. The validation
matrix verifies solvability, not empirical reasoning difficulty.
