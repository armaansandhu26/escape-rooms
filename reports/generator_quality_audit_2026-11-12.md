# Generator v5 quality audit — November 12, 2026

The generator reliably produces executable, interdependent maps in this sample.
However, the claim that both evidence records are always necessary is false for
three mechanism families. These checks support further development, not a claim
that agents cannot memorize the grammar or that the tasks require cooperation.

## Reproduce

```bash
.venv/bin/python scripts/audit_generator_quality.py \
  --sizes 1 3 8 16 20 --seeds 100 --template-samples 200 \
  --output reports/generator_quality_audit_2026-11-12.json
.venv/bin/python -m pytest tests/test_intertwined_exploration.py \
  tests/test_quality_exploration.py tests/test_binary_rewards.py \
  tests/test_isolated_workers.py tests/test_generator_quality_audit.py -q
```

The audit makes no model calls. Raw counts and reproducible counterexamples are
saved in the adjacent JSON report. Map seeds are 0–99 at each size; standalone
mechanism seeds are 0–199 for each family. Template frequencies below are from
standalone samples, not estimated frequencies of all generated maps.

## Solvability and dependencies

All 500 maps passed the generator's constructive witness verification through the
engine. Complete clues also matched an independently enumerated unique answer
for all 1,200 sampled standalone mechanisms. Both checks share the environment's
authored semantics; neither demonstrates how well a language model reasons.

| Rooms | Verified maps | Distinct labeled signatures | Mean dependency depth | Mean merge nodes | Witness actions, min–max |
| --- | --- | --- | --- | --- | --- |
| 1 | 100/100 | 100 | 3.20 | 3.03 | 52–54 |
| 3 | 100/100 | 100 | 3.27 | 3.14 | 62–76 |
| 8 | 100/100 | 100 | 3.39 | 4.35 | 106–162 |
| 16 | 100/100 | 100 | 5.36 | 10.55 | 223–316 |
| 20 | 100/100 | 100 | 5.87 | 13.98 | 295–402 |

Every sampled map has multiple initial branches and at least one merge. Every
sampled multi-room map has dependencies crossing rooms. All room hashes were
distinct within each size. Structural signatures include family order and edges;
they are not a graph-isomorphism test and do not establish unique unlabeled DAGs.
Witness action counts are executable routes, not optimal-path lower bounds.

Existing adversarial tests also check that knowing the final code cannot bypass
unsolved stations, breaking live settings disables the exit, repairing them
restores solvability, corrupted evidence is detected, and observations do not
expose internal solution fields.

## Clue necessity: three weaknesses

The previous missing-record tests show that the solver parser requires both
records. They do not show that a reasoning agent needs both. The new audit
removes each record and enumerates configurations allowed by the remaining facts.

| Family | Instances with at least one unnecessary record | Explanation |
| --- | --- | --- |
| Circuit | 0/200 | Both records needed in this sample |
| Optics | 8/200 (4%) | Symmetric targets make reflection/channel order irrelevant |
| Valves | 66/200 (33%) | Flow and port gains alone uniquely determine valve settings |
| Signal | 0/200 | Both records needed in this sample |
| Archive | 0/200 | Both records needed in this sample |
| Timing | 54/200 (27%) | Pulse A and a narrow window already identify the tick |

Concrete counterexamples:

- Valve seed 1: gains `(3, 10, 13)` and flow `20` uniquely imply `020` within
  valve values 0–4. The total-opening clue adds no information.
- Timing seed 7: period `11`, phase `5`, and window `429–440` already imply tick
  `434`. The second sensor is unnecessary.
- Optics seed 29: target `S N N S` and rotation `180°` uniquely imply input `NSSN`
  despite removing the reflection and channel-order record.

Fix by rejecting samples where either record's removal still leaves a unique
configuration. Keep the semantic ablation check alongside the existing parser
tests. This audit does not alter the generator or its seeded outputs.

## Generalization and RL concerns

- The first bootstrap station is always a circuit, and its wiring grammar has a
  fixed topology with shuffled terminal labels and coatings. This permits learning
  structural shortcuts. Variation in IDs does not remove that repeated motif.
- Small maps always contain at least six stations. One-room maps reduce travel,
  but do not reduce the number of mechanism families to learn.
- All these maps have a single-agent constructive solution. Multiple agents may
  help with parallel work, but successful escape does not itself prove cooperation
  is necessary. Compare against a solo baseline with a clearly defined budget.
- The current GRPO config repeats three training seeds. Seed freshness and larger
  held-out sets still need work before claiming generalization.
- The current three-room training cap is 24 environment steps, with a fallback
  turn budget of 36, while the single-agent witness uses 62–76 actions here.
  These are different quantities and do not prove impossibility for two workers;
  calibrate the actual team interface and budgets before interpreting failures.

Next steps: enforce clue necessity, broaden bootstrap/circuit motifs, calibrate
budgets, then measure agent success on fresh seeds and held-out compositions.
Empirical LLM difficulty, brute-force success rates, and training improvement
were not measured in this audit.
