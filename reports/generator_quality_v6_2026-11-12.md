# Generator corrections and verification — November 12, 2026

V6 addresses the actionable weaknesses from the v5 quality audit. The original
v5 generator and saved exports remain available; a regression checks its room
hash against the original audit. V6 is now the default for new generation,
exports, evaluation, and the supplied GRPO config.

| Check | V5 audit | V6 audit |
| --- | --- | --- |
| Constructively verified maps | 500/500 | 500/500 |
| Valve records redundant in 200 standalone instances | 66 | 0 |
| Timing records redundant in 200 standalone instances | 54 | 0 |
| Optics records redundant in 200 standalone instances | 8 | 0 |
| Circuit/signal/archive records redundant | 0 | 0 |
| First bootstrap family | Always circuit | All five eligible families observed |
| Circuit solution length | Always three leads | Two, three, or four leads |

Map seeds 0–99 were tested at each of 1, 3, 8, 16 and 20 rooms. Every size had 100
distinct labeled structural signatures and all 20 eligible ordered bootstrap
family pairs. Circuit lengths among 200 standalone samples were 75 two-lead,
61 three-lead, and 64 four-lead solutions. Complete clues yielded a unique
independently enumerated solution for all 1,200 standalone mechanisms. These
counts establish checks on the sample, not an empirical agent success rate.

V6 rejects semantically redundant optics, valve and timing instances during
sampling. Circuits vary correct and alternative path lengths, failed-edge
positions, and optional dead ends. The two component-producing stations draw
from circuit, valve, signal, archive and timing families; optics cannot produce
the lens that it requires. The constructive engine witness still checks that
all tools and downstream clues are reachable.

Training changes:

- The supplied config uses fresh deterministic puzzle seeds, skipping all reserved
  development seeds. A group still repeats its puzzle for relative rewards;
  subsequent groups receive new puzzles. Explicit cycle mode remains supported.
- Sixteen fixed development seeds replace the previous three. An untouched final
  test set and held-out composition evaluation are still needed for research claims.
- Generated-room turn budgets use the verified recommendation. A null step cap
  follows that budget; explicit overrides remain supported. The scripted witness
  succeeds within this budget, and the training config's reduced `0.002` step
  penalty gives it positive reward on the three-room training configuration.

Remaining limits are intentional or require empirical measurement: small maps
still include six mechanism families; a solo solution still exists; the authored
grammars are learnable; model difficulty and actual team efficiency are not yet
measured. Avoid interpreting a successful escape as proof of necessary cooperation
or a unique labeled signature as proof of a unique unlabeled graph.

Reproduce the map and semantic checks:

```bash
.venv/bin/python scripts/audit_generator_quality.py --version 6 \
  --sizes 1 3 8 16 20 --seeds 100 --template-samples 200 \
  --output reports/generator_quality_v6_2026-11-12.json
```

Raw results are in `generator_quality_v6_2026-11-12.json`. The original v5 audit
is preserved separately. No external model calls or GPU training were used.

Validation: the full suite passed 580 tests. After updating the default evaluation
config, the affected 68 tests passed again, the GRPO scripted smoke passed, and
all three 16-room offline evaluation episodes escaped through normal recording
and orchestration. Their report is in
`runs/v6_corrections_offline_check/summary.md`. This offline reference uses one
active solver and an idle teammate; it is not evidence of learned coordination.
