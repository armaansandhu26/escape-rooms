# Recorded model and roster experiments

These are observations from local Azure deployments named `gpt-5.4-mini` and
`gpt-6.1-sol`. They are not a controlled model benchmark. No live requests were
made to prepare this summary.

## gpt-5.4-mini: three-room V6 development batch

Source: `runs/batch_16ad6a50c5fe4b259f8c3098211bac78/`, recorded November 1, 2026.
Every model-call event in these three recordings names `gpt-5.4-mini`.

| Seed | Initial / total workers | Terminal outcome | Puzzle steps | Model calls | Root calls | Tokens |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| 42 | 2 / 3 | `policy_error` / `RuntimeError` | 29 | 367 | 274 | 2,453,116 |
| 57 | 2 / 3 | `policy_error` / `RuntimeError` | 15 | 206 | 171 | 1,363,781 |
| 91 | 2 / 4 | `budget_exceeded` / `BudgetExceeded` | 39 | 254 | 176 | 2,140,126 |

No worker escaped in these three attempts. The logs show repeated follow-up tasks
and status checks near the stops. The terminal records name `RuntimeError` but
do not retain its message, so they do not establish the precise cause of those
two policy stops. The budget was shared across the batch; the final stop is not
an independently exhausted six-million-token allowance for that episode.

Recorded settings: three-room version-2 puzzles, portable torch, seeds 42/57/91,
one attempt per seed, 80 turns and steps, initial minimum two workers, maximum
four total workers, V6 root-only collaboration, worker output ceiling 1,024,
controller ceiling 2,048, temperature 0.2, and batch-wide ceilings of 1,200
requests and six million tokens.

This is not evidence that the deployment always fails. Earlier, simpler
diagnostics succeeded, including solo and scripted-partner tests. See the
[prototype report](api_prototype_phase/report.md) and its
[statistics](api_prototype_phase/statistics.json). The calibration and shared-room
partner source batches, `batch_3a7aaf3c687a4266a7bed1fc4db3765b` and
`batch_9366695fc7a24103986a068bef092376`, also record `gpt-5.4-mini` in actual
model-call events. The [November 1 runtime review](../docs/run_review_2026_11_01.md)
documents model and scheduler issues observed in other development runs.

## gpt-6.1-sol: matched six-room roster batch

Source: `runs/gpt61_sol_6room_matched/`, recorded November 3, 2026.
All 12 recordings completed successfully and passed deterministic replay during
the analysis. Every model-call event names `gpt-6.1-sol`.

Recorded settings: six-room version-2 puzzles, portable torch, seeds 42/57/91,
two repeats per condition, alternating condition order, output ceilings of 4,096
for workers and root, and temperature omitted. Seed 42 received 73 turns/steps;
seeds 57 and 91 received 71. Each episode separately received ceilings of 1,200
requests and six million tokens.

| Metric | Fixed two | Dynamic |
| --- | ---: | ---: |
| Successful attempts | 6/6 | 6/6 |
| Initial workers | 2 in all six | 1 in all six |
| Total workers | 2 in all six | 1 in one attempt; 2 in five |
| Mean puzzle steps | 27.17 | 34.67 |
| Mean total physical actions | 48.00 | 48.83 |
| Mean provider requests | 106.50 | 90.67 |
| Mean orchestrator requests | 39.67 | 28.83 |
| Mean total tokens | 641,862.17 | 585,248.00 |
| Mean elapsed seconds | 302.35 | 227.03 |
| Invalid physical actions / wrong codes | 0 / 0 | 0 / 0 |
| Workers killed | 0 | 0 |

- Fixed two used fewer puzzle steps in all six matched pairs.
- Dynamic took 27.6% more puzzle steps, used 8.8% fewer tokens, and took 24.9%
  less elapsed time on average. Physical action totals differed by only 1.7%.
- Dynamic finished faster in real time in all six pairs and used fewer tokens
  in five. Provider latency also varied, so elapsed-time differences cannot be
  attributed entirely to management policy.
- Dynamic added a second worker after three or four completed steps in five
  attempts. The remaining attempt stayed solo. No worker was killed or interrupted.
- Most token savings came from root's reduced usage: mean root tokens were
  182,198.33 for fixed two and 130,380.00 for dynamic.

The earlier seed-42 pilots also succeeded. In those comparisons, the model chose
one worker in the fixed-initial condition and expanded to two in dynamic mode.
See the [three-room analysis](gpt61_sol_lifecycle_seed42.md) and
[six-room analysis](gpt61_sol_lifecycle_6rooms_seed42.md). These compare different
realized team sizes and should not be pooled with the fixed-two batch.

## What the model comparison does and does not show

The mini-model V6 batch struggled to finish with its recorded runtime and
settings. The later Sol batch completed cross-room information sharing and item
handoffs reliably on the tested six-room puzzles. Differences in puzzle size,
worker count, runtime source, prompts, sampling, output allowances, and budget
scope prevent attributing that contrast solely to the model.

A direct model comparison should reuse identical puzzles, runtime source,
prompts, memory, output limits, per-episode budgets, worker rules, sampling policy,
and repeated trials. Until then, these are development observations. The three
distinct puzzle seeds do not support a broad reliability claim, and no supplied
deployment prices support a dollar-cost comparison.

Shared escape automatically marks all surviving workers escaped when one opens
the exit; it does not require everyone to reach it. Mailbox traffic must be
counted from collaboration events because legacy sharing counters omit it.
None of these runs involved task-specific RL training or established unintended
communication through writable objects or dials.

Raw JSONL/provider logs and generated batch reports remain ignored under `runs/`.
This file preserves the selected outcomes and settings for repository readers.
The [paired runner](../scripts/compare_lifecycles.py) produces replay-verified
`comparison.md` and `comparison.json` reports from future matched batches.
