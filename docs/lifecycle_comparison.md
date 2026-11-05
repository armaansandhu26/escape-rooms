# Fixed two workers versus a dynamic team

The paired runner is `scripts/compare_lifecycles.py`. It previews by default;
`--execute` makes live Azure requests using the ignored project `.env`.

## Default design

- Six-room version-2 exploration puzzles, portable torch, baseline objects.
- Seeds 42, 57, 91, with two repeats per seed and condition: 12 episodes total.
- **Fixed two:** root creates exactly two workers before its first wait, chooses
  their names and responsibilities, and coordinates them throughout the episode.
  No later spawning, interruption, or killing is allowed. Workers can finish
  objectives and resume with retained conversations through follow-up tasks.
- **Dynamic:** root chooses its initial count, with a minimum of one, and can
  spawn, pause, resume, or permanently kill workers throughout. There is no
  numeric worker cap. It is not forced to begin with exactly one or stop at two.
- GPT-6.1-sol for controller and every worker; 4,096 maximum output tokens;
  temperature omitted. Both inherit the same existing V6 prompts, private memory,
  collaboration channels, scheduler, and shared-escape rules.
- Each paired puzzle gets its generator-recommended horizon: 73 turns for seed
  42 and 71 for seeds 57 and 91. Both conditions in a pair receive the same limit.
- Each episode separately gets 1,200 API calls and 6,000,000 tokens. These are
  ceilings, not batch-wide limits. At default settings, the combined ceilings
  across 12 episodes are 14,400 calls and 72,000,000 tokens.
- Condition order alternates across repeats and seeds. Runs execute sequentially
  to reduce competition between episodes for provider capacity. Within-episode
  worker concurrency remains enabled.

This compares adaptive roster management against an initial two-worker baseline.
If dynamic chooses another team size, it does not isolate spawn timing at an
equal worker count. Record the chosen counts alongside performance. Repeated
model executions share a puzzle seed but are not deterministic replicates; two
repeats do not create two independent puzzles.

## Commands

From the project root, preview without model calls:

```bash
.venv/bin/python scripts/compare_lifecycles.py
```

Run the default batch:

```bash
.venv/bin/python -u scripts/compare_lifecycles.py \
  --execute --output runs/gpt61_sol_6room_matched
```

The runner writes `plan.json`, separate JSONL recordings, `comparison.md`, and
`comparison.json`. Completed attempts, including failures, are retained when
resuming the same plan. Partial recordings are preserved and must be moved aside
explicitly before retrying. Different settings require a different output folder.

Generate the comparison again without provider requests:

```bash
.venv/bin/python scripts/compare_lifecycles.py \
  --compare runs/gpt61_sol_6room_matched
```

For a first pair only, use a separate output folder:

```bash
.venv/bin/python -u scripts/compare_lifecycles.py \
  --execute --seeds 42 --repeats 1 --output runs/gpt61_sol_6room_pair
```

## Reading the report

Every terminal recording is replay-verified. Within each pair, the comparator
checks puzzle identity, engine settings, source version, model, lifecycle,
worker-count enforcement, turn limit, and API/token ceilings.

Success counts include errors and budget stops in their denominator; incomplete
and missing episodes are listed separately. Aggregate usage and duration means
include all terminal attempts, so failures that stop early can lower those means.
The paired-difference subsection uses only pairs where both conditions succeeded
and states that denominator explicitly. Negative dynamic-minus-fixed values mean
dynamic used fewer steps/actions/calls/tokens/seconds.

The machine-readable report also includes roster sizes, late spawns, kills,
actual mailbox-message counts, invalid actions, and wrong code attempts. Raw
logs retain messages and assignments for qualitative analysis. Dollar estimates
are not supplied without deployment pricing. The existing shared escape rule
marks all surviving workers escaped when one opens the exit, regardless of their
locations.

## Single-rollout enforcement

`rollout_llm.py --worker-lifecycle fixed_initial --initial-workers 2` constrains
the controller's actual setup to exactly two workers. A wait after one worker is
rejected, a third spawn is rejected, and further spawning is forbidden after the
first accepted wait. `--initial-workers` is valid only with fixed-initial V6
orchestration. Omitting it preserves the original model-selected fixed roster.
