# Recent-run review — November 1, 2026

Reviewed recent live JSONL trajectories and the v6 scheduler, worker memory,
tool dispatch, outcome accounting and replay paths. Existing working-tree changes
were preserved. No live provider requests were made during this review.

## Findings and changes

- `episode_0a1384bda1c042f88754a4d777d6918c.jsonl` ended with a
  `RuntimeError` after three joint ticks and four physical actions. Root repeatedly
  summarized missing evidence, reassigned narrow completed tasks and waited with
  everyone idle. The scheduler counted half-second sleeps toward its 128-round
  limit. Sleep-only iterations no longer spend that allowance; root receives
  explicit feedback when no active worker can produce a report. Worker lifecycle
  status is now in each root view. Root management slices yield after eight calls
  to prevent starving physical work. Strategy guidance tells root to revise
  exhausted search scopes rather than repeatedly requesting blocker reports.
- `episode_b945c8da084049fabdb13baad2fa086f.jsonl` stopped after scout_a
  returned completed output containing an empty text message. The existing
  working-tree implementation already retries empty responses and reports repeated
  worker failures without discarding a peer's staged action. Those regression
  tests pass; this review did not replace that recovery logic.
- `episode_deb30bfacb934eff98515c6ef621d848.jsonl` derived the correct exit
  code but attempted the exit from another room, then repeated unrelated actions.
  `episode_f36162a97f174eacaa69bda9be58b316.jsonl` repeatedly tried unsupported
  code combinations. These are model decision failures; the engine correctly
  rejects them. V6's early-return prompt previously omitted progress discipline.
  Its prompt now explicitly addresses repeated failures, exact locations and
  evidence for code digits. Separately, v6 bypassed retained own observations when
  progress memory was disabled; that implementation gap is fixed.
- Earlier runs ending in `orchestrator_complete` without escape are covered by
  the existing completion guard and its passing regression tests. The interrupted
  `episode_eb04e8e1ee7744a191b8c0c72b161cb6.jsonl` has no terminal event;
  its termination cause cannot be established from that recording.

## Validation

- Full suite: **395 passed**, including four new regression tests for long waits,
  management fairness, idle-worker wait recovery and retained private observations.
- End-to-end native-call control: **PASS**, 37 physical ticks, 85 scripted requests,
  all six collaboration operations, ownership rejection, identical replay.
  Artifacts: `runs/run_review_validation_2026_11_01/`.
- Offline v6 evaluation: **3/3 successful** across seeds 42, 57 and 91.
- Offline physical-object evaluation: **9/9 successful** across baseline,
  writing and writing-plus-dials conditions for the same seeds.
- `git diff --check`: clean.

The tested puzzle transitions, ownership rules and replay are consistent. Offline
reference success establishes solvability and implementation behavior, not live
model reliability. Prompt changes reduce known failure incentives but cannot
guarantee sensible assignments or correct deduction; that requires a fresh live
evaluation. Existing limits still stop unproductive active coordination.
