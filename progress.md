# Escape-Room GRPO Experiment Summary

Last updated: 2026-12-02 17:30 EST

This note summarizes the recent no-long-run diagnostic sequence for puzzle-board GRPO.

## Experiments Run

| Job / Run | What It Tested | Outcome | Spawned Workers | Key Takeaway |
|---|---|---|---|---|
| `2005527` | 4-room puzzle-board eval, 160 calls, genfix | 0/1 success, `budget_exceeded` | (5) `0/8/8/8/8` | 4-room remains too hard |
| `2005788` | 3-room eval probe, 6 episodes, frozen step-5 adapter | 1/6 success, mean success reward about `0.914`; 1 `policy_error` | success: (2) `0/25`; error: (3) `0/18/23` | 3-room can produce escapes, but one rollout hit a dynamic-spawn `KeyError` infrastructure failure |
| `2007839` / r1 | 3-room GRPO diagnostic, 8 rollouts | 1 success, training reward `0.933`; 2 `policy_error`; optimizer stepped | success: (2) `0/8`; errors: (4) `0/9/9/12`, (2) `0/8` | Learning signal exists, but the optimizer step included two crashed rollouts, so the update should not be trusted |
| `2012100` / r2 | Same diagnostic after rejection guard | 2 successes, rewards `0.936` and `0.942`; 1 `policy_error`; rejected before optimization | successes: (3) `0/8/8`, (3) `0/8/15`; error: (3) `0/10/38` | Guard worked; one dynamic-spawn `KeyError` still blocked the training step |
| `2024588` / r3 | Same diagnostic after spawn-sync/error logging fixes | Running | In progress | Next gate |

## Current Jobs

| Job | Purpose | Status |
|---|---|---|
| `2024588` | r3 one-step GRPO diagnostic, 8 rollouts | Running |
| `2024821` | gated continuation to total 5 GRPO steps | Pending, `Dependency` on r3 |

The continuation job is gated. It will only train if r3 has matching source hashes, 8 clean rollouts, task signal, optimizer step, nonzero finite gradient, and `checkpoint_step_1.pt`.

## Most Important Evidence

### 4-room eval: no escape

- Run dir: [`puzzle_board_call160_step5_genfix_v2_2000102`](runs/puzzle_board_call160_step5_genfix_v2_2000102/)
- Trajectory: [`rollout_000.jsonl`](runs/puzzle_board_call160_step5_genfix_v2_2000102/episodes/eval/round_000_step_00000/room_2000102/rollout_000.jsonl)
- Result: `budget_exceeded`, 160 model calls, no escape.

### 3-room probe: one real escape

- Run dir: [`puzzle_board_3room_probe_160_step5_genfix`](runs/puzzle_board_3room_probe_160_step5_genfix/)
- Successful trajectory: [`room_2000101/rollout_001.jsonl`](runs/puzzle_board_3room_probe_160_step5_genfix/episodes/eval/round_000_step_00000/room_2000101/rollout_001.jsonl)
- Policy-error trajectory: [`room_2000102/rollout_000.jsonl`](runs/puzzle_board_3room_probe_160_step5_genfix/episodes/eval/round_000_step_00000/room_2000102/rollout_000.jsonl)

Summary:

- 6 eval episodes total.
- 1 success.
- 1 `policy_error` / `KeyError`.
- Several non-crashing failures still made real puzzle progress: agents explored rooms, opened safes, collected clues, and got close to the final exit. They failed near the end because they either coordinated poorly, repeated unhelpful actions/messages, or assembled the final exit code in the wrong order.

### r1 GRPO diagnostic: reward signal, but update not trustworthy

- Run dir: [`grpo_3room_group8_signal_160_genfix`](runs/grpo_3room_group8_signal_160_genfix/)
- History: [`history.jsonl`](runs/grpo_3room_group8_signal_160_genfix/history.jsonl)
- Example success trajectory: [`rollout_004.jsonl`](runs/grpo_3room_group8_signal_160_genfix/episodes/train/step_00001/rollout_004.jsonl)
- Policy-error trajectories:
  - [`rollout_005.jsonl`](runs/grpo_3room_group8_signal_160_genfix/episodes/train/step_00001/rollout_005.jsonl)
  - [`rollout_007.jsonl`](runs/grpo_3room_group8_signal_160_genfix/episodes/train/step_00001/rollout_007.jsonl)

Metrics:

- Rewards: `[0, 0, 0, 0, 0.933, 0, 0, 0]`
- `reward_std`: about `0.309`
- `task_signal`: `true`
- `optimizer_step`: `true`
- `grad_norm`: about `0.179`
- Exit: failed after writing history, due to rollout errors.
- No checkpoint saved.

### r2 GRPO diagnostic: guard worked, runner still failed

- Run dir: [`grpo_3room_group8_signal_160_genfix_r2`](runs/grpo_3room_group8_signal_160_genfix_r2/)
- Slurm log: [`grpo_3room_group8_signal_2012100.log`](runs/grpo_3room_group8_signal_2012100.log)
- Policy-error trajectory: [`rollout_005.jsonl`](runs/grpo_3room_group8_signal_160_genfix_r2/episodes/train/step_00001/rollout_005.jsonl)
- Successful trajectories:
  - [`rollout_001.jsonl`](runs/grpo_3room_group8_signal_160_genfix_r2/episodes/train/step_00001/rollout_001.jsonl)
  - [`rollout_002.jsonl`](runs/grpo_3room_group8_signal_160_genfix_r2/episodes/train/step_00001/rollout_002.jsonl)

Rollout outcomes:

| Rollout | Reward | Reason |
|---|---:|---|
| 0 | 0 | `budget_exceeded` |
| 1 | 0.936 | `success` |
| 2 | 0.942 | `success` |
| 3 | 0 | `max_steps` |
| 4 | 0 | `budget_exceeded` |
| 5 | 0 | `policy_error` / `KeyError` |
| 6 | 0 | `budget_exceeded` |
| 7 | 0 | `budget_exceeded` |

The group was rejected before optimization:

```text
Training group rejected before optimization: 1 errored rollout(s)
```

- Strong task signal: 2 successes in one group.
- Guard worked correctly: no poisoned optimizer step.
- Remaining blocker: dynamic-spawn runner reliability.
