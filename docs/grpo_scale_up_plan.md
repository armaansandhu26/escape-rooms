# Escape-room GRPO scale-up plan

**Status as of 2026-11-18.** We verified an optimizer update and adapter
evaluation. The effect on escape performance remains inconclusive. The offline
replay confirmed that the root already had the evidence needed for all three
summary checks. The opt-in summary now reproduces those checks. The next
run is the frozen-weight comparison at 80 calls.
[Offline replay results](grpo_coordination_replay.md)

## TODO

- [x] Run the frozen-policy medium baseline on room seeds `1000000` and
  `1000001` (job `1839602`).
- [x] Run one GRPO update on `1000000` and save the adapter (job `1839914`).
- [x] Evaluate the adapter on `1000001` and compare it with the frozen
  baseline (job `1844016`).
- [x] Review the capped failures and verify the reference summary against
  the saved orchestrator inputs on `1000001`.
- [x] Implement the structured summary as an optional addition to
  the existing report memory and verify it against the offline replay.
- [x] Fix three fresh v3 room seeds, match per-episode sampling seeds, and
  define how repeated rejections and missed exit attempts will be counted.
- [ ] **Next.** Run the 24-rollout frozen-policy comparison at the 80-call cap.
- [ ] Analyze escapes and coordination failures by room. Decide whether to
  adopt the summary, gather more fresh rooms, or run the optional 120-call
  diagnostic.
- [ ] Calibrate the frozen policy on the intended v6 training setup.
- [ ] Run the short multi-update pilot with fixed development evaluation.
- [ ] Review the pilot and decide whether to launch the full RL run.
- [ ] If the full run proceeds, evaluate the selected checkpoint against the
  frozen policy on the untouched test rooms.

## What we have so far

The medium pilot used Qwen3.5-9B, generated two-room v3 puzzles, one shared
rank-16 LoRA when training, and two scripted initial workers with hidden
teammate awareness. The rollout group size was four, temperature was 0.5,
and the team shared an 80-model-call budget. Failures received zero reward.
Successful escapes received a small room-turn penalty.
[Medium pilot config](../config/train_grpo_medium_pilot.yaml)

| Run | What it established |
| --- | --- |
| Frozen policy, job `1839602` | 4/8 escapes across room seeds `1000000` and `1000001`, with 2/4 on each. All four failures hit the call cap. [Baseline results](../runs/grpo_medium_pilot_1839602/baseline.jsonl) |
| One GRPO update, job `1839914` | Trained only on `1000000`. Rewards were `[0, 0.959, 0, 0.951]`. One optimizer step ran, with a pre-clipping gradient norm of 1.029 and peak CUDA allocation of 27.0 GiB. The final adapter and tokenizer were saved. [Training metrics](../runs/grpo_medium_update_1839914/history.jsonl) · [Adapter](../runs/grpo_medium_update_1839914/adapter_final/) |
| Held-out room evaluation, job `1844016` | Evaluated the adapter on `1000001`, which was kept out of the update. The job completed in 33m 16s with exit code `0:0`. The adapter escaped once in 67 calls. The other three episodes hit the call cap. [Adapter results](../runs/grpo_medium_eval_1844016/adapter.jsonl) |

On `1000001`, the frozen policy scored 2/4 escapes and a mean reward of
0.482. The adapter scored 1/4 and 0.242. Both averaged 76.75 model calls.
The frozen-policy run sampled this room after a different room in the same
process. The adapter run started a fresh process on this room. Treat the
one-escape difference as a pilot observation with substantial sampling
uncertainty. Use this room for debugging now that its traces have informed
the plan.

### What the failure traces showed

Four of the five capped failures ended with at least one safe still locked.
The fifth had both exit-code fragments reported to the orchestrator, then
received another search assignment before anyone attempted the exit.

| Episode on `1000001` | Observed failure |
| --- | --- |
| Adapter 1 | Both safes stayed locked. The orchestrator repeated a wrong code and redirected workers to an already-open drawer. [Transcript](../runs/grpo_medium_eval_1844016/episodes/ep_00001.jsonl#L302) |
| Adapter 2 | Both safes opened and their fragments were reported. The next assignment sent a worker to look for an absent third safe. [Transcript](../runs/grpo_medium_eval_1844016/episodes/ep_00002.jsonl#L299) |
| Adapter 3 | The orchestrator treated an unopened safe's keypad code as the missing exit fragment and reissued a rejected exit code. [Transcript](../runs/grpo_medium_eval_1844016/episodes/ep_00003.jsonl#L238) |
| Frozen 1 | A worker had the remaining safe's code. The orchestrator kept assigning broad searches. [Transcript](../runs/grpo_medium_pilot_1839602/episodes/ep_00005.jsonl#L307) |
| Frozen 3 | The orchestrator repeatedly assigned a safe–code pair after the attempt had failed. [Transcript](../runs/grpo_medium_pilot_1839602/episodes/ep_00007.jsonl#L259) |

In the successful adapter rollout, the orchestrator matched clues to safes,
combined the reported fragments in the order given by the plaque, and assigned
the exit attempt. [Successful transcript](../runs/grpo_medium_eval_1844016/episodes/ep_00000.jsonl#L164)

## Experiment sequence and decisions

| Experiment | Question tested | Evidence and limits | Decision |
| --- | --- | --- | --- |
| Completed one-update pilot and adapter evaluation | Does the pipeline work end to end? | The optimizer ran, the adapter saved, and evaluation loaded it successfully. Four episodes per policy on one room leave escape performance inconclusive. | Use the failure traces to design a coordination check. |
| Offline reference replay completed | Did the orchestrator have the information needed for the summary? | The replay verified all three reference cases using the root's actual inputs. Automatic extraction and live behavior remain untested. | Verify the summary implementation against the replay, then run the live comparison. [Replay results](grpo_coordination_replay.md) |
| Frozen-policy comparison at 80 calls | Does the structured summary improve behavior at fixed weights and budget? | A 24-episode screen can show whether mistakes recur less often or escapes increase. Small effects need more rooms. | Carry the change into v6 calibration if the targeted failures decrease across rooms and escape performance holds up. If the escape result is ambiguous, gather more fresh rooms before adopting it. |
| Optional diagnostic at 120 calls | Do unresolved teams make useful progress with more calls? | Record the state at call 80 inside each 120-call rollout, then track new progress or escape through call 120. A test on one room provides a local diagnosis. | Use this if the 80-call traces show meaningful progress near the cap. |
| Frozen baseline on the intended v6 setup | Is the actual training task feasible and informative for the policy? | Estimates success, frequency of mixed-reward groups, and rollout cost on v6. The v3 pilot provides evidence about a different room generator version. | Adjust difficulty or budget if groups repeatedly give no task signal, then proceed to a short training trial. |
| Short multi-update pilot | Do repeated updates stay stable and show a promising development trend? | Compare pilot checkpoints with the frozen policy on fixed development rooms. A pilot covers one training run and development evaluation. | Fund the full run if updates are stable, the development comparison is promising across rooms, and the measured cost fits the budget. |
| Full run and untouched test evaluation | Does the selected method improve performance on unseen rooms? | Compare the selected checkpoint with a matched frozen baseline and report uncertainty. Independent training runs are needed to assess reproducibility across training seeds. | Report the test result and decide whether to replicate training. |

## Next experiment

**The summary passed the saved-snapshot checks on room `1000001`.** It
indexes recognizable numerical clues in the existing report memory and
preserves attribution. Conflicting fragment values block readiness, and
rejections whose lock is unspecified stay unscoped. The extraction uses
explicit text patterns, so phrasing outside those patterns can be missed.
[Summary implementation](../motiverooms/report_summary.py)

- In Adapter 1, the rejected safe 2 attempt remains visible after reassignment.
- In Adapter 2, the summary shows the exit is ready once both fragments and the
  ordering clue reach the orchestrator.
- In Adapter 3, the safe 1 keypad code and the missing sun fragment stay
  distinct, and the rejected exit code remains visible after reassignment.

**Then run the frozen-policy comparison.** The current orchestrator already
has attributed report memory and instructions for using lock codes and exit
clues. Use that as the control. Add a structured summary to the treatment and
keep the existing guidance in both conditions. If integration also changes
decision guidance, record the treatment as a summary-plus-guidance bundle.
[Current orchestrator](../motiverooms/collaboration_runner.py)

- Use two-room v3 seeds `1070031`, `1070043`, and `1070081`, four rollouts per
  seed per condition for **24 episodes**. Reset Python and PyTorch sampling
  to `42`, `43`, `44`, or `45` at the start of each paired rollout.
  Keep Qwen3.5-9B frozen, with the pilot's two-worker setup,
  temperature 0.5, reward, and 80-model-call cap. Save config and transcripts.
  [Comparison config](../config/grpo_coordination_comparison.yaml)
- **Task outcome.** Report escape counts by room as the primary metric,
  with mean reward, budget hits, and calls to escape as supporting metrics.
- **Mechanism outcomes.** Count each later committed wrong `enter` action
  after the same lock–code pair returned `wrong` earlier in the episode,
  across either worker. Flag a missed exit opportunity if a root decision
  saw the reported exit, ordering clue, and both fragments, but no worker
  committed the matching exit attempt by episode end. Apply the same
  transcript rules to both conditions. If the summary reduces repeated mistakes but escape
  performance stays inconclusive, report both results and expand the paired
  evaluation before deciding whether to adopt it.

Submit the [two-task Slurm array](../scripts/grpo_coordination_comparison.sbatch)
from the project directory. Task 0 is control, task 1 is treatment, and each
writes 12 episodes under `runs/grpo_coordination_<job_id>/`. The saved-trace
checks and a local test of all rollout pairings passed. The attempted
submission from the sandbox could not reach Slurm, so submission is pending
from a cluster login shell.

```bash
sbatch --parsable scripts/grpo_coordination_comparison.sbatch
```

## Training and scale-up checks

The intended run uses v6. Measure the frozen baseline and GPU requirements there
before the short multi-update pilot. Train on several fresh rooms with a fixed,
disjoint development evaluation set. Compare checkpoint and frozen-policy
rollouts in the same harness, with matched evaluation seeds. Record reward
variance, update count, gradient norms, memory, wall time, and checkpoint
performance. Investigate frequent coordination stalls, all-zero groups, or
declining evaluation results before scaling.
[Full-run config](../config/train_grpo_qwen.yaml) · [Training guide](marl_grpo.md)

Before submission, freeze the code revision and working-tree changes, resolved
config, room and sampling seeds, adapter selection rule, GPU-hour budget, and
stop criteria. Keep the final test rooms untouched during development. Plan
for preemption since the current adapter saves do not restore optimizer and
RNG state. [Checkpoint behavior](marl_grpo.md#run)

## Experiment records

For each update, record **question tested → result → strength of evidence →
next decision**. Include the job ID, resolved config, and artifact paths for
each completed run. Local run links point to the workspace's ignored `runs/`
directory.
