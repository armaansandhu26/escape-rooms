# Orchestrator summary replay on seed 1000001

**Result.** All three failure cases had enough orchestrator-visible evidence
to represent the relevant blocker or next action in a compact summary. The
evidence was already present in the current report memory at the selected
decisions. This supports testing how the evidence is presented to the
orchestrator.

## Method

Read the saved root decision inputs from adapter job `1844016`, filtering to
`orchestrator_decision` records with phase `collaboration`. Read each
`input.report_memory.entries` snapshot as it appeared at that decision.
Use the recorded root output to identify the assignment that followed.
The summary examples below are manual annotations of the recorded inputs.
Their source messages were checked against the root's snapshot at each
cutoff. Private worker observations and final environment state were excluded
from the summary inputs.

The four episodes contained 111 root decision snapshots. All four recorded
zero evicted report lines. The largest per-episode report memory contained
31 entries.

## Replay results

| Check | Reference summary at the cutoff | Recorded behavior |
| --- | --- | --- |
| Adapter 1 at root step 15 | **Reported rejection:** `safe_2` with `9239`, from worker 1, `message_9`. The same report was visible at step 12 and remained visible at step 25. | At step 15 the root reassigned the same safe–code pair. [Root input and assignment](../runs/grpo_medium_eval_1844016/episodes/ep_00001.jsonl#L182) |
| Adapter 2 at root step 19, before the moon fragment | **Exit pending:** worker 2 reported `fragment_1` as `sun: 29` in `message_17`. The plaque gives sun then moon. The moon fragment is still missing from the root's reports. | This checkpoint gives a control for premature readiness. [Root input](../runs/grpo_medium_eval_1844016/episodes/ep_00002.jsonl#L273) |
| Adapter 2 at root step 21 | **Exit ready to attempt:** `final_exit` was reported locked in room 1 in `message_8`. Combine `sun: 29` from `message_17` with `moon: 38` from worker 1's `message_19`, using the reported plaque order. The derived candidate is `2938`. | Both fragments were visible before the root assigned another search that named `safe_3`. [Root input and assignment](../runs/grpo_medium_eval_1844016/episodes/ep_00002.jsonl#L295) |
| Adapter 3 at root steps 23 and 27 | **Exit pending:** `9239` is printed on the crest-1 clue card (`message_6`). `moon: 38` is an exit fragment from safe 2 (`message_9`). The sun fragment is still missing. By step 27, `message_13` and `message_15` report rejected exit codes, including `923938`. | The root used the clue-card code as the missing fragment and reissued `923938` after the rejection was reported. [Initial assignment](../runs/grpo_medium_eval_1844016/episodes/ep_00003.jsonl#L229) · [Repeated assignment](../runs/grpo_medium_eval_1844016/episodes/ep_00003.jsonl#L297) |
| Successful adapter rollout, steps 15–16 | **Readiness control:** after the first fragment the exit stays pending. After the second fragment, the clue order supports the same `2938` candidate. | The root assigned the exit attempt, and the team escaped in 67 calls. [Before the second fragment](../runs/grpo_medium_eval_1844016/episodes/ep_00000.jsonl#L187) · [Exit assignment](../runs/grpo_medium_eval_1844016/episodes/ep_00000.jsonl#L217) |

## Decision

Proceed with a live summary prototype and keep standard report memory as the
control. Preserve worker attribution and distinguish a reported outcome
from a candidate inferred by combining clues. Keep the summary small and
attach it to the root's input within the existing call budget. Check that
the implementation reproduces these annotations before measuring behavior
on fresh rooms.

This replay establishes that the inputs support the proposed summary.
Automatic extraction, adoption by the policy, and changes in escape rates
still need to be measured. No GPU rollouts were run for this check.
[Live comparison protocol](grpo_scale_up_plan.md#next-experiment)
