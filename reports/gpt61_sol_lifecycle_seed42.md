# GPT-6.1-sol worker lifecycle comparison — seed 42

Compared recordings:

- `runs/gpt61_sol_fixed_initial_seed42.jsonl`
- `runs/gpt61_sol_dynamic_seed42.jsonl`

Both recordings completed successfully and passed deterministic offline replay
using `motiverooms.experiment.replay`. This analysis made no provider requests.

## Matched setup

Both used GPT-6.1-sol for every provider request, the same three-room version-2
portable-torch puzzle, seed 42, 43 room turns, a 43-step horizon, minimum one
worker, and shared caps of 1,200 provider requests and 6,000,000 tokens. Both used
4,096 maximum output tokens, omitted temperature, retained three recent native
exchanges, and used private worker observations and root-mediated communication.
The room definitions match after excluding roster-dependent wings/start locations.

There was no numeric worker cap in either controller's actual input. The first
recording's older top-level metadata says `max_subagents: 4`, but the recorded
controller input says `max_subagents: null`; the CLI's cap applied only to the
legacy bounded mode. The fixed-initial condition prohibits later roster changes;
the dynamic condition adds late spawning and permanent retirement.

## Observed results

| Metric | Fixed initial | Dynamic |
| --- | ---: | ---: |
| Outcome | Success | Success |
| Initial workers | 1 | 1 |
| Final / peak workers | 1 | 2 |
| Late spawns | 0 | 1 |
| Kills / interrupts | 0 / 0 | 0 / 0 |
| Joint environment steps | 26 | 19 |
| Total physical actions | 26 | 31 |
| Invalid actions / wrong codes | 0 / 0 | 0 / 0 |
| Physical item transfers | 0 | 2 |
| Worker-to-root intermediate messages | 1 | 7 |
| Orchestrator provider requests | 4 | 21 |
| Worker provider requests | 27 | 40 |
| Total provider requests | 31 | 61 |
| Input tokens | 190,942 | 314,951 |
| Output tokens | 868 | 3,005 |
| Total tokens | 191,810 | 317,956 |
| Recorded episode time, including setup | 73.82 s | 153.15 s |

Dynamic reduced environment steps by 26.9%, increased physical actions by 19.2%,
increased provider requests by 96.8%, increased tokens by 65.8%, and increased
wall time by 107.5%. No deployment prices were supplied, so the logs cannot
establish dollar costs.

## What happened

The fixed-initial controller assigned every room to `solver`, then waited. Its
four model requests were one spawn and three mailbox waits. The worker opened
the Office safe, collected the brass token, explored the Lounge, obtained the
torch components in Storage, read the star and moon inscriptions, and entered
`061563` at the exit. It solved the complete puzzle without item handoffs or
additional controller instructions after the initial task.

The dynamic controller also opened with `solver`. After five completed physical
steps, the worker reported the Office result and open routes to the Lounge and
Storage. Root then created `storage` (the worker-spawn event records step 5;
the surrounding management calls are labeled step 6). Root reserved Storage for
the new worker and the Lounge/final exit for the original worker.

The Storage worker found batteries but needed the original worker's brass token
to open the display case. Root arranged a meeting in the Lounge. The batteries
were transferred at step 13 and the token at step 14. The workers then operated
the painting and display case in parallel at step 16 and read their respective
moon and star inscriptions at step 17. Root combined the reported fragments into
the final code, assigned the original worker to enter it, and both workers
escaped at step 19.

This is observable cooperation: one worker delivered a prerequisite item for
the other's puzzle branch, received an item for its own branch, and sent a clue
that root relayed to the exit operator. There were no rejected collaboration
calls, incorrect physical actions, interrupts, or kills.

## Why fewer steps did not mean less time or work

Parallel actions shortened the physical critical path. Across both workers,
dynamic performed five more physical actions: two extra moves, two transfers,
and an extra search of the empty doormat. Parallelism therefore improved joint
step count while increasing aggregate physical work.

Management also expanded: root made 21 requests instead of four, including two
spawns, eight waits, six messages, and five follow-up assignments. Several
instructions restated responsibility boundaries or handoff information. Root's
total tokens rose from 8,754 to 77,031; worker tokens rose from 183,056 to
240,925. The additional management calls and worker communication consumed enough
time to outweigh the reduction in physical steps for these executions.

The sum of individual provider latencies was 73.66 s versus 185.38 s. This sum
is not elapsed time: concurrent worker requests overlap. Use recorded episode
elapsed time for user-facing speed comparisons.

## Interpretation and measurement limits

The dynamic condition showed a successful change from one worker to two after
receiving information. It demonstrated complementary exploration, item handoffs,
and root-mediated clue integration. It did not demonstrate worker retirement or
replacement, because root never called `kill_agent` or `interrupt_agent`.

This single paired seed is descriptive evidence. It cannot establish a general
success-rate advantage or that dynamic spawning beats a team of two chosen at
the beginning. The realized team sizes differ, so the effect of adaptive timing
is confounded with the effect of having an additional worker. Repeated matched
seeds, plus an initial-two-worker comparison, would distinguish these effects.

The existing `messages_sent`, `reports_sent`, and `useful_shares` metrics do not
count mailbox communication in this protocol and show zero despite actual
collaboration. The message counts above come directly from `collaboration_call`
events; physical handoffs come from successful `give` actions. Do not interpret
the zero legacy sharing metrics as absence of cooperation.

Rewards also depend on team size and shared-reward accounting; compare success,
steps, total work, token use, and elapsed time rather than raw summed rewards.

The supported finding is: on this puzzle, dynamic spawning reduced physical
completion steps but increased aggregate work, model usage, and elapsed time.
