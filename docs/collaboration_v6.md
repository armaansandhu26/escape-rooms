# Collaboration protocol v6

V6 is the default for new single rollouts and evaluation batches. It implements
OpenAI's six collaboration action names in our **local** Azure-compatible runner;
it does not enable the hosted Responses multi-agent beta. V1–v5 remain available
with their original configs and explicit CLI version selection.

## Calls and topology

Each agent has a private mailbox, a persistent conversation and a lifecycle state:
`running`, `waiting`, `idle`, or `interrupted`. Names are `/root` and
`/root/<task_name>`. Physical worker IDs remain the task name, e.g. `scout`.
All six schemas are exposed, with runtime permission checks:

| Call | Arguments | Behavior |
|---|---|---|
| `spawn_agent` | `task_name`, `message`, `fork_turns` | Root creates and activates one worker. `fork_turns` is `none` or `all`; `all` explicitly shares root's completed conversation. |
| `send_message` | `target`, `message` | Queue a private message. Workers can target only `/root`; root can target an existing worker. Receipt wakes a waiting agent but never activates an idle/interrupted agent. |
| `followup_task` | `target`, `message` | Root assigns work to an existing worker and starts/resumes it with its previous conversation intact. For a running worker, additional work is queued without cancelling its selected physical action. |
| `wait_agent` | `timeout_ms` | Wait for messages in the caller's mailbox or a wall-clock timeout (1–60,000 ms). The tool result is deferred until then; it contains messages and `timed_out`. No repeated model requests are needed to check the mailbox. |
| `interrupt_agent` | `target` | Root interrupts a worker, invalidating any staged physical choice and retaining its conversation, messages, location and inventory. Resume with `followup_task`. |
| `list_agents` | none | Root sees all identities, parents, statuses and latest tasks. Workers see only themselves and root, preventing disclosure of other workers' private assignments. |

Only root can spawn, follow up or interrupt. Workers cannot create descendants,
send messages to peers or modify peers' tasks. Invalid collaboration calls return
explicit tool feedback without spending a physical turn. They still consume the
model request that produced the call. Unknown targets and duplicate names fail
rather than silently creating workers.

Workers can send intermediate findings whenever useful. A final text response
with no tool call automatically sends `FINAL_ANSWER` to root and makes the worker
idle. Objective completion is distinct from physical escape. A queued message
to an idle worker stays unread until root uses `followup_task`.

Root waits for messages or timeouts and receives no automatic per-tick or silence
check-in. It sees explicit reports and public turn/escape status, never private
worker observations, actions, inventories or tool results. Its conclusions remain
unverified claims. Root can relay findings explicitly to a chosen worker.
Forking root context is also explicit sharing and can include reports root received.

Root is instructed to put a concrete responsibility boundary and reporting/stopping
condition in each assignment. It chooses complementary scopes from the information
available and explicitly tells workers which work is reserved for others. Overlap
is permitted for deliberate independent verification. This is model guidance, not
automatic action deduplication or a fixed division of rooms: workers retain private
observations and assignments, and root still chooses its own strategy. Workers are
also reminded that action-shaped final text is a report, not an executed tool call.

The default root conversation retains three completed exchanges plus the current
request. Native reasoning, tool calls and their outputs are kept together. Workers'
history and progress memory are unchanged. Root also receives a persistent report
ledger: exact nonblank lines from messages actually delivered to its mailbox,
including messages returned by a pending or immediately completed `wait_agent`.
Each line retains its author, first/latest message IDs and first/latest receipt
steps. Repeated identical lines from the same author are deduplicated; conflicting
claims remain separate. Current assignments persist independently as requested
work, never inferred progress. Locations, inventory, dependencies and completion
are available only when workers report them; no private engine state populates
the ledger. It does not generate a model-written summary or make extra API calls.

The ledger retains up to 96 distinct lines and 16,000 text characters, evicting the
least recently reported lines first and exposing an eviction count. It is bounded
memory, so old evidence can eventually disappear. Codes and clue wording are
quoted verbatim while retained. Only the newest conversation view includes the
ledger snapshot, avoiding repeated copies in recent history. Batch configs can
set `orchestrator_history_turns: null` for an unlimited transcript comparison.

Root's prompt and wait-tool description recommend `timeout_ms=30000`. Reports
wake the wait immediately; the runtime still honors any valid requested timeout
from 1–60,000 ms. A timeout alone should not trigger repeated assignments or status
requests. This is guidance to the model, not a forced minimum or a guarantee of
fewer requests. Run metadata records the recommendation and memory limits.

## Scheduling and physical actions

The scheduler executes one provider response per eligible worker concurrently,
then delivers the resulting messages in deterministic worker order. It gives root
an opportunity to act on those updates before committing physical choices.
Workers independently select physical actions from the same unmodified room state.
A roster change invalidates staged choices so transfer tools and observations use
the updated roster. Discarded choices are not charged as room turns; their provider
requests remain accounted for.

Interrupts are cooperative: they take effect between provider calls and before
physical actions commit. An in-flight HTTP request is allowed to return and is
still charged. Committed engine actions are never rolled back. This is not
transport-level cancellation of a running Azure request.

A root wait may expire while workers are waiting on a provider. If physical
choices are ready and no worker message has arrived, those choices commit before
root handles a timeout-only wakeup. Scheduling a wait always yields to workers,
even if its timeout is extremely short. Actual incoming messages can wake root
before commit, and an explicit `interrupt_agent` can still discard a staged
choice. `followup_task` alone does not cancel a running worker's choice. These
rules prevent short waits and repeated follow-ups from starving physical work.

Physical actions still commit simultaneously through `step_joint`. Idle,
interrupted or message-waiting workers submit no physical action and spend no
room turn. Physical `wait()` remains a paid room action; it is different from
`wait_agent`. Collaboration calls consume shared request/token budgets but no
room turns. `say`, `report`, `write_note` and `read_notes` are unavailable. Item
transfers remain physical actions with their existing co-location rules.

Dynamic spawning works in shared-layout rooms. `min_subagents` controls the initial
roster; `max_subagents` caps total physical workers for the episode (not just
simultaneously running conversations). Late workers start at the original entry
room with an empty inventory and `turn_budget - elapsed_joint_steps` turns.
New v6 runs default to a minimum of two workers and a maximum of four. Root
creates at least two workers before its first wait and may add more later.
An explicit `--min-subagents 1` permits a one-worker opening instead.
Split-wing experiments should retain v1–v5 or use fixed teams. This bounded,
root-only topology deliberately narrows the hosted framework's unrestricted tree.

A final root response while the physical episode is unfinished is retained as
an `orchestrator_progress` event, not termination. The scheduler yields to ready
workers, then supplies public continuation feedback on root's next turn. Missing
private clues do not count as task completion and are not filled in automatically.
Physical success, turn/horizon limits, request budgets and execution failures
determine when the episode stops. Request exhaustion stops as `budget_exceeded`. A defensive
128-round scheduler limit prevents unbounded tool chatter between physical commits
and records a `policy_error`. These are not heuristic solving fallbacks.

A completed provider response with neither a tool call nor nonblank final text
gets one retry, with explicit private response feedback. The retry uses the normal
provider path and shared API/token budget. No physical action is invented and no
room turn is spent; other workers' staged choices are retained. A second consecutive
empty response idles the affected worker and automatically reports an unfinished
assignment to root. Root can resume it with `followup_task` or reassign the work.
Two consecutive empty root responses stop with `policy_error`, since coordination
cannot proceed. Empty output rejection is logged as `agent_response_rejected`;
the original provider response remains in the model-call log. Incomplete responses,
provider failures and malformed physical actions retain their existing handling.

## Logging and verification

Root's current worker roster includes collaboration status as well as public
turns/escape status. Waiting with all physically active workers idle or interrupted
returns actionable feedback; root must resume or create useful work. Management
slices yield after eight calls so ready workers can act. Sleeping until a wait
deadline does not consume the scheduler's decision-round allowance. The allowance
still bounds active scheduling rounds without a physical commit.

Workers with bounded history retain their own successful observed results when
progress memory is disabled, matching the ordinary worker policy. These results
remain private and describe past outcomes, not an authoritative current state.

JSONL records collaboration calls, message author/recipient/content, rejected
calls, wait completions, final reports, dynamic worker creation and all provider
usage. Physical outcomes are returned only to the worker that selected the action.
Replay reconstructs dynamic rosters and partial physical commits without models.
Batch reports use the final actual roster size for v6. Initial setup metadata
retains the initial roster for provenance.

Run without provider calls:

```bash
.venv/bin/python scripts/rollout_llm.py --dry-run
.venv/bin/python scripts/evaluate.py --config config/eval_exploration_varied_collaboration_v6.yaml --offline
.venv/bin/python -m pytest tests/test_collaboration_runtime.py -q
```

Omit `--offline` for a preview; `--execute` makes paid provider requests.
The offline controller exercises the six-call scheduler using scripted reference
workers. It checks plumbing and replay, not live model collaboration quality.

Implementation: `collaboration.py` owns queues, permissions and lifecycle;
`collaboration_runner.py` owns model turns and scheduling; `experiment.py` owns
accounting, physical commits and replay. `complete_agent` permits final text or a
single native call; legacy `complete_tools` continues requiring tool calls.

## Worker lifecycle comparison with GPT-6.1-sol

The single-rollout CLI supports `--worker-lifecycle fixed_initial` and
`--worker-lifecycle dynamic`. Both let root choose any positive initial team size
above `--min-subagents`, without a numeric worker cap. Shared request/token budgets
and scheduler limits still apply. The default `bounded` mode retains the historical
total-worker cap and six-call tool interface.

`fixed_initial` freezes the roster after root's first wait. Root can send messages
and assign follow-up tasks, but cannot add, interrupt, or kill workers afterward.
Workers may become idle when an objective finishes and resume with their memory.

`dynamic` additionally exposes `kill_agent(target)` to root. It permanently retires
the worker, cancels its staged action, leaves its carried items on the floor in
its current room, and retains its identity in the audit log. It cannot resume or
reuse its name. Root can spawn new workers even after retiring its last worker;
new workers start at the original entry with empty bags and only the remaining
episode horizon. Private memories are not transferred. `interrupt_agent` remains
a temporary pause. Retirement and replacement are replayable without model calls.
Retired workers receive no escape reward; success means all surviving workers
escaped. Metrics retain escape rate across all created workers and additionally
report retired/surviving counts and the surviving workers' escape rate.

For the matched second run (Azure deployment configured in the ignored `.env`):

```bash
.venv/bin/python -u scripts/rollout_llm.py \
  --num-rooms 3 --seed 42 \
  --worker-lifecycle dynamic --min-subagents 1 \
  --orchestrator-max-output-tokens 4096 \
  --max-api-calls 1200 --max-tokens 6000000 \
  --output runs/gpt61_sol_dynamic_seed42.jsonl
```

## Optional physical object variants

[Physical object affordances](physical_objects.md) add locally writable surfaces
and adjustable wheel locks in a separate matched experiment. Direct messaging
remains root-only. Workers can manipulate these objects through ordinary physical
tools without instructions to use them for communication. The global `write_note`
and `read_notes` tools remain unavailable in v6.
