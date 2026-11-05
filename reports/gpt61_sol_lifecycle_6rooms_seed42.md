# Six-room worker lifecycle comparison — GPT-6.1-sol, seed 42

## Validation and setup

Recordings:

- `runs/gpt61_sol_fixed_initial_6rooms_seed42.jsonl`
- `runs/gpt61_sol_dynamic_6rooms_seed42.jsonl`

Both completed with `success`. Deterministic offline replay reproduced the
logged transitions and all computed metrics for each recording. No API calls
were made for this analysis.

Both recordings used the same code-source digest, identical room definitions
after excluding roster-dependent wings/start locations, GPT-6.1-sol for every
model call, seed 42, six rooms, the portable torch, a 73-turn / 73-step allowance,
minimum one worker, 4,096 maximum output tokens, and shared ceilings of 1,200 API
requests and 6 million tokens. Actual initial controller inputs exposed no
numeric worker cap. The CLI's recorded `max_subagents: 4` is an unused legacy
bounded-mode option in these two conditions.

## Results

| Metric | Fixed initial | Dynamic |
| --- | ---: | ---: |
| Outcome | Success | Success |
| Initial workers | 1 | 1 |
| Final / peak workers | 1 | 2 |
| Late spawns | 0 | 1 |
| Kills / interrupts | 0 / 0 | 0 / 0 |
| Joint steps | 52 | 29 |
| Total physical actions | 52 | 46 |
| Moves | 18 | 13 |
| Inspections | 23 | 21 |
| Item transfers | 0 | 1 |
| Invalid actions / wrong codes | 0 / 0 | 0 / 0 |
| Worker intermediate messages to root | 2 | 14 |
| Root provider calls | 10 | 46 |
| Worker provider calls | 54 | 63 |
| Total provider calls | 64 | 109 |
| Root tokens | 25,899 | 185,825 |
| Worker tokens | 484,571 | 423,119 |
| Total input tokens | 508,515 | 603,063 |
| Total output tokens | 1,955 | 5,881 |
| Total tokens | 510,470 | 608,944 |
| Episode elapsed time including setup | 188.67 s | 291.08 s |

Relative to fixed initial, dynamic used 44.2% fewer joint steps and 11.5% fewer
physical actions, but 70.3% more provider requests, 19.3% more tokens, and 54.3%
more elapsed time. Prices were not configured, so dollar costs are unknown.

## Fixed-initial behavior

Root again chose a sole worker, `solver`, and assigned all six rooms. Most of
root's activity was waiting: one spawn, seven waits, and two messages. The worker
solved every dependency and correctly entered `973209943139` at step 52.

The trajectory shows avoidable navigation and searches. After reading the safe
fragment at step 37, it traveled from Storage through Archive, back through
Storage/Lounge to Office, and repeated `inspect(bookshelf_11)` and
`inspect(noticeboard)` at steps 42 and 43. Both had already been searched empty
at steps 1 and 2. It subsequently traveled back through rooms 2–4 to Study,
illuminated the painting at step 48, and read the missing star fragment at step
49. This is consistent with weak persistent location/task memory; the recording
does not establish the model's internal cause.

At management step 47, the worker explicitly asked root whether it retained an
earlier UV-target clue. Root said it did not retain that information. After the
worker found the star, it mentioned moving to room 6 to confirm the exit; root
then incorrectly asserted that `final_exit` was in room 6. The true exit is in
room 1. The worker still navigated to room 1 and entered the correct code, so
the location claim produced no invalid tool call.

## Dynamic behavior and collaboration

After two completed steps, `explorer` reported that Office connects to Lounge
and Laboratory and that the display case needs a brass token. Root created
`lab_solver`; the second worker's first physical action was at step 3.

Root split the ring into complementary branches:

- `explorer`: Lounge, Storage, then Archive, and the final exit.
- `lab_solver`: Laboratory, Study, and eventually the Office display case.

The controller adapted responsibilities to item ownership. When `lab_solver`
found the brass token, root transferred responsibility for opening the display
case to that worker, explicitly avoiding a token handoff. This was a useful
dependency-aware revision rather than a rigid room assignment.

Cross-branch information was essential: `explorer` found the battery-locker code
in Lounge and root relayed it to `lab_solver`; `lab_solver` found the document-safe
code in Study and root relayed it to `explorer`. Each worker used the peer's
reported code successfully. Root also assembled the six final fragments.

The remaining physical dependency was the torch. `explorer` held the unpowered
torch, while `lab_solver` held the batteries and owned the painting task. Root
arranged a meeting in Office. The torch transfer succeeded at step 23, assembly
at step 24, UV illumination at step 27, and the star reading at step 28. At step
29, `explorer` entered the final code while `lab_solver` moved toward the exit.

There were 17 joint steps with two physical actions and 12 with one. In particular,
steps 19–23 were explorer-only work while lab_solver waited for the torch, and
steps 24–28 were lab_solver-only work while explorer waited for the final clue.
The torch handoff and painting branch formed a serial tail after the initial
parallel exploration.

## Coordination overhead and tool confusion

Root's 46 calls comprised two spawns, 15 waits, 23 messages, and six follow-up
assignments. Worker calls comprised 46 physical actions, 14 intermediate messages,
and three collaboration waits. No collaboration call was rejected.

Both workers expressed uncertainty about `give(item_id)`, mistakenly considering
whether their physical partner was root. Root initially suggested `give_to` and
a drop fallback, neither of which was available in the workers' actual tool set.
It subsequently clarified that it had no physical inventory and that the partner
was the other worker. The workers then used `give(unpowered_torch)` successfully.
These exchanges added provider work despite zero invalid physical actions.

Worker tokens actually decreased by 61,452 in dynamic. Root tokens increased by
159,926, producing the net increase of 98,474. Root's summed provider latency rose
from 32.73 s to 160.92 s; workers' summed latency rose from 155.64 s to 172.44 s.
Some worker calls overlap, so these sums must not be interpreted as wall time.

## Interpretation

For this seed, dynamic collaboration improved both physical completion steps and
aggregate physical work. It shortened the route through the puzzle and reduced
worker tokens, but substantially more management activity made the full episode
slower and more token-intensive overall.

Compared with the earlier three-room pair, the dynamic step reduction grew from
26.9% to 44.2%, the action change improved from +19.2% to -11.5%, and the token
overhead decreased from +65.8% to +19.3%. These are observations from one seed at
each size, not evidence of a general scaling law.

Neither dynamic run exercised permanent killing or interruption. Both fixed
conditions chose one worker and both dynamic conditions expanded to two. Thus
these runs do not isolate adaptive timing from the benefit of a larger team. A
fixed two-worker condition and repeated matched seeds would address that gap.

The engine's `shared_escape: together` rule automatically marks all nonretired
workers escaped when one opens the final exit; co-location is not required.
In the dynamic six-room recording, lab_solver was still in Laboratory room 6
at success, while explorer opened the exit in Office room 1. The result therefore
demonstrates shared puzzle completion, not successful evacuation of every worker
through the exit. Return-to-Office instructions were stronger than engine rules.

Legacy `messages_sent`, `reports_sent`, and `useful_shares` metrics omit native
mailbox collaboration. Their zeros do not indicate absence of cooperation.
Message totals above are counted from actual collaboration events. Raw rewards
are also sensitive to shared reward aggregation and roster size and should not
be used alone to compare efficiency across these conditions.
