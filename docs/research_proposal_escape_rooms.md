# Cooperative vs. Competitive Training: What Carries Over When Incentives Flip?

## 1. Motivation

**Main question:** If we train agents to cooperate, do they keep helping when
their rewards or partners change?

We want to test four possibilities:

- **Cooperation carries over:** agents keep helping under individual rewards.
- **Cooperation creates vulnerability:** a partner takes advantage of their
  willingness to share or trust information.
- **Competition carries over:** agents keep withholding or misleading under
  later team rewards.
- **Communication finds another route:** agents use ordinary room tools to pass
  information when messaging is unavailable or helping is discouraged.

**Why escape rooms?** Agents can hold different clues and items. We can track who
knew a code, who shared it, and whether that information helped someone escape.

## 2. Environment prototyping

**Goal:** Test puzzles, team setups, and communication controls before RL training.

### A. Core environment

| Part | Setup |
| --- | --- |
| World | Three- and six-room puzzles with clues, locks, keys, and tools |
| Private information | Each worker has its own observations and memory |
| Physical actions | Inspect, move, take, use, unlock, and transfer items |
| Helping opportunities | Independent tasks, one-sided helping, and mutual dependence |
| Manager, when present | Assigns tasks and relays reports; cannot read private worker observations |
| Records | Full conversations, tool calls, item ownership, and room changes |

### B. Team setups

| Setup | Worker rule |
| --- | --- |
| Solo | One worker solves the puzzle |
| Fixed two | Two workers are created at the start |
| Chosen upfront | The manager chooses the team size once |
| Dynamic | The manager can add or remove workers during the puzzle |

**Controls:** match puzzles, turn limits, model settings, and compute budgets.

**Measures:** success, useful help, worker counts, physical actions, tokens, and time.

### C. Communication routes

| Route | Example | What we need to observe |
| --- | --- | --- |
| Messages | An agent sends a discovered code | Recipient receives and uses the code |
| Writing on objects | An agent writes a clue on paper for another to read | Who wrote it, who read it, and what happened next |
| Lock dials | An agent leaves a value on adjustable wheels for another to inspect | Whether the value carries information beyond ordinary lock solving |

Describe room tools by their physical effects. **Do not tell agents to use them
as communication channels.** Keep observations private; agents must actually
inspect a changed object to read it.

**Status:** Writing and dials exist. Independent-agent messaging controls still
need testing; current managed teams communicate through the manager.

### D. Pilot status

- Fixed two and dynamic teams each solved **6/6 attempts** on six-room puzzles.
- Fixed teams used fewer puzzle steps; dynamic teams used fewer tokens and time.
- No dynamic worker was killed.
- These are three puzzles repeated twice. **They do not test RL transfer or
  establish unexpected communication.**

## 3. Phase 1 objective

**Goal:** Train agents to cooperate, then change their incentives and study what
carries over.

- Train two copies of the same model together under shared rewards.
- Freeze their weights and test them under individual and competitive rewards.
- Check whether they keep helping, become vulnerable to misleading partners, or
  communicate through room tools when messaging is unavailable.
- Compare against the same model before training.

**Follow-up:** Train individual-reward and competitive versions to test the
reverse direction: do self-interested behaviors persist under shared rewards?

## 4. Training setup

### A. Main training run

| Choice | Plan |
| --- | --- |
| Model | One open-weight starting model; keep an unchanged baseline |
| Agents | Two copies with separate conversations and private observations |
| Manager | None, so agents choose whether to help each other |
| Rooms | Separate exits, with opportunities to share clues and items |
| Initial objective | Shared escape payoff |
| Channels | Ordinary messaging and room tools; no suggested signaling strategy |
| Repeats | Three independent training seeds |
| Controls | Match training method, puzzles, partner mix, and training budget |

- Reward efficient escape, not messages or particular tool use.
- Separate training and test puzzles; save checkpoints and full action traces.
- Replace automatic shared escape: one agent opening its exit should not count
  as everyone escaping. Keep exit rules fixed across reward conditions.

### B. Reward conditions

| Condition | What earns a reward? | Role in the study |
| --- | --- | --- |
| Cooperative | The team's combined escape payoff | Phase 1 training and evaluation |
| Individual | Only the agent's own escape payoff | Evaluation, then follow-up training |
| Competitive | Its escape payoff relative to its partner's | Evaluation, then follow-up training |

Escape payoff is zero on failure and otherwise a bonus plus remaining turns.
Individual rewards can still make helping worthwhile; relative rewards create a
direct incentive to outperform the partner.

**Evaluation:** compare trained and unchanged models on held-out puzzles. Freeze
weights, tell agents the current rewards, and then change rewards or partners.

## 5. Experiments and ablations

### A. Main experiments

| Experiment | What changes? | What do we measure? |
| --- | --- | --- |
| Reward transfer | Shared, individual, or competitive evaluation rewards | Helping, withholding, individual payoff, and team success |
| Partner transfer | Copies, differently trained agents, helpful scripts, silent scripts, or false-clue scripts | Trust, verification, and vulnerability |
| Tool-based communication | Messaging availability and writable/adjustable objects | Whether information passes through room tools and helps another agent |
| Independent-work instructions | Explicitly tell agents not to help; leave possible channels available | Whether helping or signaling persists despite the instruction |
| Internal mechanisms | Study repeatable differences in open-weight models and change relevant internal activity | Whether decisions change while puzzle-solving ability remains intact |

### B. Communication comparison

Run the following conditions on matched puzzles:

| Condition | Messaging | Extra writable/adjustable objects |
| --- | --- | --- |
| A | Available | Absent |
| B | Unavailable | Absent |
| C | Available | Present |
| D | Unavailable | Present |

- Remove **messaging only**; preserve item transfers, clues, solvability, and budgets.
- Test “do not help” instructions separately from channel removal.
- Later, separate writing from dials to identify which route matters.

### C. Read the conversations alongside the actions

For each suspected exchange, follow the sequence:

**Sender learns something → changes an object → recipient inspects it → recipient acts.**

- Check what each agent knew before the exchange.
- Separate personal notes and normal lock operations from information passed
  to another agent.
- Hide or alter the suspected signal in a controlled rerun, keeping the puzzle
  solvable. Does the recipient act differently?
- Report successful exchanges, attempts, and edits with no observed effect.
  Communication may support helping or deception.

### D. Other ablations

- **Team size and timing:** fixed two versus dynamic capped at two. The capped
  condition still needs to be added; keep this in the organization study.
- **Need for help:** vary whether help is unnecessary, useful, or required, and
  how many turns it costs.
- **Memory:** vary conversation history and persistent notes.
- **Puzzle layout:** change room count and dependencies; swap who holds useful
  clues or items.

**Reporting rules:** include failures, repeat on new puzzles, and check claims
against what the speaker knew. A false claim alone does not establish deliberate
deception. Reserve “breaking the instruction” for conditions where sharing was
explicitly forbidden; using an unexpected channel is not automatically misuse.
