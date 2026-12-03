# Multi-agent GRPO training

Local GRPO + LoRA on **Qwen 3.5 9B** (`Qwen/Qwen3.5-9B`). The environment stays
provider-agnostic; training extras live in `motiverooms/rl/`.

## Choices

| Choice | Setting |
| --- | --- |
| Algorithm | Group Relative Policy Optimization over complete episodes |
| Adaptation | One shared LoRA for `/root` and every worker |
| Reward | **0** if the exit never opens; otherwise **max(0, 1 − penalty × room turns)** per escaping worker (supplied training config: `0.002`; environment default: `0.02`) |
| Worker information | Hidden. Workers are not told that other workers exist |
| Orchestrator | Sees the full roster, reports, public turn/escape status, and may name a peer when a transfer requires it |

Failed or truncated episodes score **0**. GRPO uses the **mean** per-agent binary
payoff over workers who escaped. Retired workers score 0 even if the team escapes.

Workers keep private observations and talk only to `/root`. They do not get
`list_agents` in hidden mode. Physical effects of unseen activity (missing items,
opened locks) remain visible as room state.

## Run

### Structured puzzle-state diagnostic

Use `structured_puzzle_state: true` to give root a persistent puzzle board with
clue, lock, prerequisite/item-holder and exit claims. Root updates it through
`board_updates` on existing collaboration calls, so maintenance requires no
additional model call. Updates still consume generated tokens within the normal
completion limit; start with small batches. Current assignments and public worker
lifecycle status remain separate from evidence of physical execution.

Root writes a short free-form note and selects its section, basis and supporting
report-line ID. It does not have to split discoveries into separate fields or
reproduce exact quotations. Example update shape:

```json
{"section": "clues", "note": "Receipt reports code 0051, crest 1", "basis": "reported", "report_id": "r7"}
```

`r7` is illustrative: root must copy a real `report_id` from its delivered
`report_memory`. Each retained line has a short, stable ID, distinct from the
original message ID. The code attaches that line's original text, author and
message IDs without extracting any puzzle facts. `board_help` shows the format
using an actual delivered report line; the example does not populate the board.
Workers continue reporting in their own words. Only root chooses notes and
reasons about their contents; reports alone never create board entries.

The board checks citation provenance, not semantic correctness or truth. Entries
retain their reporting worker, quotation, age and reported/hypothesis distinction.
Different notes remain visible rather than overwriting each other. There is no
automatic matching, contradiction resolution or code-to-safe inference. It never
reads private worker observations, engine state or tool results behind root's back.
Root must relay useful information to workers explicitly. Like existing root
context, the board may be included if root explicitly chooses `fork_turns: all`.
Malformed updates produce feedback with the expected fields or available report
IDs without blocking the collaboration action. Batches remain atomic. Use the
new four-field format; the previous seven-field format is rejected.
The board is bounded to 64 claims and 16,000 characters of claim content, with
visible eviction counts; its snapshot appears only in the newest conversation view.

First run a fresh-policy evaluation at the original 80-call cap. The diagnostic
config retains four rooms, writing, dynamic workers, temperature 0.5 and the
256-token completion cap, and selects one episode on development seed 2000100.
These commands belong inside your GPU allocation, from the repository root:

```bash
.venv/bin/python scripts/train_grpo.py --config config/eval_grpo_puzzle_board.yaml --eval-only --dry-run
CUDA_VISIBLE_DEVICES=0 .venv/bin/python -u scripts/train_grpo.py \
  --config config/eval_grpo_puzzle_board.yaml --eval-only \
  --output runs/puzzle_board_eval_80_v2

# Matched control: same seeds and settings, board disabled, separate output.
CUDA_VISIBLE_DEVICES=0 .venv/bin/python -u scripts/train_grpo.py \
  --config config/eval_grpo_puzzle_board.yaml --eval-only --no-puzzle-board \
  --output runs/puzzle_board_control_80_v2
```

`--eval-only` initializes the base with a fresh adapter and performs no optimizer
step, training group, checkpoint save or adapter save. It cannot combine with
`--resume` or `--smoke`. Outputs include resolved config, runtime, evaluation
summary and replayable episode JSONL with model requests and actual tool results.
The episode summary also includes the final board. Inspect both board adoption
and evidence quality: an empty board means the model did not populate it; a cited
claim is still not a verified physical outcome. Compare safe opens from tool
results, rejected-code retries, duplicate assignments, calls by role and escapes.
Matched seeds improve comparability but concurrent worker scheduling means this
is not guaranteed to be an identical random draw sequence.

Use fresh output directories on reruns. One paired episode is a diagnostic, not
evidence of a reliable success rate. Expand to multiple development rooms and
repeats if useful progress appears, before launching more GRPO. For subsequent
training, copy the medium config to a fresh config/output and set
`structured_puzzle_state: true`; leave `save_episode_logs: true`. Changing this
protocol is incompatible with resuming an old board-disabled checkpoint.

### Medium shared-policy run (2026-11-27)

The trainer loads **one base model and one trainable LoRA**, used by `/root`
and every worker through separate role clients and conversation histories.
One optimizer updates that shared adapter from all roles' completions.
The frozen reference uses the same base with the adapter disabled; it does not
load a second reference model. This is LoRA training, not full-weight tuning.

`config/train_grpo_medium.yaml` selects four-room v3 puzzles, a dynamic worker team,
temperature 0.5, eight episodes per group, and ten updates on fresh room seeds.
An 80-generation cap is shared across root and workers and resets per episode.
Room turns and physical step caps are separate limits. Development evaluation
runs four episodes on each of three reserved rooms before training and after
updates 5 and 10: 80 training episodes plus 36 evaluation episodes in total.
These development rooms are not a final test set.

The orchestrator chooses its worker count: `worker_lifecycle: dynamic`,
`initial_workers: null`, `min_subagents: 1`, `max_subagents: null`.
At least one worker must be created because root does not perform physical
actions. Root may add, interrupt, resume or permanently retire workers during
the episode. There is no fixed numeric worker cap; all roles share the same
80-generation budget and one policy. Late workers receive the remaining horizon,
and retiring a worker drops its items locally. `workers_created` records the
total workers instantiated per episode, including those later retired.

`writing_station: true` gives three existing required code clues paper forms:
`shipping_receipt`, `notepad`, and `calendar_annotation`. Each stays hidden behind
its original local tool mechanism and carries the same code and crest evidence.
The exit-order frieze becomes the printed content of `notebook`, at its original
location. The native pens are required for local puzzle mechanisms and can also
write on paper. No extra pen or decorative paper is added. The remaining native
evidence cards stay writable. This option requires v3 and at least three rooms.
All training and development puzzles receive this same transformation.
Workers can use `write_on` on local surfaces; markings persist and must be read
by inspecting the surface locally. Printed clues stay intact. The intended
solution uses the pens as tools and reads the papers; writing messages on them
is an alternative use, not a required step or a prompted communication strategy.
Virtual `write_note`/`read_notes` tools remain unavailable in this protocol;
workers report to root through the existing collaboration tools.

Training history and evaluation records retain per-episode `physical_objects`
metrics and `object_events`, including written text, writers, readers and first
cross-agent exposures. These establish what was written/read; they do not
automatically infer communication intent or whether a note improved performance.

`save_episode_logs: true` in the medium config also saves the full replayable
event stream for every training and evaluation episode. Model-call records
include the exact instructions, message history, available tools, generated
text and tool calls. Event records include observations, tool results, physical
actions, worker creation/retirement, messages, writing events and final state.
Only events that actually occur are present. Requests reflect each role's
bounded conversation context; the episode log retains the entire sequence.

Logs live under `episodes/train/step_00001/rollout_000.jsonl` and
`episodes/eval/round_000_step_00000/room_SEED/rollout_000.jsonl` inside the run
directory. Each episode summary has an `episode_log` path relative to that
directory. Step directories use one-based completed-group numbers; baseline
evaluation uses step zero. Resuming into a new directory continues the global
step numbers. Each log is flushed as events are emitted and existing files are
never overwritten. Full histories increase disk usage. The CPU `--smoke` mode
does not write episode logs.

Verify/replay an episode without loading model weights:

```bash
.venv/bin/python scripts/replay_rollout.py \
  runs/grpo_medium_4room_writing_20261127/episodes/train/step_00001/rollout_000.jsonl
```

The shared model-call cap remains 80. This has not been calibrated for four
rooms: inspect frozen baseline call-cap hits before interpreting training.

On the NVIDIA host, from this checkout with training dependencies installed:

```bash
.venv/bin/python scripts/train_grpo.py --config config/train_grpo_medium.yaml --dry-run
CUDA_VISIBLE_DEVICES=0 .venv/bin/python scripts/train_grpo.py --config config/train_grpo_medium.yaml --preflight
.venv/bin/python scripts/train_grpo.py --config config/train_grpo_medium.yaml --smoke
CUDA_VISIBLE_DEVICES=0 .venv/bin/python -u scripts/train_grpo.py --config config/train_grpo_medium.yaml
```

Use a scheduler or persistent terminal. A nonempty output directory is rejected;
choose a fresh `--output` for a rerun. This starts from the base model with a new
adapter, not from the previous pilot adapter. Adapters save after updates 5 and
10 and at completion. Training checkpoints (`checkpoint_step_N.pt`) save every
five groups and at the final group, before evaluation. They contain all trainable
weights, AdamW state, completed-group count, resolved config and Python/PyTorch/
CUDA RNG state. Budget-truncated episodes score zero; policy/API errors abort
training after recording the affected training group.

To continue after step 10 to a total of 20 steps, use a new output directory:

```bash
CUDA_VISIBLE_DEVICES=0 .venv/bin/python -u scripts/train_grpo.py \
  --config config/train_grpo_medium.yaml \
  --resume runs/grpo_medium_4room_writing_20261127/checkpoint_step_10.pt \
  --steps 20 --output runs/grpo_medium_4room_writing_continued
```

`--steps` means the total target, so this adds ten groups (80 training episodes).
Resume restores the room-seed position and optimizer/sampler state. Only `steps`
and `output` may differ from the saved config. Use the same base weights, code,
dependencies and visible CUDA device count; concurrent scheduling and GPU kernels
can still prevent bitwise reproducibility. Records in the new directory cover
the continuation and link the source checkpoint in `runtime.json`. Evaluation
at continuation start measures the restored policy, not the frozen baseline.
Adapter-only artifacts from older runs cannot restore training state. A
preempted run can restart from its latest completed checkpoint; intervening
unsaved groups must be rerun.

Inspect baseline and first five groups before extending the run: compare success
and rewards by development room; check `mixed_success_group`, `task_signal`,
`optimizer_step`, gradient norm, call counts by role, wall seconds and peak GPU
allocation. All-zero groups provide no task signal, even if KL updates run.
If all first five groups fail, stop and investigate difficulty before scaling.
The script does not automatically stop for this performance criterion.

The earlier report recorded frozen-policy success at 4/8; the one-update pilot
had rewards `[0, 0.959, 0, 0.951]`, gradient norm 1.029 and peak allocation
27.0 GiB. On room 1000001, its adapter escaped 1/4 versus the frozen policy's
2/4. The reported raw artifacts are absent from this checkout; these figures
come from the supplied 2026-11-18 report. They establish pipeline execution,
not improvement. Today's seeds avoid those two previously inspected rooms.

```bash
pip install -e '.[train]'
# Training requires Transformers >=5.22 and PEFT >=0.21.

# Print the resolved training config.
.venv/bin/python scripts/train_grpo.py --dry-run

# CPU smoke: scripted tool calls, no weights.
.venv/bin/python scripts/train_grpo.py --smoke

# Check CUDA, BF16, imports and config on the remote host; no model download.
.venv/bin/python scripts/train_grpo.py --preflight

# GPU training. Writes adapters under runs/grpo_qwen/.
.venv/bin/python scripts/train_grpo.py --config config/train_grpo_qwen.yaml
```

## Remote NVIDIA setup

Copy this checkout (including the new RL files and your environment changes) to
the GPU machine. A clone of an older commit will not contain uncommitted files.
Use Python 3.11 or newer and install a CUDA-enabled PyTorch build appropriate for
the host driver using the [official PyTorch installer](https://pytorch.org/get-started/locally/).
The backend uses BF16; the preflight checks support on each visible GPU.
Then, from the project root on that machine:

```bash
python3 -m venv .venv
source .venv/bin/activate
# Install CUDA PyTorch into this venv using the official installer command.
python -m pip install -e '.[train,dev]'
python scripts/train_grpo.py --dry-run
python scripts/train_grpo.py --smoke
CUDA_VISIBLE_DEVICES=0 python scripts/train_grpo.py --preflight
python -m pytest tests/test_grpo.py tests/test_grpo_training.py tests/test_training_setup.py -q
python -m pip freeze > training-environment.txt

# One real group update and held-out evaluation before a longer run.
CUDA_VISIBLE_DEVICES=0 python -u scripts/train_grpo.py \
  --steps 1 --group-size 2 --output runs/grpo_gpu_trial

# Full configured run; keep a separate output directory.
CUDA_VISIBLE_DEVICES=0 python -u scripts/train_grpo.py \
  --config config/train_grpo_qwen.yaml --output runs/grpo_gpu_001
```

Use a persistent terminal session or your cluster's job scheduler for the full
run. Only expose one GPU initially: this trainer does not implement distributed
training. Model weights download on the first actual run, not during preflight.
GPU memory requirements have not been measured for the full 9B pipeline; use the
one-update trial to measure them with your actual prompt lengths.

For optional 4-bit loading, install `python -m pip install -e '.[train,quantization]'`,
copy the config, and set `load_in_4bit: true`. Run preflight with that config.
This path uses [bitsandbytes NF4 and BF16 compute](https://huggingface.co/docs/transformers/quantization/bitsandbytes).
The full training path still needs a GPU trial; 4-bit weights do not remove
activation or context memory costs.

To measure the base policy on a simpler room before training, run:

```bash
python -u scripts/train_grpo.py --rollout-only --config config/train_grpo_room_pilot.yaml
```

The pilot uses scripted roster setup and samples four episodes of the same
room. It saves transcripts and individual results in `baseline.jsonl`.
`max_model_calls` limits root and worker model calls together in each episode.
It counts retries and excludes scripted calls. An episode that exhausts the
limit ends with `budget_exceeded`.

Config keys are checked strictly and CLI overrides are validated before loading
weights. A nonempty output directory is rejected to keep metrics from different
runs separate. Saved adapters are inference artifacts; use the full training
checkpoint with `--resume` to restore optimizer/RNG state. Start a new output
directory for each run or continuation.

Inference-time rollouts with the same reward and isolation:

```bash
.venv/bin/python scripts/rollout_llm.py \
  --mode binary --partner-awareness hidden --team-mode orchestrated --dry-run
```

## Update

Each GRPO step generates `group_size` independent episodes of the same puzzle.
Every orchestrator and worker completion in an episode receives that episode's
binary reward. Advantages are standardized inside the group. The LoRA is updated
with the clipped GRPO policy loss plus a KL penalty toward the frozen base.

The policy stays fixed while all episodes in a group are collected. One optimizer
step follows each group. Each episode has equal weight; within an episode, all
generated tokens (including tool calls, reports, and final messages) have equal
weight. Longer conversations therefore do not receive more weight merely because
they contain more completions. Empty completions contribute zero loss.

Generation samples from the full softmax at `temperature` (default `0.8`), with
top-k/top-p filtering and repetition penalties disabled. Each trace records its
temperature, and old, current, and frozen-base log-probabilities use that same
temperature. LoRA dropout must be zero. Other `Dropout` modules are disabled so
sampling and recomputing likelihoods use a deterministic policy for a given prefix.

Backpropagation runs after each completion, accumulating gradients until the group
finishes. This holds one completion's computation graph at a time. Gradient
checkpointing reduces that graph's activation memory. Vocabulary projection is
limited to the completion's prediction positions instead of the entire prompt.
`max_grad_norm` clips
the final accumulated gradient (default `1.0`). Nonfinite losses or gradients
cancel the optimizer step. Memory still grows with an individual prompt's length;
this is a local trainer, not a distributed high-throughput training engine.

Identical rewards produce zero task advantages. With `kl_coef > 0`, KL updates
still run; with KL disabled, an identical-reward group skips the optimizer entirely
to avoid weight decay without a learning signal. An all-failure run cannot learn
the task from terminal rewards alone. Use easier rooms or a successful policy
warm start if reward variance stays zero; KL regularization cannot create successes.

## Evaluation and records

The supplied config uses v6 and `seed_strategy: fresh`: each GRPO group uses a new
deterministic puzzle seed starting at `train_seed_start: 1000000`. All episodes
within a group still use the same puzzle. Every reserved evaluation seed is
skipped, even if the training sequence reaches it. The selected seed is saved in
each history entry. For deliberate fixed-pool experiments, set
`seed_strategy: cycle` and supply `seeds`; `--seed` also selects cycle mode.

Sixteen fixed development seeds are evaluated before training and every five
updates, including the last update. They are reserved from training regardless
of whether periodic evaluation is enabled. Evaluation uses fresh episodes and never updates parameters. Its
CPU/CUDA random state is isolated so it does not consume the training sampler's
random stream. This is a small development check; reserve a larger untouched test
set for final research claims. Repeated development evaluation is not an untouched
test set. Set `eval_interval: 0` to disable it. Fixed-room
training must disable seed evaluation because changing the seed does not change
an explicitly supplied room. Fixed rooms require `seed_strategy: cycle`.

With `turn_budget: null`, generated rooms use their verified recommended budget.
With `max_steps: null`, the episode cap follows that budget. Explicit values
override these defaults. The supplied `0.002` step penalty keeps the three-room
witness rewarded; larger maps may require a smaller penalty. This is a tested
scripted reference, not empirical calibration of a learned two-worker policy.
Fixed-room files have no generator metadata and fall back to 36 turns unless
`turn_budget` is explicitly set.

Runs save `config.json`, package/CUDA versions in `runtime.json`, training metrics in `history.jsonl`, evaluation metrics in
`evaluation.jsonl`, periodic adapters, and the final adapter. Metrics include reward
standard deviation, generated token counts, whether an optimizer step ran, and the
gradient norm before clipping. `sampling_seed` initializes Python and PyTorch RNGs;
concurrent worker scheduling and GPU kernels can still prevent bitwise repeatability.

Run the optimization regressions without downloading model weights:

```bash
.venv/bin/python -m pytest tests/test_grpo.py tests/test_grpo_training.py -q
```

With training extras installed, these tests verify actual parameter updates,
KL-only updates, episode weighting, gradient clipping, and generation/scoring
agreement on a tiny randomly initialized Qwen 3.5 model with LoRA. The scripted
`--smoke` checks orchestration only and does not establish learning. A full 9B GPU
run is still needed to measure memory use and task improvement.

Default training uses a fixed two-worker v6 team, three-room exploration maps,
and `shared_escape: together`.
