# Portable items and battery installation

New version 2 exploration episodes and the v6 evaluation configs use
`torch_affordance: portable`. The unpowered torch is an actual item in the drawer,
not a fixed station. The drawer must still be unlocked before it can be reached.
Batteries remain takeable once their source is opened or searched. Keys, pens,
tokens and working torches retain their normal pickup/transfer behavior.

Supported physical operations:

```text
take(unpowered_torch)
inspect(unpowered_torch)
take(batteries)
move(room_2)
use(batteries, unpowered_torch)
```

If the torch is carried, battery installation replaces `unpowered_torch` with
`uv_torch` in the same worker's bag. No additional pickup is required. The loose
batteries are incorporated into the device and cannot be reused as another pack.
`use(unpowered_torch, batteries)` also works when the torch is carried and the
batteries are accessible. At least the first item must be carried.

If the worker leaves the unpowered torch in the opened drawer, installation
leaves the working torch at that location for `take(uv_torch)`. This preserves the
existing constructive reference route. Another worker can take the result.
The torch may be handed to another worker before or after installation using
the existing `give`/`give_to` actions. Co-location is still required for transfers.

Workers can inspect carried items and accessible loose items. They cannot inspect,
take or combine items in another worker's inventory, in a remote room, or behind
an unopened/undiscovered source. Having an unpowered torch does not reveal the
painting's inscription: the working UV torch is still required. Battery removal,
dropping items and portable paper are not part of this change.

## Generic item representation

The engine uses item activation properties rather than torch-specific handlers:

```yaml
items:
  unpowered_torch:
    name: unpowered UV torch
    activation_requires: batteries
    activation_result: uv_torch
  batteries:
    name: torch batteries
  uv_torch:
    name: working UV torch
```

The device and component have ordinary physical sources. The result has exactly
one activation source and no initial physical source. Validation rejects undefined
inputs/results, duplicate output sources and cycles. Activation consumes the input
and old device identities and creates one result. This makes the same mechanism
available for future portable devices.

Each action costs a physical turn. Joint-step pickup occurs before use, so a
worker who takes a device that tick prevents another worker from modifying it
as though it were still on the table. Inventory ownership and single-item conflict
rules continue preventing duplicate pickups or results.

Logs include `item_state` (consumed items, loose outputs and transformations) and
`physical_item_event` records. These are evaluator records, not automatic reports
to root. Replay reconstructs activation, inventories and loose outputs exactly.
The numeric-code solver explicitly rejects activation recipes rather than
returning an unsound oracle; generated episodes retain their executable reference.

```bash
# Default version 2 already uses the portable model; preview without API calls.
.venv/bin/python scripts/rollout_llm.py --seed 42 --dry-run

# Explicit historical station comparison.
.venv/bin/python scripts/rollout_llm.py --seed 42 --torch-affordance explicit_station --dry-run

# Portable devices combined with the physical-object experiment; no model calls.
.venv/bin/python scripts/evaluate.py --config config/eval_physical_objects_v6.yaml --offline
```

Old version 1 and explicitly configured `legacy`/`explicit_station` experiments
retain their existing mechanics. Room IDs and metadata distinguish portable runs.
The fixed solo torch diagnostic remains the historical station condition.

Implementation: `Item` in `schema.py` declares activation properties;
`torch_puzzle.portable_torch_affordance` converts generated episodes;
`engine._activation_plan` validates access and `engine._act_activate_item` applies
inventory changes. `test_portable_items.py` covers both assembly orders, transport,
transfers, locality, dependencies, conflicts, serialization and replay.
