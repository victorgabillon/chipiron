# Morpion Bootstrap Operator

## Choose the operation first

| Goal | Entry point | What to check |
| --- | --- | --- |
| Inspect a workspace | `chipiron-bootstrap status --work-dir /path/to/run` | Read the saved state. Confirm live activity separately. |
| Resume a managed run | `chipiron-bootstrap start --mode resume --work-dir /path/to/run --dry-run` | Verify the stored recipe, installed identities and remaining budget. |
| Start from scratch | [Managed start](../../../../../docs/morpion_run_lifecycle.md) with `--mode fresh` | Choose an absent or empty directory and an explicit supervisor. |
| Change a supported setting in a descendant | [Fork preview](../../../../../docs/research/morpion_quiescent_fork.md) | Verify parent eligibility, provenance and the exact proposed changes. |
| Use a prepared experiment wrapper | `chipiron-bootstrap run --work-dir /path/to/run --dry-run` | Review the workspace's own launcher and safeguards. |

A preview does not reserve the workspace. Execution checks ownership again.
Preserve existing workspaces and their stored configuration. Use the original
launcher for sealed experiments. Legacy shell examples below apply only to
their named execution mode.

See the [runtime map](../../../../../docs/architecture/morpion_bootstrap_runtime_map.md)
for ownership and source links. [Project pins](../../../../../pyproject.toml) govern
new builds. Historical runs keep their recorded software identities.

## Training defaults

Fresh Morpion training defaults to minibatches of **8** for every evaluator,
including linear models, MLPs and Transformers. The canonical bootstrap presets
use one epoch: with 4,096 training positions, each candidate makes 512 optimizer
updates. Standalone trainers and sanity-check entrypoints share the same batch
default. Explicit batch sizes and saved scientific recipes retain their values;
this default does not migrate an existing run. Saved batches remain authoritative
when a preset or omitted single-model batch is regenerated, including direct-loop
restarts. Pre-config-file runs retain the historical 64/8 preset recipe (64 for
an omitted single-model batch). `MorpionBootstrapArgs.batch_size=None` represents
omission; fresh resolution uses 8. Inference-only batching is separate.

## Continual runtime boundary

`runtime_capabilities.py` defines structural contracts for checkpoint creation,
runtime discard, bounded growth, scientific export, patch application and
certificate-checked evaluator refresh. The existing Anemone runner implements
them. Growth, receipt handling, exports and activation consume the contracts
directly; external adapters may still delegate hooks dynamically.

Continual Growth validates its required operations before setting its node
budget or invoking automatic activation. Fresh activation validates its private
runtime before preparing a publication. Runtime checks reject missing and
noncallable hooks; existing consumers retain return-value validation.

Projection repair and accepted activation retries require no live runtime.
Training acceptance continues each candidate's own lineage and does not activate
a model. Growth remains the live-tree mutation and commit authority, using the
same locks, receipts, checkpoint formats and explicit opt-in settings. The public
`search_runner_protocol.MorpionSearchRunner` compatibility path is unchanged.

## Rolling Reevaluation cursor (C4 foundation)

Fresh scientific genesis can explicitly request `rolling_reevaluation=True` with
atomic Reevaluation, Growth scoring and committed evaluator authority
(`model_activation=True`). This selects transaction schema 3;
existing schemas remain unchanged. Existing workspaces cannot be adopted or
silently migrated. Fresh model-only genesis combines this option with C3 origins
and C5 admission. Rolling alone retains full activation.

The existing Reevaluation producer starts each pass from the latest committed
closed snapshot. Its finite, sorted node inventory stays fixed until that pass is
accepted in full. Each positive-capacity batch consumes exactly the next prefix,
without wrapping to fill a batch. The existing Growth consumer verifies that
prefix and commits its continuation together with the checkpoint and receipt.
The accepted cursor retains the immutable source identity; incomplete passes are
retention roots even while no worker runs. Exact receipt retries never rewind it.
A completed pass permits a later snapshot, including newly committed nodes.

Evaluator identity belongs to each proposal, not to the traversal boundary.
A → B → C changes preserve the accepted continuation and cumulative pass count.
Each newly admitted batch uses the committed evaluator; a change during inference
uses the existing activation-race handling to discard unpublished work without
moving the cursor. Growth still checks the exact active model under its ownership
before applying a packet; obsolete packets cannot overwrite newer predictions.
Native exact-value protection and native propagation remain Growth-owned.

Fairness assumes finite snapshots, positive batch capacity, eventual committed
visibility of retained nodes, and continuing successful batch acceptance. Under
those assumptions each pass completes after finitely many accepted batches, and
a new retained node enters a subsequent pass. Continuous insertions cannot extend
the current inventory. Model churn that invalidates every attempt can prevent
progress; each accepted batch needs a sufficiently stable model interval through
inference, publication and consumption. A pass wrap records traversal only, not
per-node freshness. Convergence for a chosen inventory to one newest evaluator
additionally needs that evaluator to remain committed for a complete subsequent
traversal (and successful native disposition for each eligible surviving node).
Continuous replacements do not provide that guarantee. C3 write evidence, rather
than cursor position or pass count, is the authority for actual node prediction
provenance.

## Scientific activation defaults

New scientific experiments default to `owned_cold_model_only_v1`. Both
`chipiron-bootstrap start` on a new workspace and `--scientific-operation
prepare-continuous` select the existing continuous policy without a policy file.
Fresh automatic preparation uses the supported eight flat candidates plus
`transformer_v1` and shared preparation. Explicit candidate recipes, targets,
thread/device settings, cadence and budgets still pass the existing validators;
unsupported combinations are refused, not rewritten. `--no-automatic-activation`
retains manual promotion. An explicit historical learning window keeps its full
activation contract.

To preview a fresh managed run, supply an existing supervisor script and a new
destination. Review the resolved plan and budget before considering a launch.

```bash
chipiron-bootstrap start --mode fresh --work-dir /path/new-run \
  --cluster-script /path/morpion_cluster.sh --dry-run -- \
  --training-device cpu --dataset-target-source effective \
  --max-tree-nodes 1000 --max-elapsed-seconds 60
```

Resource admission and the existing supervisor still apply. The mode changes
only at creation, not when this command resumes a full or progressive run.
To select full activation explicitly, serialize
`Policy(activation="owned_cold_full").to_metadata()` to JSON and supply
`--continuous-pipeline-policy /path/to/full-policy.json`. It retains the original
full refresh completion and the same six-slot coordinator.

Configure explicit `dataset_target_source` (`effective`, `tree` or `direct`).
Replacement remains the default (`reevaluation_blend_alpha=1.0`). New scientific
runs can instead select tracked EMA with `--reevaluation-blend-alpha 0.1`; this
coefficient is the weight of the **new** prediction and is fixed at creation. The existing scientific initializer enables actual
origin tracking and rolling schema 3 together and seals the model-only policy at
genesis. The Python `initialize_scientific_experiment` and `prepare_continual_experiment`
APIs choose model-only genesis when no activation policy is supplied; use
`model_only_activation=False` for explicit full genesis without a schedule.
An explicit schedule controls its own mode and conflicting arguments are refused.
Python callers use `MorpionBootstrapArgs.new_scientific(..., target_source="effective")`
(or another explicit slot). The legacy `--[no-]use-backed-up-value` preference is
not an alias for an exact mixed-source slot and is never silently translated;
use explicit full mode to retain that historical target contract. The lower publication API
remains explicit and requires an actual tracked runner and rolling mode.
No flag on an existing run adopts or migrates historical data.

The existing prepare/activate and automatic promotion routes read that sealed
policy. Model-only requests have schema 3, or schema 4 with the existing verified
continuous reservation. Their completion has schema 2 and mode
`owned_cold_model_only_v1`, with `switch.scope=future_direct_predictions` and
`rewritten_nodes=0`; it contains no `refresh` assertion. Do not relabel old requests.
The transaction validates native certificates, durably drains eligible old-model
work, loads the pinned accepted candidate in a private cold runtime, switches
future evaluation, then publishes through the existing checkpoint/capsule/state
commit. An unresolved packet conflict refuses; it is not deleted. A crash after
drain leaves that committed old-model head valid. Exact committed retries repair
projections only. Existing automatic drain renewal remains the recovery owner.

A plain fork refuses prediction-tracked and model-only parents. The explicit
[code upgrade and recipe transition contracts](../../../../../docs/research/morpion_quiescent_fork.md)
can preserve prediction origins for eligible parents. Check the [fork planner](fork.py)
and [transition tests](../../../../../tests/environments/test_morpion_transition_acceptance.py)
before choosing a mode. Ordinary resume retains the saved recipe.

Old values and origins remain after a switch. Native Growth writes and accepted
bounded patches establish new origins; a cursor pass alone is not freshness.
The combined source header binds the exact C3 evidence before sealing, and both
Dataset readers authenticate the complete source. Derived targets have no invented
single-model origin. Incomplete pass sources and retained model pins survive
recovery; checkpoint/science retirement does not remove origin evidence or models.

For activation decisions, distinguish an accepted Training result from a
committed model switch. The [continuous coordination contract](../../../../../docs/morpion_continuous_coordination.md)
documents their separate owners.

## Operator commands

Install dashboard support from this checkout:

```bash
pip install -e '.[dashboard]'
```

Choose a run once, then open its dashboard from any directory:

```bash
chipiron-bootstrap use /path/to/run
chipiron-bootstrap
```

Inspect it without opening a browser:

```bash
chipiron-bootstrap current
chipiron-bootstrap status
```

Preview the prepared command, then launch it when ready:

```bash
chipiron-bootstrap run --dry-run
chipiron-bootstrap run
```

`run` asks for confirmation and delegates to the workspace's own
`run_bootstrap.sh`, including its preflight. It stays in the foreground and
preserves signals and exit status. It never reconstructs scientific settings
from package defaults. A missing launcher is an error. `--yes` is available for
deliberate noninteractive launches.

For commands operating on the selected run, an explicit `--work-dir` takes
precedence. Fallbacks are `MORPION_WORK_DIR`, the saved current run and finally
the current directory if it contains `bootstrap_config.json`. `use` atomically saves a versioned selection
in the platformdirs user configuration directory; it does not change the run.

For live execution, Overview separates the latest accepted live counters from
the durable recovery checkpoint. Live generation, nodes, edges, evaluator and
learning round come from bounded `live.json` metadata; they are observations,
not an additional recovery checkpoint or proof that workers are alive. A derived
continuation may have no legacy `history.jsonl`. The dashboard also reads accepted
Training references, independent certified records and retained checkpoint
manifests. It never writes history or reconstructs a graph/model for these views.

Training curves include only authenticated accepted publications for indexed
runs, deduplicated by attempt identity. Validation is shown first; model filters
and optional training curves keep the nine-candidate view readable. Compare losses
within the same objective and Dataset cohort; changing populations are not a
shared test-set ranking. Learning round is an optional logical axis, not elapsed time.
Activation epochs and candidate artifact identities remain separate from losses.

Overview, Record, Tree and Evaluator share the original experiment budget range.
The default **Experiment budget** excludes interruptions using retained supervisor
receipts. Native session creation timestamps provide explicitly estimated display
positions. Paris calendar references accompany restart markers. Records use
staircases, evaluator losses connected curves and graph growth connected retained
measurements. Lines are visual guides between actual samples; no scientific value
is interpolated. Missing loss timing uses learning rounds. **Active elapsed**
retains exact monotonic operational offsets; **Wall time** preserves calendar gaps.

The reader follows authenticated copied ancestry and may inspect same-directory
retained ancestors only when their root equals its sealed copy. Later accepted
but rolled-back training remains separate from the selected descendant history.
Credit rounding and shutdown overhead remain visible independently of running
seconds. See the [dashboard contract](../../../../../docs/learning/morpion_dashboard.md)
for timing estimates, refusal boundaries and the single source launch command.

Overview and Operations authenticate failed-session remaining credit with the
existing native reader. Unchanged evidence reuses the process proof in private
session state, while revalidating sealed references. A refusal displays unknown;
this accounting bound establishes neither cold restoration nor launch permission.

Certified records retain archive discovery timestamps, including inherited
discoveries newer than a restored checkpoint. Their legal replay does not imply
membership in the restored graph. Historical Dataset-only records retain their
observation-time labels instead of claiming discovery times. Moves and total points
are distinct: for the standard 36-point start, 88 moves means 124 total points.

Overview separates restored-parent, selected durable-root and last-observed live
counts. Their difference is not verified node loss. The Growth panel shows retained
measurements without interpolating recovery gaps. An undated `live.json` counter
stays undated: refresh changes only Last checked, never a measurement or terminal
chart endpoint. Last dated artifact is separately labelled. Unknown Dataset rows
or frontier values remain unknown; a recorded zero is preserved.

A small future improvement would be to retain one compact observation (incarnation,
generation, cycle, node/edge counts and timestamp) at each existing accepted Growth
boundary, using the existing observation writer. Recovery would mark its rollback
boundary; this would remain monitoring evidence, not scientific authority. This
proposal is not enabled by the dashboard and does not modify running experiments.

The dashboard has five views:

- **Overview**: status, generation, tree, dataset, certified record, frontier and
  learning trends. It refreshes every 15 seconds by default.
- **Record**: the certified board, its source and a separate frontier summary.
- **Tree**: lazy checkpoint inspection, clickable actions, node navigation,
  stored evaluations and a bounded local graph. Manual refresh is the default.
- **Evaluator**: active bundle provenance, training metrics and example diagnostics.
- **Operations**: pipeline evidence, storage, persistence, controls and raw details.

Auto refresh supports Off, 5s, 15s and 30s. Missing liveness evidence is shown as
`unknown`; a saved artifact alone never proves that a worker is running.
Monitoring charts use a bounded recent history (2,000 events / 4 MiB and 256
pipeline generations). Operations exposes full historical analysis on request.
Runtime controls preview the requested changes before saving and retain their
existing cycle-boundary semantics. Artifact-pipeline lifecycle is controlled by
the canonical workspace launcher, with no generic Start/Restart buttons.

For a remote terminal or a different port:

```bash
chipiron-bootstrap dashboard --no-browser --port 8501
```

The server binds to loopback. Core Chipiron does not require Streamlit; dashboard
support uses the pinned, Python 3.14-validated `dashboard` extra. A packaged
installation can use `python -m pip install 'chipiron[dashboard]'`.

## Rollout input presence

The launcher parses its rollout option group with suppressed argparse defaults.
Omitted values use `MorpionBootstrapRolloutConfig`; explicit `none`, `0` and values
equal to defaults remain supplied. The existing prepare-continuous group default
applies only when all rollout options are omitted. Start/resume compatibility and
scientific identity remain lifecycle responsibilities. See the
[rollout input tests](../../../../../tests/environments/test_morpion_rollout_cli_presence.py)
for the exact boundary and refusal cases.

## Advanced / internal launcher

The existing low-level launcher below remains available to prepare or configure
new experiments. These options are not needed to operate an already prepared run.

```bash
python -m chipiron.environments.morpion.bootstrap.launcher \
  --work-dir /path/to/run \
  --max-cycles 100000 \
  --max-growth-steps-per-cycle 5 \
  --save-after-seconds 10 \
  --save-after-tree-growth-factor 1.2 \
  --tree-branch-limit 1000000 \
  2>&1 | tee /path/to/run/launcher_console.log
```

Use `--verbose-checkpoint-logs` only when debugging Anemone checkpoint restore
or build internals. Normal growth-worker runs keep those low-level restore
phases and delta-candidate rejection logs suppressed.

### Evaluator family presets

The launcher default remains `canonical_8_linear_mlp_subsets`, the existing
canonical linear/MLP evaluator family.

Use `--evaluator-family canonical_linear_mlp_entity_transformer_small` to opt in
to the same canonical linear/MLP evaluators plus one small
`entity_token_transformer_value_net` evaluator.

### Persistence defaults

Normal Morpion bootstrap runs now use this persistence layout by default:

* runtime checkpoints: compressed Anemone checkpoints in `search_checkpoints/`
* training export mode: `sharded`
* tree export artifact consumed by dataset extraction: per-generation sharded
  manifest in `tree_exports_sharded/`

Compatibility modes remain available:

* `flat`: legacy single-file tree export for compatibility/debug only
* `both`: writes sharded artifacts plus the flat compatibility/debug export

Old plain `.json` runtime checkpoints still load, but newly written runtime
checkpoints use the compressed default checkpoint format.

### 📌 Notes

* `--work-dir` is where all artifacts are stored (checkpoints, models, logs, etc.)
* Choose a filesystem with enough free space for the approved run and its retained evidence.
* Logs are saved to `launcher_console.log`

### Run modes

`single_process` is the simplest legacy mode. It runs search, dataset export,
training, and checkpointing in one in-process loop. The command above uses this
mode by default.

`artifact_pipeline` is the Phase 8 file-driven mode. It splits work into staged
launcher invocations and adds autonomous dataset, training, and reevaluation
workers. The following examples describe the legacy stage interface.

For the legacy artifact-pipeline interface, `--pipeline-stage loop` is a local/debug mini-orchestrator. Its separate worker stages are: `growth`, `dataset_worker`, `training_worker`, and `reevaluation`.

All artifact-pipeline workers must share the same `--work-dir` on a filesystem
visible to every worker.

### Legacy four-process artifact pipeline

> **Legacy operational examples.** The shell loops below demonstrate the
> original artifact-pipeline stages. The current scientific/managed launcher
> is described in the [architecture map](../../../../../docs/architecture/morpion_bootstrap_runtime_map.md)
> and [normal lifecycle](../../../../../docs/morpion_run_lifecycle.md).
> In particular, scientific `active_model.json` is a discovery projection,
> not an alternative to the sealed committed evaluator.

The first launch creates `<work_dir>/bootstrap_config.json`. All workers share
the same saved configuration. Choose a new work directory for a different
recipe. For managed parents, use the [supported fork options](../../../../../docs/research/morpion_quiescent_fork.md)
when eligible. Never edit a scientific configuration in place.

### Legacy startup order

Start workers in this order:

1. `growth` (creates initial artifacts and bootstrap_config.json)
2. `dataset_worker`
3. `training_worker`
4. `reevaluation`

Reevaluation may idle until an active evaluator exists.
Dataset/training workers may initially report `no_pending_work`; this is normal.

Use one shared work directory visible to all workers:

```bash
export MORPION_WORK_DIR=/path/to/run
```

#### 1. Growth worker

Owns the live tree/checkpoint. Usually CPU/RAM-heavy. Run only one.

```bash
while true; do
  python -m chipiron.environments.morpion.bootstrap.launcher \
    --work-dir "$MORPION_WORK_DIR" \
    --pipeline-mode artifact_pipeline \
    --pipeline-stage growth
  sleep 2
done
```

#### 2. Dataset worker

Extracts supervised rows from saved tree snapshots.

```bash
while true; do
  python -m chipiron.environments.morpion.bootstrap.launcher \
    --work-dir "$MORPION_WORK_DIR" \
    --pipeline-mode artifact_pipeline \
    --pipeline-stage dataset_worker
  sleep 2
done
```

#### 3. Training worker

Trains evaluators and updates `pipeline/active_model.json`. Prefer a GPU.

```bash
while true; do
  CUDA_VISIBLE_DEVICES=0 python -m chipiron.environments.morpion.bootstrap.launcher \
    --work-dir "$MORPION_WORK_DIR" \
    --pipeline-mode artifact_pipeline \
    --pipeline-stage training_worker
  sleep 2
done
```

#### 4. Reevaluation worker

Uses the active evaluator to produce bounded reevaluation patches. Prefer a GPU.

```bash
while true; do
  CUDA_VISIBLE_DEVICES=1 python -m chipiron.environments.morpion.bootstrap.launcher \
    --work-dir "$MORPION_WORK_DIR" \
    --pipeline-mode artifact_pipeline \
    --pipeline-stage reevaluation \
    --reevaluation-max-nodes-per-patch 10000
  sleep 2
done
```

### Important config rule

Pass your intended runtime and dataset options on the very first launch, for example:

```bash
python -m chipiron.environments.morpion.bootstrap.launcher \
  --work-dir "$MORPION_WORK_DIR" \
  --pipeline-mode artifact_pipeline \
  --pipeline-stage growth \
  --max-growth-steps-per-cycle 1000 \
  --save-after-tree-growth-factor 2.0 \
  --save-after-seconds 3600 \
  --require-exact-or-terminal \
  --min-depth 2 \
  --min-visit-count 3 \
  --max-rows 100000 \
  --use-backed-up-value \
  --dataset-family-target-policy none \
  --dataset-family-prediction-blend 0.25
```

Fresh bootstrap-generated evaluator specs use one training epoch. The launcher's
default family and named family presets carry their own per-evaluator epoch counts;
the `MorpionBootstrapArgs.num_epochs` option applies only to the direct single-model
fallback. Explicit evaluator specs override either default. Once
`bootstrap_config.json` exists, its resolved evaluator epochs remain authoritative
for later workers and resumes.

For a managed run, follow the [lifecycle checks](../../../../../docs/morpion_run_lifecycle.md).
A legacy launcher option does not grant extra time or authorize a recipe change.

### Healthy pipeline signs

After startup you should observe:

- `growth` produces new `generation_XXXXXX/manifest.json`
- `growth` logs `training_export_mode`, checkpoint write format, latest runtime
  checkpoint path, and the selected tree export or sharded manifest path
- sharded exports log `[sharded-training-export] generation=... new_nodes=... reused_nodes=...`
- `dataset_worker` creates dataset rows artifacts
- `training_worker` periodically updates `pipeline/active_model.json`
- `reevaluation` occasionally creates and growth consumes
  `pipeline/reevaluation_patch.json`

Quick checks:

```bash
watch ls pipeline/
watch find pipeline -name manifest.json | wc -l
watch find pipeline -name '*claim.json'
```

### Where to place workers

* Growth worker: CPU-heavy and tree-memory-heavy; owns live tree/checkpoint
  mutation.
* Dataset worker: CPU/disk work; can run separately, ideally close to storage.
* Training worker: GPU-preferred; trains evaluators and updates the active
  model.
* Reevaluation worker: GPU-preferred when model evaluation is expensive;
  produces bounded patches and never mutates the checkpoint directly.

Example GPU placement:

* CPU node: `growth`
* CPU node or storage-close machine: `dataset_worker`
* GPU 0: `CUDA_VISIBLE_DEVICES=0 ... --pipeline-stage training_worker`
* GPU 1: `CUDA_VISIBLE_DEVICES=1 ... --pipeline-stage reevaluation`

### What each legacy worker does

* `growth`: loads/restores runtime, consumes a pending reevaluation patch if
  present, grows the tree, then exports checkpoint/tree snapshot/manifest
  artifacts.
* `dataset_worker`: finds the latest claimable pending dataset generation and
  extracts rows once.
* `training_worker`: finds the latest claimable pending training generation and
  trains/selects the active evaluator once.
* `reevaluation`: reads `pipeline/active_model.json`, reevaluates up to N nodes,
  and writes one singleton patch if no patch is pending.

### Coordination by mode

In the [queued mode](reevaluation_queue.py), multiple immutable chunks can await
acceptance. Growth commits a contiguous prefix and its cursor through the
receipt protocol. A pending queue file by itself cannot prove acceptance.

In the legacy singleton mode the worker writes one pending patch at a time to
`pipeline/reevaluation_patch.json`. If that file already exists, reevaluation
skips instead of overwriting it. Growth consumes the pending patch before tree
growth and deletes it only after successful application. If patch application
fails, the patch remains on disk for diagnosis and retry.

Dataset and training workers coordinate with claim files:
`pipeline/generation_XXXXXX/dataset_claim.json` and
`pipeline/generation_XXXXXX/training_claim.json`. Multiple workers should not
process the same generation concurrently, and expired claims can be taken over.

Training workers are monotonic by generation. Once a generation has been
started for training, older dataset generations are ignored by default.
`pipeline/active_model.json` updates are also monotonic and cannot roll back to
an older generation. Old dataset artifacts may remain on disk; pruning is
handled separately.

There is still only one live checkpoint/tree owner: the growth process. This
avoids multiple huge checkpoint copies while reevaluation produces bounded patch
artifacts.

### Reevaluation patch sizing

`--reevaluation-max-nodes-per-patch` is a requested ceiling, defaulting to
**10,000** nodes in the launcher. In queued mode, the worker uses
`min(requested_limit, recorded_queue_policy["chunk_rows"])`.
A newly configured queue defaults to **2,048** rows per chunk, so the default
requested limit does not make its patches 10,000 rows. Existing saved queue
policies retain their recorded values; changing a source default does not
migrate them. Without a queue, the requested limit applies directly.

A smaller request further bounds a queued chunk. Raising the request above the
recorded queue ceiling does not enlarge it. A finite pass or fewer eligible
nodes can produce a smaller patch; these limits do not guarantee a throughput.
See [queue policy](reevaluation_queue.py) and [worker selection](reevaluation_worker.py).

Cursor progress is accepted through the transaction and Growth receipt protocol;
a cursor projection or pending queue file alone does not establish acceptance.
See the [coordination rules](#coordination-by-mode) for queued versus singleton work.

### Active evaluator behavior

In the legacy artifact pipeline, Training can update
`pipeline/active_model.json`. In the current closed **scientific** pipeline,
accepted Training and Growth-owned model activation are distinct, and the sealed
committed evaluator is authoritative; `active_model.json` is a repairable
projection. Cursor behavior depends on the saved transaction schema.

- In rolling mode (schema 3), model changes preserve accepted traversal progress.
  A completed pass can contain work from several evaluators.
- On the non-rolling path, an incompatible active model resets the cursor.

See the [worker selection logic](reevaluation_worker.py) and the
[A → B → C regression test](../../../../../tests/environments/test_morpion_rolling_reevaluation.py).

### Legacy scaling pattern

It is safe to run multiple dataset workers and multiple training workers if
needed; claim files prevent duplicate generation work. Usually start with one of
each. Growth should normally be a singleton because it owns the live
tree/checkpoint. Reevaluation should normally be a singleton because of the
singleton patch file, though multiple reevaluation loops will mostly idle or
skip while a patch exists.

## Persistence stack

Runtime checkpoints and training exports serve different purposes:

* Runtime checkpoints are whole-runtime restore artifacts. They capture the full
  Anemone search runtime needed to resume growth, selector state, and backup
  state quickly and correctly.
* Training exports are dataset-oriented artifacts. They only need the training
  snapshot view of the tree, so sharding them avoids reserializing old node
  state after the first sharded generation.

This is why runtime checkpoints remain whole-runtime while training export is
sharded.

Historical measurements from the generation 138 profiling pass follow.

* checkpoint payload build: about `26.31s`
* checkpoint write: about `3.47s`
* total save: about `29.78s`
* blocked evaluation-payload reuse candidates: `231332 / 231332`

That profile identified cross-generation payload reuse as a possible optimization.
It would require a reliable change signal for the full serialized evaluation
payload. Recheck the checkpoint implementation before using these figures.

### Manual/debug stages

Manual stage commands are useful for debugging specific generations, but they
are not the recommended normal operator pattern.

```bash
# One local/debug mini-orchestrator pass: growth, then pending dataset/training
python -m chipiron.environments.morpion.bootstrap.launcher \
  --work-dir /path/to/run \
  --pipeline-mode artifact_pipeline \
  --pipeline-stage loop

# One dataset stage for a known generation
python -m chipiron.environments.morpion.bootstrap.launcher \
  --work-dir /path/to/run \
  --pipeline-mode artifact_pipeline \
  --pipeline-stage dataset \
  --pipeline-generation N

# One training stage for a known generation
python -m chipiron.environments.morpion.bootstrap.launcher \
  --work-dir /path/to/run \
  --pipeline-mode artifact_pipeline \
  --pipeline-stage training \
  --pipeline-generation N
```

`loop` is a one-shot sequential mini-orchestrator for a laptop/debug run.
`dataset` and `training` with explicit generations are for debugging a specific
generation. The production autonomous workers are `growth`, `dataset_worker`,
`training_worker`, and `reevaluation`.

### Artifact files to inspect

Inside `<work_dir>`:

* `pipeline/active_model.json`
* `pipeline/reevaluation_patch.json`
* `pipeline/reevaluation_cursor.json`
* `pipeline/generation_000001/manifest.json`
* `pipeline/generation_000001/dataset_status.json`
* `pipeline/generation_000001/training_status.json`
* `pipeline/generation_000001/dataset_claim.json`
* `pipeline/generation_000001/training_claim.json`

### Troubleshooting artifact-pipeline runs

* Reevaluation keeps skipping: check whether
  `pipeline/reevaluation_patch.json` exists. Growth may not be running, or patch
  application may be failing.
* No reevaluation patch is produced: check that `pipeline/active_model.json`
  exists and that at least one manifest has a usable tree snapshot.
* Dataset/training blocked: inspect the claim files. Stale claims expire by TTL.
* Patch too large: lower `--reevaluation-max-nodes-per-patch`.
* Growth fails on patch application: do not delete the patch immediately.
  Inspect logs and the patch content first.

### Dependency expectation

Chipiron must run with an Anemone version that provides
`anemone.value_updates.NodeValueUpdate` and
`TreeExploration.apply_node_value_updates`.

---

## Starting again safely

Keep the previous run directory intact, including failed attempts. Use
`start --mode fresh` in a new location for an independent run. Use the
[managed lifecycle](../../../../../docs/morpion_run_lifecycle.md) for a compatible resume.
A refusal calls for checking the recorded state and recovery procedure.

## Dashboard access

Use `chipiron-bootstrap use /path/to/run` and `chipiron-bootstrap` as described
above. The installed command opens the browser automatically; `--no-browser`
keeps it headless. No repository working directory or `PYTHONPATH` is required.

## 🧪 5. Run evaluator sanity checks

Use this when a bootstrap evaluator looks unable to learn from saved data. The
sanity check requires an existing tree export in `tree_exports/`.

```bash
python -m chipiron.environments.morpion.bootstrap.evaluator_sanity_check \
  --work-dir /path/to/run \
  --generation 1 \
  --dataset-mode terminal_path \
  --evaluator-name mlp_41 \
  --num-epochs 50 \
  --batch-size 32
```

Artifacts are written under:

```text
<work_dir>/evaluator_sanity/<run_name>/
```

Use `--run-name my_debug_run` for a stable output directory, or omit it to get a
timestamped directory.

Each run also writes `target_diagnostics.json`, which compares `direct_value` and
`backed_up_value` for the extracted rows with delta quantiles, histogram,
correlation, MSE, depth summaries, visit-count summaries, and worst deltas.

Exact/terminal-only overfit probe:

```bash
python -m chipiron.environments.morpion.bootstrap.evaluator_sanity_check \
  --work-dir /path/to/run \
  --dataset-mode bootstrap_like \
  --max-rows 200 \
  --require-exact-or-terminal \
  --evaluator-name mlp_41 \
  --num-epochs 1000 \
  --batch-size 200 \
  --learning-rate 0.001 \
  --no-shuffle
```

Fixed-tree fitted-backup probe:

```bash
python -m chipiron.environments.morpion.bootstrap.evaluator_fitted_backup_sanity \
  --work-dir /path/to/run \
  --dataset-mode bootstrap_like \
  --max-rows 200 \
  --max-backup-nodes 5000 \
  --backup-selection exact_terminal_plus_prefix \
  --evaluator-name mlp_41 \
  --num-iterations 5 \
  --num-epochs 100 \
  --batch-size 200 \
  --learning-rate 0.001 \
  --no-shuffle \
  --run-name fitted_backup_200x5_5k
```

This freezes one tree export, recomputes backed-up labels from exact/terminal
ground truth plus evaluator predictions, trains, and repeats. Watch
`mean_abs_target_change` and `max_abs_target_change` in `summary.json`; stable
backup targets are the convergence signal. `--max-backup-nodes` limits the
frozen-tree nodes used for prediction and backup, which keeps early diagnostic
runs cheap on large snapshots. `--backup-selection exact_terminal_plus_prefix`
keeps exact/terminal anchors even if they sit beyond the prefix; use
`--backup-selection top_terminal_paths --dataset-mode top_terminal_paths` to
focus the backup universe on the selected terminal paths.

---

## ⚠️ Known issues

### Inotify watch limit (Linux)

If you see:

```
OSError: [Errno 28] inotify watch limit reached
```

Confirm that this is an inotify resource limit before changing the host. A
read-only check of the configured watch ceiling on Linux is:

```bash
cat /proc/sys/fs/inotify/max_user_watches
```

This value is a ceiling, not a measurement of current usage. Persistent system-wide
`sysctl` changes are not a routine bootstrap step. Any host-specific adjustment
belongs to the system administrator after diagnosis, accounting for other users
and workloads.

---

## 🧠 Tips

* Keep runtime outputs outside the source checkout on an appropriately sized filesystem.
* Follow the run's recorded retention, recovery and provenance requirements. Preserve
  referenced checkpoints, models, origins and evidence; a fixed checkpoint count
  or file age does not establish that anything is removable.
* The dashboard reads from the same `--work-dir`
* The new dashboard entrypoint avoids relative-import issues with Streamlit

---

## 📁 Important directories inside a run

* `search_checkpoints/` → runtime snapshots
* `tree_exports/` → training trees
* `rows/` → supervised datasets
* `models/` → trained evaluators
* `latest_status.json` → dashboard state
* `run_state.json` → bootstrap state

---

## Inspect a managed workspace

```bash
chipiron-bootstrap status --work-dir /path/to/run
chipiron-bootstrap dashboard --work-dir /path/to/run
```

See [the operator choices above](#choose-the-operation-first) before starting
or resuming workers.

## Historical implementation notes

These delivery notes retain the terminology and defaults of their revisions.
Verify them against the current source before applying them to a managed run.

### B4 provenance contract and owned writes (C2/C3)

`prediction_lineage.py` defines the structural contract for the capsule-owned
direct-origin sidecar: interned write events, proven default/birth coverage,
sparse node overrides and exact patch dispositions bound to existing receipts.
It does not produce or authenticate Growth write evidence. Matching hashes and
successful structural validation do not authorize scientific admission.
Mixed evaluator origins pass this contract intentionally. Its optional homogeneous
claim check only rejects false declarations; it is not an activation or admission
prerequisite. The map stores current origins, not per-node history.

The explicit mixed-source discriminator is admitted only through authenticated
C3 evidence by the combined C6 readers. Dataset and model-target boundaries also reject B4 policy/lineage fields
attached to historical provenance, including legacy-target fallback attempts.
Historical sources and `backup_value` retain their original identities; absence
of new lineage is not evidence that their predictions were fully refreshed.
C6 integrates C4 rolling traversal, C5 mixed admission and fresh model-only
activation through the existing owners. Training acceptance and request creation
do not activate a model. Full refresh remains an explicit policy; new scientific
genesis uses model-only activation as described above.

C3 adds opt-in actual-write tracking through
`AnemoneMorpionSearchRunnerArgs(prediction_origin_tracking=True)` for a fresh
neural genesis, and `prediction_origin_runner=runner` at the existing genesis
publisher. `initialize_scientific_experiment(prediction_origin_tracking=True)`
composes those operations; model-only genesis and EMA enable it automatically.
Tracking cannot adopt a historical checkpoint. A tracked committed
head restores tracking automatically through the existing Growth session.

The runner observes Anemone's direct-value stores and native patch outcomes.
Equal-score predictions count as writes; protected certificates and certified
reuse never gain neural origins. External prediction writes clear the native
local evaluator stamp, whose counter is not a durable model identity. Native
propagation and exact-value protection remain unchanged. Unsupported numeric
recipes, unknown native skips, unobserved mutations and incomplete coverage refuse.

The same capsule seals `prediction_lineage.json`, current-origin evidence and
exact referenced patch bytes before the existing atomic run-state replacement.
The receipt prepared for this seal is the receipt accepted by the existing ledger;
there is no second acceptance journal. A checkpoint hash plus observation revision
prevents publication after unsaved writes. Cold recovery accepts only the committed
head and authenticates write-ID membership, scientific inventory and retained model
pins. The immutable `read_committed_prediction_origins(work_dir, record)` result
exposes `lineage`, `creation_generations` and `current_origins` for C5.

This supplementary evidence does not itself admit mixed training data or enable
progressive activation. C6 binds the header for combined rolling/tracked sources;
the separate genesis policy selects model-only activation. Neither asserts
complete-tree freshness. Current
maps and write evidence may require O(N) IDs and scanning; no performance or bounded
total retention claim is made. No per-node historical journal is recorded.

### Admitted Training coordination

The scientific launcher's Training worker reaches `training_publication.run_training`,
which remains the public Morpion facade. It delegates admission-scoped execution to
`chipiron.bootstrap.attempts.run_attempt`: resolve an accepted/no-work result, or
compute privately, publish and accept before leaving admission. The in-memory
`Resolved` and `Pending` tags add no artifact schema or scheduling policy.

Morpion retains its generation pin, claim release, short ownership fences, candidate
recipes and independent accepted lineages, including losing candidates. Its round
timer still starts before configuration/admission and finishes at Training status
construction, before publication/acceptance; execution provenance is unchanged.
The computation callback keeps the existing imports outside that timed interval.
Training acceptance does not activate a model. Growth's learning barrier,
asynchronous reevaluation and explicit/opt-in activation remain unchanged.

The core owns no value semantics: Morpion supplies maximum backup, targets,
certainty, candidate comparison and refresh validation. D1 runtime capability
checks and dynamic delegation stay at the existing adapter boundaries. The
canonical scientific-launcher cycle test exercises two accepted rounds, losing
candidate continuation, accepted retries, activation and subsequent search through
the real coordination function.

### Explicit bounded asynchronous Growth

Fresh continual experiments may opt in with `--growth-lookahead-cycles L` on
`--scientific-operation prepare-continuous` (with `--scientific` and
`--automatic-activation`). The persisted `bounded_growth_window_v1` policy requires
positive L, equal Dataset/Training publication cadences, and closed sharded exports
every ordinary Growth cycle. Use the existing monitored `run-continuous` launcher.
The absent option retains historical barrier behavior and configuration identities.
An existing experiment cannot adopt this policy or change L on resume.

One source publication is reserved atomically with its Growth commit. Dataset and
Training use that immutable source while Growth commits at most L more ordinary
cycles under the incumbent. The fixed gate waits outside Growth ownership for
accepted learning. An early result still waits for the gate. Retention or full
synchronous activation resolves this single round before another source is
reserved. Activation/drain publications do not consume ordinary-cycle lookahead;
intermediate eligible cuts are recorded as skipped, never queued or silently
substituted. Training acceptance remains distinct from activation; every candidate
retains its own accepted weights/Adam lineage, including losing candidates.

The scheduling state lives in `run_state.json`'s `learning_window_v1` metadata,
bound to the immutable config by a version-2 continual context. Existing accepted
Dataset/Training references and activation receipts remain their authorities.
Atomic activation closes the slot in the same publication commit. Restart does
not reset lookahead or budgets. Input capsules remain conservative retention roots.
Claim expiry alone never authorizes another computation: stale claim takeover
requires evidence that the previous local worker session is empty, or that the
same host has rebooted. Unknown evidence refuses automatic retry. In particular,
a surviving worker shell or orphaned candidate child can require the existing
supervisor's bounded shutdown before retry. No additional process killer is added.

This policy can overlap useful search with Dataset/Training, but changes scientific
tree/data/model trajectories. It does not promise a speedup. Full refresh still
holds Growth ownership, and checkpoint/export costs remain. Device/thread/training
recipes and resource budgets are unchanged. Use J1's read-only performance report
for observed overlap, waiting and incomplete attempts; its span is not a proven
causal critical path. Background candidate inference preparation, multi-round
queues and persistent live runtimes are outside this policy slice.

### Ready-result bounded Growth (fresh opt-in)

Use `--ready-growth-max-cycles H` instead of `--growth-lookahead-cycles L` when
preparing a **new** monitored continual experiment. The options are mutually
exclusive; H must be a positive integer. The same automatic-activation, equal
Dataset/Training cadence and closed sharded publication requirements apply.
Neither historical default behavior nor the existing fixed-window format changes.
The new policy cannot be adopted by an existing workspace or changed on resume.

The `ready_bounded_growth_window_v1` policy reserves one source and permits at
most H ordinary committed cycles after it. Accepted Training is resolved at the
next owned boundary, even before the cap. A private or merely published proposal
is not ready. If Dataset/Training is late, Growth waits outside ownership at the
cap. An already owned cycle finishes before Training can commit acceptance;
Growth rechecks acceptance under ownership after its preliminary activation check.
Resolution releases/reacquires the existing ownership seam without nested locking.
Retained candidates close the slot too; acceptance does not force promotion.

For example, source cycle 10 with H=4 and acceptance visible at boundary 11
resolves at 11. Fixed L=4 waits to 14. If learning is still unaccepted at 14, both
policies stop admitting Growth there. H measures ordinary cycles, not publication
generations, nodes or seconds. Increasing steps per cycle changes the effective
work and age bound. Repeated legitimate incumbent wins may leave weights old;
the policy never promotes a worse candidate merely to reset weight age.

The new state is `learning_window_v2`, with a version-3 continual context and a
schedule hash. Its active slot binds source publication/descriptor, source cycle,
`limit_cycle`, incumbent and window sequence. Compact `decisions` live in this
same committed metadata: one per ordinary publication or resolution, bounded by
publication history plus completed windows and persisted no-save Growth cycles,
never one per poll. A no-save Growth attempt keeps the existing cycle counter and
head publication; its decision records that persisted boundary without inventing
a new scientific publication. They record
pre/post cycle, parent/current publication, reserved source (null before one is
reserved), accepted Training reference observed and action. Completed windows
retain the accepted result and retain/activation reference. Timing logs are not
authority. This history reconstructs committed admission order; it does not promise
bitwise replay across different worker completion times or hardware.

The existing RAM floor and monitored stop/resource budgets still take precedence.
Restart does not reset H, claims, counters or accepted effects. Active sources
remain retention roots; independent candidate weights/Adam parents, claim/session
quiescence, exact accepted retries and old-model patch-drain recovery are unchanged.

This scheduling choice changes tree/data/model trajectories and may increase
refresh frequency. No speed or score benefit has been demonstrated. Activation
still holds Growth ownership for the complete synchronous refresh, certificate
checks, backup/selection rebuilding and checkpoint/export. Latest-ready Dataset
queues, background candidate prediction, retained live trees and preparation-cache
changes are separate work. Compare valid certified score versus elapsed time;
CPU/GPU utilization and host overlap alone do not establish useful throughput.

## Terminal checks during evaluator updates

Terminal checks delegate to Atomheart's short-circuit legality predicate. They
still inspect the actual board and rules, including when a cached terminal flag
is incorrect. Symmetry-reduced legal-action counts and heuristic scores are
unchanged. Evaluator installation still performs the full canonical refresh,
backup, certificate checks and selector rebuild under Growth ownership.

### Monitor accounting at shutdown

The continual monitor checks elapsed limits after process/resource sampling and
the committed-state read. A deadline crossed during these reads keeps the existing
global-time precedence; later cleanup does not relabel an earlier stop decision.
Persistent job timestamps are checked against a clock read after their status
record, so a concurrent update is not mistaken for a future clock. Missing,
invalid, stale idle and stopped records still use conservative process lifetime,
measured from Linux start ticks and BOOTTIME rather than adjustable Unix time.
These operational checks do not change job/run budgets or scientific authority.

Value-only Growth stops polling for another job once the original finalization
reserve is reached. If finalization itself crosses the hard deadline, its typed
pre-commit rejection leaves the previous authority intact; the Growth CLI exits
normally and the native monitor still authenticates the actual endpoint. Other
publication errors remain failures. No deadline is extended and no uncertain
commit is retried.

### Exact feature candidate enumeration

Handcrafted feature candidate lines are enumerated from occupied integer points,
then sorted into the original direction/x/y order. All candidate fields, numeric
legal-action counts, feature tensors and scalar inference remain unchanged. The
per-direction temporary count table has at most five starts per occupied point;
no state or prediction cache persists. Direct inputs outside the codec's plain
integer-pair frozenset retain the original bounding-box scan and its errors.


Activation phase observations use the existing post-run report and optional
`activation.phases` sidecars (at most 64 rows / 64 KiB per admitted invocation).
They separate initial/post-drain restore and preflight, patch application, each
checkpoint/export/commit, and cleanup outside the original activation total.
The original total and descriptor refresh observations retain their scopes;
children are not added to parents. Request/process/source/model/publication IDs
join the evidence. Missing clocks and observer errors remain explicit.

These host-only observations do not synchronize devices or change activation
policy. Uncommitted failures, rejected requests and exact retries emit no new
sidecar. After a known durable commit, cleanup failure can emit a committed
scientific outcome with a failed function outcome and a missing total interval.
Metrics/sink/logger errors cannot mask computational errors. No sidecar confers
scientific authority; exact low-level ownership correlation remains unavailable.

### Historical continuous contract foundation (2026-11-12)

> **Historical scope notice:** The text below records the original pure
> transition-only phase at `63dc4cad`; its future-work and launcher-refusal
> statements describe that revision. Since then `bounded_continuous_v1` has
> acquired authenticated Dataset/Training/publication wiring, a separately
> bounded pilot and the integrated J5 reliability fixes. It remains
> the coordinator used by fresh automatic scientific preparation. Activation policy
> is separately sealed at genesis. See the
> [current source map](../../../../../docs/architecture/morpion_bootstrap_runtime_map.md)
> and [continuous coordination contract](../../../../../docs/morpion_continuous_coordination.md).

`continuous_contract` holds strict frozen v1 wire records; `continuous_transitions`
proposes the Dataset EXTRACT → accepted PREPARE → complete READY → admitted Training
path. `initialize` returns a context-bound `Frame`; each operation requires an
explicit expected `Boundary` and returns `Change` or finite `NoWork`. Coalescing
returns a mandatory `Displacement` receipt obligation and never slides oldest
learning debt. `encode_record`/`record_ref` describe canonical proposed bytes;
they do not write files or authenticate a reference. Empty held-out validation,
stale data, occupied slots and unsupported frozen-head disposal cannot silently
admit Training. Candidate parents bind in the Training Job, not preparation.

A future single owner must authenticate source/accepted publications, actual bytes,
claim fencing, parent freshness, budgets, common validation population, leases and
session status; publish records then join returned state and receipt changes in
ONE durable save. Both model-dependent comparison and activation payload validation
remain deferred. Retirement, claim takeover, Training acceptance, promotion,
stop/resume/fork wiring and all J4.1 prepared-input IO are also still required.
The current launcher/configuration dispatch continues to reject this policy; no
CLI, global guard change, new tree owner or continuous execution is provided.


### Managed reader caches and temporary storage

The native resource monitor creates each session below
`<work_dir>/resource_monitor/scratch/` on the workspace filesystem. It sets
`MORPION_SCRATCH_DIR`, `TMPDIR` and `SQLITE_TMPDIR` before spawning the supervisor
and Python children. Managed readers reject missing routing, cached Python temp
defaults elsewhere, SQLite directory overrides, symlink escapes and unwritable
storage. Set placement through the managed launcher; changing environment variables
after Python or SQLite initialization is insufficient.

Scientific CLI invocations share one private reader-cache scope, including nested
Growth, rolling-prefix and Dataset publication validation. Persistent workers keep
their existing source/job scopes and close readers before retiring those scopes.
An explicit `--reader-cache-dir` in a managed process must remain inside the
workspace on its filesystem; the caller retains its lifecycle ownership. Independent
unmanaged library callers retain their ordinary explicit/default cache behavior.
Enabled evaluator-input, state-split and shared-preparation cache directory overrides
must also remain inside the accounted workspace. This does not enable these caches.

The native sampler counts named files (including builders and SQLite sidecars)
and open unlinked files held by its already-owned processes. Physical allocation
is deduplicated by device/inode. Native scratch, including retained interrupted
sessions, is a subset of workspace usage: do not add it again to physical usage.
Explicit publication-local validation caches count in their containing workspace;
SQLite TEMP files use session scratch. Existing reservation accounting continues
to reserve future output/preparation bytes, subtracting materialized data; native
scratch reduces remaining preparation capacity. Reader build admission checks the
filesystem free-space floor plus outstanding reservations and commit headroom.

These are sampled limits and admission checks, not filesystem quotas. Concurrent
allocation and short peaks can exceed the last observation. File-descriptor sampling
runs only at the existing monitor cadence, not at graph or rollout decisions.
Monitoring permission failures refuse rather than silently omit held files.
If FD access remains denied after the existing shared 50 ms/10-retry allowance,
the original exception includes the PID, observed state/start ticks, sampler
identity and workspace. Denied process-state access explicitly leaves death
unconfirmed. Check procfs/ptrace access for that managed owner; do not treat an
unreadable live process as zero usage or extend resource credit to retry it.
Shutdown removes only the current native session after proving its processes dead;
earlier sessions and caller-owned caches remain accounted and retained. An operator
must review retained usage and remaining reservations before a new launch or resume;
neither operation renews an allowance or authorizes historical cache cleanup.

### Accepted Dataset preparation (operational, opt-in)

`CHIPIRON_SHARED_PREPARATION=1` now permits a monitored Dataset worker to prepare
its accepted rows for the existing supported serial flat+relational cohort. The
same eligibility/recipe helper is used at Training. Unmonitored/default-OFF or
unsupported invocations retain private attempt inputs. No continuous scheduling
option is enabled and no parent is captured during CPU preparation.

A separate `prepared_dataset_v1` run-state entry reserves at most two operational
roots. Scientific Dataset acceptance and initial intent share the existing owned
save. Bulk row copying, I5 construction, hashing and artifact waits run outside
Growth ownership. Rows are finalized at
`pipeline/prepared_inputs_v1/<accepted-descriptor-sha256>/rows.jsonl` BEFORE I5
binds its native path; producer native ownership closes before COMPLETE commits.
Training admits normally, then borrows only that Dataset's compatible COMPLETE
record under a newly acquired process-local native lease. The lease covers all
candidate readers, diagnostics and incumbent comparison. No prediction is cached.

The operational descriptor binds existing accepted/source, workspace/configuration,
recipe and all five native files. It reuses J4.0a Accepted/Ref/Context validation;
Context policy hashes the existing schedule (or null). It supplies no invented
continuous cycle/epoch and does not instantiate the future continuous Ready/Source
contract. Future dispatch must obtain genuine publication annotations separately.

Original monitored job/claim deadlines survive recovery. TTL alone never proves
process death; takeover uses existing local session quiescence evidence and an
artifact lease. Replaced Dataset/Training claims fence late work. Native-consumer
mode refuses any rebuild. Missing/incompatible pre-consumption inputs may retire
and use the private reference path only after resource release; corruption during
consumption fails the attempt. No silent substitution follows a consumed input.

Reservations include stable rows, native staging/export and the currently retained
other root, under the smaller existing native/run scratch caps. Enabled prior-input
reuse reserves its configured upper bound once, with its existing native coexistence
checks retained. A small metadata rewrite allowance stays reserved. Capacity and
free-space refusal never truncates scientific rows. Live readers/builders provide
backpressure rather than unaccounted private fallback.

Retirement takes nonblocking artifact and native ownership, durably records a
RETIRED disposition before unlinking only operational rows/tensors, and retains
lock inodes plus descriptor/manifest/split evidence. Accepted scientific rows,
models and history remain roots. Accepted Training replay does not need retired
operational tensors. Managed close suspends unfinished preparation and releases completed input
consumption after existing native quiescence checks; original allowances remain. Fork checks reject unsettled
operations, and fresh fork genesis does not import this operational authority.


### Mixed-source Dataset and Training (C5 integrated with actual C3 evidence)

The explicit `mixed_search_targets_v1` source policy uses the C2
`anemone-values-mixed-direct-lineage-morpion-1` discriminator on both the closed
scientific header and committed scientific identity. It binds C3's compact
current-origin sidecar and separate actual-write evidence. Historical headers,
Dataset versions, confidence rules and target selection keep their existing meaning.

Mixed scientific snapshot readers call C3's `read_committed_prediction_origins(work_dir, record)`
and check the complete scientific creation/direct-estimate inventory. Missing C3,
uncommitted sources, missing evidence and contradictory per-node assignments refuse.
A caller-supplied origin set or a model activation request is never authentication.
The serialized interned origin distribution describes all direct predictions in
the source, not just the extracted rows or progress through a rolling pass.

Explicit direct targets carry their direct write origin; tree and tree-derived
effective targets describe derived search values of the sealed snapshot. Direct
and effective certificates retain their native certainty and acquire no neural
origin. Family adjustment preserves raw provenance and its existing heuristic
certainty rules. No scalar, split, optimizer, schedule or scientific recipe changes.

Existing Dataset publication and recovery compare mixed row contracts/origins to
that authenticated source. Existing extraction and cache identities include the
source metadata. Training records each mixed round's Dataset/source binding while
retaining candidate-specific parent bundle, weight and Adam checks. A later source
may have different proven model origins without requiring evaluator activation or
forcing every node to the newest model. Target-policy compatibility still applies.

`bind_mixed_closed_source` is a private publication handoff, not an opt-in switch:
C6 invokes it after C3 prepares actual write evidence and before closed-export
validation and the existing capsule seal/commit, preserving the writer manifest hash. C5 introduces no activation mode,
worker, Training implementation or fabricated production evidence. Before enabling
this path, C6 must validate actual C3 Growth writes through mixed Dataset creation,
acceptance/recovery and Training continuation, including crash/retry boundaries
and the C4 rolling-source retention contract.

Tracked EMA (`0 < alpha < 1`) records a versioned blended origin, its last
accepted arithmetic step and cumulative observation count. Same-weight revisits
do not add weight; the existing cursor still advances. Full refresh explicitly
resets the estimate, while model-only activation preserves it. See
[the EMA audit and validation protocol](../../../../../docs/research/tracked_ema/README.md)
for authentication, retention limits, external checks and experiment gates.


### Soft publication batches

The artifact pipeline supports explicit `--growth-batch-new-nodes` and
`--growth-batch-seconds`; both are disabled by default. Combined with the existing
`--max-growth-steps-per-cycle`, they yield after the first complete-step boundary
that reaches a target or requires earlier feedback. They never truncate an ordinary
rollout; original hard resource limits remain separate. Completed batches use the
existing durable publication path, including search work that creates no new nodes.

See the [batching and recovery contract](../../../../../docs/research/morpion_activation_runtime_lifecycle.md#explicit-soft-growth-batches-local-implementation)
for boundary evidence, deterministic alternatives and learning-cadence implications.
The proposed B2 values are review parameters, not an activated scientific recipe.


### Value-only natural rollout admission

Fresh value-only rollout support is an explicit mode, separate from comparative
action collection. See the [complete contract](../../../../../docs/research/selective_action_comparisons.md#explicit-value-only-natural-continuations)
for complete initial admission, original managed resource limits, compact outcome
provenance and passive K64 observations. Existing finite recipes and scientific
defaults are unchanged. A new dependency release, installed acceptance and an
explicit fresh launch approval are required before scientific use.
