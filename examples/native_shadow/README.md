# Experimental native Morpion shadow

This source-only example runs the **actual Chipiron Growth runner** beside native
Anemone. Python owns the observations, exact-value policy and EMA. Native Anemone
owns its independent graph and backup. It cannot publish a scientific result:
the example has no production run-state, accepted model, mailbox or publication
entrypoint. Ordinary Chipiron installation does not load this code or require Rust.

From this Chipiron checkout, using the existing compatible CPU environment and an
already built optional extension:

```bash
PYTHONDONTWRITEBYTECODE=1 \
PYTHONPATH=src:/path/to/anemone/src:/path/to/coral/src:/path/to/atomheart/src:/path/to/valanga/src \
python -B -m examples.native_shadow.run \
  --anemone-source /path/to/anemone \
  --extension /path/to/anemone/bindings/python/target/release/libanemone_native_consumer.so \
  --output /new/private/shadow-case \
  --variant 5D --model transformer --opening selective_natural
```

The output directory must be new. Models contain deterministic synthetic weights,
created through the maintained model factory and saved/loaded with the actual
Chipiron bundle code. No historical experiment or trained model is read.
The CLI fixes CPU inference to one thread and the existing strict-math profile.

The ordinary reference path calls inherited `load_or_create`, `grow`,
`switch_model_evaluator` and `apply_reevaluation_patch`. The small construction
subclass supplies an explicit 5T/5D root and controlled action/RNG inputs. It does
not implement selection, expansion or backup. Both all-child opening and an
actual value-only selective rollout use Chipiron's existing configuration,
resource owner and outcome collector.

Controlled comparisons use canonical-parent representative **birth ordering**
and three recorded typed random tapes. ONE_PLY consumes its instruction inventory
in reverse order; its comparison inventory therefore compensates explicitly.
These are not ordinary independent seeded trajectories. Default production
ordering and scientific behavior remain unchanged. The native peer reconstructs
the first physical discovery frame, verified against the actual Python node.
Topology, decisions, ordering and certainty compare exactly. Cross-language
binary64 graph scores use the existing R8 absolute tolerance of 1e-12; raw input
tensors/prediction windows and within-owner checkpoint digests are exact checks.

The comparison covers model-only activation without changing stored values,
genuine direct-score EMA with alpha 0.1, repeat suppression, stale model rejection,
and cold continuation through two subsequent expansions. Decreases are mandatory
for linear/MLP models. A separate four-point reference case retains terminal
certificates while refreshing an estimated direct value beneath a complete exact
tree. The linear all-child case also patches shared positions and compares every
node's direct/tree/effective values and incoming parents.

`GrowthPredictionOrigins` performs the real observation planning, suppression and
disposition checks; `prediction_ema.blend_value` and production patch application
own arithmetic. The bridge receives only accepted **already scaled binary64**
direct values, with epoch/generation fencing. It never performs EMA or invents a
scientific observation identity.

The source-overlay donor is not the qualified installed scientific package set.
Production scientific finalization correctly rejects that dependency contract.
The example therefore stores explicitly **unaccepted shadow events**, reusing the
existing origin constructor and receipt/EMA validators. It does not weaken the
production guard or claim authenticated scientific provenance. Shadow JSON uses
its own versioned envelope plus the actual Chipiron/Anemone graph codec, preserved
RNGs and observer fields. This is graph/observation continuation, not a Bootstrap
complete recovery cut, model optimizer recovery or production adoption.

For performance comparison, `NativePeer(..., native_features=True)` accepts only
the shipped handcrafted41/core20 and default entity25/relational25 schemas. It
feeds owned contiguous buffers directly to the **same loaded regressor**, with
the same scalar call shape. Nondefault entity schemas are refused. No inference
framework or alternate model implementation is introduced. Python conversion,
inference and native phase counters remain separate; geometry mode is the
reference default. Scalar and batched inference are distinct numerical profiles.

`ControlledRunner` and `Shadow` accept an explicit `max_nodes` (default 10,000,
maximum 100,000), and bind a branch budget of ten times that capacity. The native
peer retains explicit graph and snapshot bounds; larger capacities opt into the
reviewed 256 MiB native snapshot ceiling. These bounds do not authorize a larger
measurement. The benchmark owner must separately enforce the approved aggregate
time, RSS and output allowance. For timed Growth, call the inherited
`runner.grow(batch_steps)` and finalize once, excluding per-step diagnostic
comparison exports; include that finalization and recovery in reported totals.

The maintained scale driver uses actual Growth, model-only activation, up to 512
real EMA observations, settled checkpoints and two subsequent cold decisions:

```bash
python -B -m examples.native_shadow.scale \
  --anemone-source /path/to/anemone \
  --extension /path/to/libanemone_native_consumer.so \
  --output /new/private/scale-case --target 1000 \
  --variant 5T --model linear --opening all_children --max-seconds 120
```

Use the same explicit source environment as above and separately authorized
external CPU/RSS/output supervision. `--native-features` is enabled by default;
`--no-native-features` retains the geometry reference. Targets are 1k/10k/100k,
subject to complete admission; report actual attained nodes. A zero-node addition
can still open edges to existing transpositions. The CLI does not treat it as
terminal exhaustion. The consolidated implementation, measurement and adoption
review is Anemone's `docs/native_readiness.md`, linked from its native learning path.
Paired 10k and independent near-100k evidence are deliberately distinct. No
scientific provenance or complete Bootstrap recovery qualification is claimed.

Focused tests remain opt-in:

```bash
ANEMONE_NATIVE_SOURCE=/path/to/anemone \
ANEMONE_NATIVE_EXTENSION=/path/to/built/libanemone_native_consumer.so \
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
PYTHONPATH=src:/path/to/anemone/src:/path/to/coral/src:/path/to/atomheart/src:/path/to/valanga/src \
python -B -m pytest -q -x --no-cov tests/environments/test_native_morpion_shadow.py
```

Without the explicit source/extension paths, ordinary Python tests skip these
experimental checks. The example reuses Anemone's existing comparison helpers;
its `support.py` only adds that explicit development source to Python's import
path. It installs no packages and modifies no environment.


## Detached observations (R21)

`observations.NativeObservations` adapts bounded native reads to the existing
`TrainingNodeSnapshot` / Dataset source contracts. It retains an ordered ID list
and one current value-contract row, not Python search nodes or a second graph.
The existing compact sampler still owns canonical population selection and
reachable-descendant labels. It reconstructs only one physical state at a time
and rereads the selected cohort. A changed native source fence refuses the input.

The native bridge supplies direct/tree/effective values, certainty, first-discovery
frames and ordered edge witnesses. The adapter preserves Python's sorted child
ID multiplicity for parallel edges and its legacy terminal-birth opening flag in
the scientific value contract. Native structural completeness is unchanged.
H's `search_backend.py` remains the shared operation/DTO contract; this Morpion
projection adds bounded population windows, not a competing Bootstrap backend.

`GrowthPredictionOrigins` also accepts explicit detached direct-write receipts.
An epoch and persistent prediction revision distinguish an equal-value write
from no write. The same application EMA planner, repeated-observation policy and
exact-value predicate serve both representations. Cold rebinding requires an
externally authenticated complete inventory and a fresh epoch; it grants no
scientific acceptance. Python's existing object-identity audit remains intact.

The source-only learning example uses a separately identified experimental
producer under the shared origin-event builder. Production producer checks and
production readers retain their exact installed-dependency guard. These
experimental events cannot qualify a production capsule.

Focused checks: `test_native_morpion_observations.py` compares actual Python and
native 5T/5D projections (set both `ANEMONE_NATIVE_EXTENSION` and
`ANEMONE_NATIVE_SOURCE`); `test_morpion_prediction_observations.py` covers direct
receipt, EMA, stale/repeated and recovery boundaries without loading Rust.

## Isolated real learning cycle (R22)

With the same explicitly selected source imports and built optional extension as
above, run:

```bash
python -m examples.native_shadow.learning_cycle \
  --anemone-source /path/to/anemone \
  --extension /path/to/libanemone_native_consumer.so \
  --output /new/development/output \
  --variant 5T --opening selective_natural
```

This invokes the existing compact canonical Dataset sampler, D supervision,
`train_and_select_evaluators`, held-out incumbent comparison, actual Adam training
and application EMA 0.1. It trains two linear candidates for two epochs each.
Each candidate continues its own weights and Adam state in the second round,
including the losing candidate. Morpion's existing round/candidate seed reset
policy is retained. It does not import Integer's different RNG continuation rule.

One native graph supplies the observations. No Python search nodes are rebuilt.
Eight Growth operations precede learning; four follow it. Model-only activation
keeps existing direct values; reevaluation subsequently updates eligible values.
The selective profile also supplies real terminal records through the existing
certificate decoder. Record files remain in this explicit development directory;
no global leaderboard is written.

A settled cut retains one native snapshot, direct-write receipts, origins,
provenance, process RNG state, exact model/Adam/Dataset/record artifact hashes and
actual imported source/binary/numerical identities. A new process restores that
cut with a fresh public graph epoch and repeats the next Growth and learning
round. The witness compares graph observations, recommendations, ordered decoded
Dataset contents, candidate weights and Adam histories. JSON metadata key order
is not scientific identity; each persisted artifact still retains its exact
byte hash. Missing artifacts, source changes and unsettled cuts are refused.

A separate counterfactual keeps the pre-learning model and RNG state and reports
whether the next four selections differ. A finite horizon may retain the same
choices despite nonzero numerical updates; the receipt reports that explicitly.

This is composition of real computational stages, not the production continuous
scheduler, acceptance ledger or certified publication path. It creates no live
run-state, never registers a backend and cannot activate production search. The
ordinary Python backend and dependencies are unchanged. `result.json` includes
stage timings as development evidence, not a statistically qualified speedup.

## Controlled learning comparison (R23)

```bash
python -m examples.native_shadow.learning_compare \
  --anemone-source /path/to/anemone \
  --extension /path/to/libanemone_native_consumer.so \
  --output /new/development/comparison \
  --variant 5T --opening all_children
```

Use the source imports, existing environment and externally authorized resource
limits described above. `--opening selective_natural` exercises terminal records;
`--variant 5D` selects the disjoint rule. Each backend runs in a separate process,
then a second process restores its settled cut and repeats Growth and the next
learning interaction. Python supplies typed decision tapes for native replay.
This is a controlled comparison, not equivalence between independently seeded
searches. Neither backend creates a second graph.

Both call the same application Dataset, two-candidate Training, comparison,
activation, EMA and origin finalization functions. Python uses its actual runner
and compact population source; native uses bounded observation windows. Timings
include finalization, certificate extraction, checkpoint closure and recovery.
Full graph diagnostics are separately timed. Process wall time includes imports
and diagnostic output; peak RSS includes Torch and diagnostics and is not graph
metadata memory. The small default workload is a functional, inexpensive
comparison, not a statistically qualified application-scale benchmark.

`comparison.json` requires matching topology, physical Dataset frames, ordered
samples, descendant-derived supervision, confidence, partition membership,
values, candidate weights/Adam, selection, certificates and origin meaning.
The original evidence retains actual producer/model/checkpoint hashes. The
comparison translates model artifacts to their exact weight hashes and compares
origin kind/numerical recipe/creation generation per node. Backend-specific source
and event hashes cannot be identical. Dataset extraction hashes are verified
against their complete original metadata before comparison. The validation
population hash also contains backend-local origin indices: each original hash
is verified with the production splitter before comparing exact held-out indices
and resolved scientific row content. Native-only edge witness metadata is compared
through graph diagnostics instead. Scores, targets, confidence and supervision
use the inherited R8 absolute tolerance `1e-12`.

A failed comparison retains every worker log and artifact. `--compare-only`
rechecks existing evidence without running Growth or Training. Source or artifact
changes still refuse checkpoint restoration. Cold recovery is an explicitly
experimental format, not admission to the production continuous scheduler.

The bounded R23 witness reached 241 nodes (5T all-child) and 679 nodes (5D
selective). Both backends matched two learning rounds, per-candidate Adam steps
`0 → 6 → 12`, cold next learning and exact candidate weight/optimizer hashes.
5D retained 8 then 12 terminal records and exercised a decreasing EMA update.
The measured maximum score/target difference was zero. One 5D second-round
validation hash differed solely through the origin-index representation above.

Single-sample Growth speedups were 8.03× and 10.49×; complete computational
stages including certificates/checkpoint/recovery improved only 1.40× and 1.64×.
Torch Training and Dataset work remain major costs, with no meaningful process
RSS reduction at this scale. Full timings, source identities and production
adoption limits are maintained in Anemone's `docs/native_readiness.md` R22–R23
section. This evidence does not qualify production acceptance, application-scale
learning, Transformer training or cross-backend checkpoint migration.

The consolidated [production-readiness assessment](../../docs/architecture/native_morpion_backend_readiness.md) distinguishes demonstrated learning/search behavior from remaining live acceptance, recovery, scale and packaging work.
