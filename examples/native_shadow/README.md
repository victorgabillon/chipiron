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
