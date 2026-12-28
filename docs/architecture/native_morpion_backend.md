# Optional native Morpion Bootstrap backend

Python remains the default. The native backend uses one Rust graph inside the
existing Morpion runner factory; Dataset, Training, Reevaluation, activation,
scientific acceptance and global recovery remain owned by the existing Python
application. Native Valanga, Atomheart and Anemone require neither Python nor Torch.

## Selection and compatibility

Select `--search-backend rust` explicitly on a fresh ordinary launcher recipe,
with a finite `--max-tree-nodes` bound. Canonical recipe arguments follow the
operator's `--` separator. A review-only plan is:

```bash
chipiron-bootstrap start --work-dir /path/fresh-native \
  --cluster-script /path/morpion_cluster.sh --dry-run -- \
  --search-backend rust --training-device cpu --max-tree-nodes 10000 \
  --live-checkpoint-seconds 3600
```

This is a plan command, not authorization to execute a scientific run.
The canonical launcher records `search.backend=rust` and `native-v1` runtime
checkpoints. Omitted Python selection retains the historical canonical JSON and
configuration hash. Recovery reads the saved backend; changing it is refused.
There is no automatic search fallback.

Set `ANEMONE_NATIVE_EXTENSION` to an existing optional bridge built with the exact
Python interpreter used by the application. No installation or build is triggered
by ordinary Python use. Anemone's native consumer guide gives the offline build:

```bash
PYO3_PYTHON="$APPLICATION_PYTHON" cargo +1.99.0 build \
  --manifest-path bindings/python/Cargo.toml --release --offline --locked --jobs 1
```

The initial application profile supports standard rooted Morpion 5T/5D,
Linoo complete all-child openings, scalar Python/Torch inference, model-only
activation, queued reevaluation and positive EMA. Native capacities remain bounded
at 100,000 nodes, 1,000,000 edges and 256 MiB snapshots (the application defaults are 10,000 nodes, 100,000 edges and 16 MiB).
Selective scientific rollout evidence, actor comparisons, Python state eviction,
recursive Python graph profiling and full-refresh activation are not admitted by
this profile. Unsupported recipes fail before fresh workspace creation.

The bridge's native contiguous buffers are used for their exact supported
handcrafted/entity schemas. Other supported Python model inputs use physical-frame
geometry and the existing Python evaluator. A candidate may change input schema:
the explicit evaluator/input binding fences old requests and preserves existing
values; it does not refresh them implicitly. Scalar and batch numerical contracts
are distinct. A shared seed across languages does not create a shared trajectory.

## Scientific observations and authority

`runtime/observations.py` projects either backend through the existing compact
sampler. Python retains one node index per captured population; native reads are
bounded and fenced by graph epoch/revision. Dataset and reevaluation share that
capture. Reevaluation requests physical states without adjacency. Dataset retains
ordered identities, parallel-child multiplicity, unique parents, value slots,
certainty, opening completeness, canonical quotas and descendant-derived targets.
There is no reconstructed Python search graph or per-operation full graph archive.

Native direct-write revisions feed the existing `GrowthPredictionOrigins`, EMA,
exact-value protection and repeat/stale checks. Producer identity authenticates
Python sources, codec/API definitions, native contract and actual optional binary.
Example-only experimental receipts do not qualify accepted application evidence.
The live owner finalizes observations before acceptance, then advances accepted
state through its existing source-fenced authority.

Native birth observations enter the existing independent certified-record archive
before another search step. They do not authorize a scientific result. Cancellation
is checked between bounded atomic openings and the original finalization deadline
still applies; a Python callback cannot interrupt arbitrary Rust instructions.

## Recovery ownership

A native runtime checkpoint contains `graph.native` and `owner.json`. The latter
binds backend/recipe, input mode, binary/model identity and RNG profile. The native
snapshot retains graph topology, parallel edges, all parents, value evidence,
selector state, direct-write revisions and random streams. Restoration obtains a
fresh public epoch and resumes the saved streams rather than reseeding them.

These files are dependencies of the existing global cut. The application still
owns candidate-specific weights/Adam/RNG, queues, cursors, accepted origins,
remaining credit and immutable records. Only the existing complete root authorizes
cold recovery. A process death fences the incarnation; uncertain credit is not
silently repaired. Historical Python workspaces are not converted.

## Local demonstration and qualification boundary

The optional regression in `tests/environments/test_morpion_native_backend.py`
drives the ordinary launcher/LiveWorker dispatch with four real processes. It
reuses the existing learning/death fixtures rather than an alternate Bootstrap.
With the bridge selected and the existing compatible development environment:

```bash
PYTHONPATH=src python -m pytest -q -x --no-cov \
  tests/environments/test_morpion_native_backend.py::test_rust_four_workers_learning_activation_ema_pause_and_cold_growth \
  tests/environments/test_morpion_native_backend.py::test_rust_worker_death_fences_and_cold_restore_preserves_credit
```

The local review receipt records actual results and failures; this command is a
bounded development witness, not installed or hosted qualification. No production
backend activation, scientific launch, package release or publication is implied.

## R27–R28 proposal

R27 should qualify the supported profile on hosted CI and a bounded installed
optional-bridge environment: Python-default independence, both variants, actual
linear/MLP/Transformer learning, candidate-specific optimizers, refusal/stale
inputs, cancelled openings, complete cuts, clean pause and fresh-process death
recovery. Reuse unchanged R18–R23 evidence only for matching inputs. Measure
observation, certificate, feature, Torch and finalization costs separately before
raising capacities or admitting selective scientific rollout evidence.

R28 should package the existing optional bridge with explicit Python/ABI/platform
compatibility and a separate installation extra. Keep native crates independently
usable, preserve ordinary Python installations and publish no package until an
owner-approved release sequence. Installed source/binary identity and recovery
compatibility must remain verifiable; packaging must not silently compile or
switch a historical scientific environment.


## Bounded R26 development evidence

The complete four-process native witness passed in 39.65 seconds, including
fresh-process continuation. The combined loader/native-learning/native-death/
Python-four-role selection passed four tests in 91.24 seconds. Both trained
candidates retained their own one-step Adam states in this deliberately tiny
witness. A second reevaluation after promotion changed direct values; the earlier
same-model pass correctly suppressed repeated observations. Cancellation preserved
native snapshot bytes, and process death retained certified records while refusing
uncertain credit.

At the profiled 31-node/31-edge point, population capture took 0.261 ms,
state-only reevaluation projection 2.807 ms and certificate validation 0.638 ms.
Accumulated scalar inference took 0.924 ms, Python geometry-evaluator work 5.807 ms
and native feature extraction 2.482 ms. These are bounded functional timings,
not matched-work speedups or scaling claims. The combined command's largest
process high-water RSS was 432,848 KiB; that is not simultaneous aggregate RSS.
The shared population and topology-free reads remove measured/proven unnecessary
work; no additional per-node cache is justified by this small case.

The full runtime witness precedes a wire-typing cleanup and a stricter native
revision-schema guard. Focused geometry/transport regressions and actual origin
restoration (including rejection of boolean counters) pass after those changes.
Source fingerprints, binary identity, original failed attempts and command logs
are retained in the local R24–R26 review receipt. No installed, strict hosted type,
FULL or production qualification is claimed for this local proposal.

R27's concrete first qualification should keep the supported all-child profile:
Python 3.14.10, existing Torch CPU strict-math 1/1, Rust 1.99, finite capacities,
5T then 5D, and linear/MLP then actual Transformer learning. Use ordinary required
CI (Ruff, Mypy, Pyright, Pylint, Rust tests/Clippy and curated Sphinx docs), with one
optional native integration job and Python-default tests running without a bridge.
Reconcile G/P/C's completed integration order before publishing the proposal;
reuse evidence only for matching source/dependencies/selection/mode. Independently
qualify the real monitor/supervisor, installed producer identity, clean pause and
original-credit recovery. The first separate R27 allowance proposal is 600 seconds total, one CPU (11),
6 GiB combined process RSS and 2 GiB outputs, stopping on any correctness/resource
failure: qualify the small case, then at most 1,000 nodes with two candidates and
two learning rounds. Transformer work stays within the same ceiling; partial
execution is not qualification. Larger populations require a new bounded plan.
No large PR benchmark is needed.

R28 should build wheels only for an explicitly named optional bridge distribution
(proposed name, availability unverified), keeping `anemone_native_consumer` as the
module ABI. Recommend Maturin for this isolated optional wheel project, subject to approval
and version pinning: a build-only dependency is preferable to maintaining custom
wheel/ABI assembly. It must not enter ordinary Python/Rust runtime dependencies. Start with the qualified Linux/CPython 3.14 CPU
profile, record binary/source/codec/model compatibility, and verify both installed
and bridge-absent use. Establish a new explicit installed native producer contract
when adopting Anemone 0.9.1; do not broaden historical exact-version guards or
rewrite prior workspaces. Package publication remains a separate owner decision.
