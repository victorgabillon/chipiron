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

Two opening profiles are distinct. Ordinary `ALL_CHILDREN` is one-ply expansion:
all legal representative actions are opened, with no allocated continuation.
The scientific value-only profile selects a parent with Linoo, completely opens
every legal action, allocates exactly one initial action uniformly, then continues
with random-legal-prefer-openable to natural termination or an original resource
boundary. It has no artificial rollout horizon and does not stop at transpositions.
Selection, allocation and continuation use separate configured RNG streams.

Select the scientific profile explicitly with the existing rollout arguments:

```text
--rollout-after-opening --rollout-allocation-count 1
--rollout-allocation-random-seed 29 --rollout-random-seed 19
--rollout-evidence-mode value_only
```

Keep the natural `max_extra_steps=None` setting; do not supply a bounded horizon.
The exact launcher parser is authoritative for flag spelling. Both profiles use
standard rooted Morpion 5T/5D, scalar Python/Torch inference, model-only activation,
queued reevaluation and positive EMA. Native capacities remain bounded at 100,000
nodes, 1,000,000 edges and 256 MiB snapshots (application defaults: 10,000 nodes,
100,000 edges and 16 MiB). The 4096-row evaluation window is a separately reported
transport capacity, never a hidden horizon. Actor comparisons, recursive Python
graph inspection, Python state eviction and full-refresh activation are refused.
Unsupported recipes fail before fresh workspace creation.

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

Native Dataset population analysis reads scalar nodes and fenced reached-state
facts instead of replaying every historical Python checkpoint anchor. All nodes
still undergo geometry-shape, directional-usage, value/certainty and reciprocal
topology checks before filtering; descendant labels use absolute played-move
counts. Native game dynamics owns reached-state validity. The same rooted D4
identity determines sampling, and a physical-frame digest binds each selected
state back to that population. Only the selected cohort encodes the existing
deterministic replay anchors; their exact digests and evidence remain unchanged.
No population-sized state-payload cache or alternate scientific graph is retained.
There is no reconstructed Python search graph or per-operation full graph archive.

Native direct-write revisions feed the existing `GrowthPredictionOrigins`, EMA,
exact-value protection and repeat/stale checks. Producer identity authenticates
Python sources, codec/API definitions, native contract and actual optional binary.
Example-only experimental receipts do not qualify accepted application evidence.
The live owner finalizes observations before acceptance, then advances accepted
state through its existing source-fenced authority.

Native birth observations enter the existing independent certified-record archive
before another search step. They do not authorize a scientific result. The bridge checks the original managed deadline/cancellation callback before
admission and every continuation decision. Refusal preserves graph and committed
streams; accepted interruption retains and evaluates its prefix. Terminal outcomes
take precedence at the boundary, and finalization still uses the original hard
deadline. Compact native reports enter the existing source-fenced scientific outcome
collector, including physical initial actions, honest terminal returns and passive
K64 observations. K64 neither stops a path nor adds inference or random draws.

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

## Qualification and capacity

The [engineering parity contract](engineering_parity.md) defines owned capability
decisions, actual extension discovery and authenticated optional consumer tests.
It also explains the canonical edge-metadata versus physical-state frame boundary.

The installed optional witness is
`tests/environments/test_morpion_native_backend.py::test_installed_rust_nine_evaluators_two_rounds_and_cold_continuation`.
It requires the bridge and an installed Chipiron wheel, exercises the exact nine
canonical value families including genuine Transformer training/inference, and
retains each candidate's own weights, Adam history and RNG provenance across a
cold cut and second learning interaction. The ordinary integration lane builds the
optional bridge at an exact source identity; Python-only lanes remain bridge-absent.
No runtime dependency or default-backend switch follows from CI qualification.

The fixture schedules real Growth, Dataset, Training and Reevaluation processes;
its monitor bookkeeping alone does not qualify every operator/platform behavior.
The real supervisor boundary, remaining-credit refusal and process-death behavior
need their explicit witnesses. A pass at small scale is not a capacity or speedup
claim. Final source/dependency/binary identities and retained command receipts,
including unsuccessful attempts, govern every qualification claim.

Matched controlled work must use shared typed decisions and verify topology,
values, observations and continuation. Independent seeded trajectories can compare
resource costs at the same declared work profile but are reported separately;
equal integer seeds are insufficient. Include input preparation, all nine actual
trainings, comparison, activation, EMA, publication, checkpoint, cold restoration
and finalization in application elapsed time. Measure backends in separate processes
so native memory does not include a retained Python oracle.

Capacity stages are small, 10k and 50k. A 100k target reaches the current hard
node cap and leaves no headroom for required subsequent Growth; distinguish a
capacity/refusal probe from a complete learning/continuation comparison. Preserve node/edge/token/snapshot limits; report honest refusal
rather than silently increasing them. Analyze 500k from graph payloads, topology,
snapshot duplication, observation inventories and feature memory. Linear size/time
projections are hypotheses, not measurements.

## Proposed installation experience

Keep ordinary `pip install chipiron` and Python execution independent of Rust.
The first optional platform would use a separate ABI-specific bridge wheel,
explicit binary/source identity verification, and `--search-backend rust` only on
a fresh workspace. Initially qualify Linux/CPython 3.14/CPU. Until optional wheels
are owner-approved, the offline bridge build above is the explicit development
path; no implicit compile, fallback or historical conversion is allowed.
Package publication and a first scientific experiment require separate approval.

The optimized consumer also requires the bridge's bounded `direct_page` capability;
preflight rejects older binaries before workspace creation. Direct audits use
creation-ordered binary receipts instead of full JSON value records. Patch
preflight and certificate validation reuse inventories only within one operation;
complete audits and physical terminal checks remain. No long-lived observation
cache or second graph is created.

Native snapshot version 3 removes duplicate exact state/identity encodings and
interns repeated action encodings. The bounded core writes directly into its
consumer envelope; Python releases that transport buffer before origin auditing.
Old native core versions 1/2 remain readable with their ordinary validation, but
older binaries cannot read the new writer format. Application producer fencing
and recovery admission are unchanged: this does not authorize migration of any
existing run or change the configured node, edge, token or byte limits.
