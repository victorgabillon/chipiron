# Selective action evidence: P2 → P3/P4 contract

`morpion_action_comparisons_v1` records achieved native Growth outcomes. It is an
independent accumulating corpus, with one immutable increment per committed
Growth publication. The evaluator's resampling, D supervision, EMA values and
terminal-parent quota do not define its labels or sampling.

The public Anemone 0.7.0 wheel has SHA-256
`3f2ace63955ba68e4765d04a21a1a16342ff9d19d9e2151a13482e913150fc67`.
Version equality alone does not establish producer compatibility.

The historical qualification baseline is Anemone commit
`089da034d818a0866c2f2fc7926154c7046b8083`, tree
`249f70ffc7b2017aa615ce510706413dcd6a50fd`, qualified wheel SHA256
`2193925eaee4108c4d745fcef77929463f4f9fb2e0e75a101aec666810530060`.
The qualified local wheel's `0.6.0` version alone is insufficient identification.
Release packaging verified that all 305 runtime files in the local `0.7.0` wheel
are identical to that qualified baseline. That locally built `0.7.0` wheel has
SHA-256
`4165f12aaacaecaeb0b7d02614d3a74b16a82cc69c633d447d29456f3d7e4ed3`.
The historical focused qualification unpacked that locally built wheel into its
own output directory without changing any installed environment. Older scientific producer identities remain
rejected; this release does not migrate historical artifacts.

## Admitted configuration and recovery

Selective collection is explicit at fresh scientific genesis or through a
supported [recipe transition](../../src/chipiron/environments/morpion/bootstrap/recipe_transition.py)
from an eligible quiescent parent into a new descendant. The
[fork contract](morpion_quiescent_fork.md) applies: enabling collection initializes
the new allocation stream while preserving search and continuation streams.
Ordinary resume cannot silently change these settings or saved recipe hashes.
Collection uses the closed durable sharded publication protocol with
checkpoint-bound receipts. The initial
recipe is ordinary no-priority Linoo, ALL_CHILDREN, uniform allocation count 2,
one continuation per selected action, `max_extra_steps=128`,
`stop_on_existing_node=False` and random-legal-prefer-openable continuation.
Allocation and continuation seeds are explicit and distinct; the allocation seed
must also differ from the actual fresh search seed (scientific genesis uses 4).

`--rollout-allocation-count` and `--rollout-allocation-random-seed` expose the new
controls through the existing launcher. A checkpoint-bound policy envelope
records the actual search selector recipe and both rollout policy identities.
Saved search, continuation and allocation RNG states control recovery; a cold
constructor's unused default seed cannot reset or invalidate a saved stream.
Ordinary recovery rejects missing states, changed policy envelopes and implicit
changes between ordinary and selective modes.

The raw runner supports both JSON and streaming sharded checkpoints. JSON has an
adjacent `.selective.json` policy envelope that must travel with the checkpoint;
production admission uses sharded checkpoints with the envelope inside the
checkpoint directory, including activation and relocation. Existing native
queued reevaluation, EMA and cold model-only activation remain the update paths.
Anemone prepared-evaluator v1 remains ineligible for selective allocation; P2
neither calls it nor changes its admission rules.

External allocator/continuation injection remains available at runner
construction and restoration with explicit immutable policy identities. Changing
a live scientific run's admitted policy is outside this first contract. Future
policy refresh can create distinct observations through the evidence schema;
scheduling and activation rules for such refresh remain later work.

## Native collection and authority

`ActionComparisonCollector.capture()` consumes the native allocation/path reports
immediately after the runner admits a Growth step against its node budget and
before another Growth mutation. `EvidenceNode(state, depth, children)` exposes
only actual structural information. No direct, backed-up, effective, exact or
certified-lower-bound scalar is read.

The existing Growth publication owns authority. `pending_chunk()` and
`serialize_pending()` only prepare bytes. `stage_action_chunk()` seals them into
the existing private capsule; only the committed publication record admits those
bytes to `iter_committed_action_chunks()`. An abandoned staged file is not a
training source. Readers use the digest from the committed descriptor, never a
digest supplied beside an arbitrary chunk.

The collector's `snapshot()/restore()` and `fork()` operate on immutable records.
The runner restores the collector together with its budget checkpoint before
replaying an accepted prefix. Repeating an identical native event is idempotent;
a conflicting event or changed allocation inventory at the same ordinal fails.
A raw observation's identity is a digest of contract, scientific run identity,
source identities, generation, execution ordinal, allocation index, execution
provenance and allocation/continuation policy identity. The ordinal is scoped to
that explicitly bound source attempt. Distinct published events may legitimately
observe the same parent/action pair again. Committed readers reject duplicate
observation IDs across increments.

The publisher retains the small action-evidence files when retiring ordinary
checkpoint and scientific-tree payloads. Parent anchors and continuation moves
are self-contained: actor input reconstruction needs neither the old tree nor
old evaluator/model files. Repeated publication must retain the existing bytes;
changing an evaluator or applying a queued/EMA update cannot relabel returns.

## Immutable schema

A chunk contains `contract`, `run_id`, `source_identity`, `parents` and
`observations`. Identities are canonical sorted `(name, value)` pairs. Source
fields bind the exact Chipiron/dependency producer, source checkpoint and source
publication. Each observation's execution identity additionally binds the
scientific configuration/attempt. Each policy identity must name `allocation`,
`continuation` and `continuation_snapshot`; its configuration identity records
the full bounded recipe and independent RNG seeds.

| Record | Content |
|---|---|
| Parent | Atomheart compact `(variant, ordered_move_codes)` anchor, its digest, existing rooted D4 canonical parent identity, canonical transform, full raw legal MOVE inventory |
| Allocation event | Stable observation ID, generation, native step and allocation index, execution/policy identity, native parent ID/depth, parent anchor reference, candidate/selected full actions, requested count and initial-budget status |
| Actual initial child | Full initial action, actual native child ID and orientation from the legally replayed successor to the stored child |
| Continuation edge | Actual parent/child IDs, full action in that parent frame, child orientation, materialized/created-node flags |
| Outcome | Initial action/child, ordered continuation edges, native endpoint ID/depth, achieved total played moves, raw legal action count, symmetry-reduced branch count, native terminal flag, stop reason and completion flag |

Parent anchors are interned once per increment. Boards and whole tree snapshots
are never copied per outcome or edge. Each edge stores only the full action and
an eight-valued rooted D4 orientation correction. This matters when an existing
node represents a transposed orientation: subsequent native actions are expressed
in that stored frame. Replay applies the action and then the recorded transform.

A Morpion action is the complete four-integer tuple
`(direction_index, x0, y0, missing_index)`. The legal MOVE token includes its
five-point line window and missing-dot slot; `action_geometry.py` supplies its
geometry. A missing-dot coordinate alone is never an action identity. Distinct
branches remain distinct even if they share a new dot or reach the same native
child. `candidate_actions` are actual opened, symmetry-reduced native branches;
`ParentEvidence.legal_actions` is the complete raw legal MOVE-token inventory.

`ParentEvidence.state(canonical=True)` and
`ActionComparisonPair.canonical_actions` transform the parent and both complete
MOVE tokens into the same canonical frame. The raw stored frame remains
available through `state()` and `action_a/action_b`. Canonicalization uses the
existing rooted D4 convention centered on the fixed Greek cross, including
missing-slot reversal. It does not invent a free-translation equivalence.

## First usable-pair interface

`read_action_comparison_chunk(data, expected_sha256=...)` authenticates canonical
bytes and legally replays every initial edge and continuation. It checks full
legal inventories, endpoint move counts/terminality, action order, edge counters,
orientations, immutable IDs and parent inventories. The committed publication
reader performs the authority/provenance checks around this primitive.

`iter_action_pairs(chunks)` consumes authenticated chunks and returns immutable
`ActionComparisonPair` objects:

```python
pair.observation.observation_id
pair.observation.generation
pair.observation.policy_identity
pair.parent.canonical_parent_id
pair.parent.state(canonical=True)
pair.canonical_actions  # action_a and action_b in the canonical parent frame
pair.return_a
pair.return_b
```

A usable pair belongs to one allocation event, one decision parent and one
continuation snapshot, with two distinct selected initial actions and two
terminal outcomes. For this first contract the entire allocation event must
finish without an initial-budget interruption. A configured allocation count
above two yields every distinct pair only when every allocated outcome finishes.
A single-action event or an incomplete event remains in the raw corpus and yields
no pair. A terminal initial child is completed with zero continuation edges.

Returns are the endpoint's absolute `state.moves`, excluding the initial Greek
cross. The native initial move is already counted: **do not add another +1**.
A reported terminal flag is insufficient unless legal replay reaches zero legal
actions and the native stop reason is `terminal`. Exact nonterminal nodes,
interrupted paths and later discoveries never become terminal returns.

Ties remain pairs with equal raw returns. P3 owns the neural objective and its
zero initial weight for ties. P2 supplies neither a loss implementation nor actor
scores. No evaluator quota is applied.

## Partition, sampling and future observations

`sample_action_pairs(chunks, partition=..., validation_fraction=...,
split_seed=..., sample_seed=..., limit=...)` uses the existing
`canonical_state_sha256_v1` membership rule on the canonical **parent** identity.
Repeated parent observations and rooted D4 equivalents therefore stay in one
partition regardless of generation, selected actions or future continuation
policy. Separate sample seeds deterministically order distinct pair IDs.

Freshness remains explicit in generation, source checkpoint/publication and
execution ordinal. Continuation snapshot identities allow later actor policies
to revisit an old parent without overwriting random-policy observations or their
returns. Refresh scheduling, policy preference and neural architecture are later
consumer decisions. Duplicate publication is an error, not a new observation.

## Diagnostic interpretation

Collector diagnostics report accepted Linoo step count, initial openings,
allocated/completed continuations, complete events, usable pair count, ties,
absolute-return-gap histogram, interruption causes, storage bytes and collection
time. Completion fractions are explicitly separated by parent depth and initial
child depth (`parent_depth + 1`). Unique candidate/selected parent-action counts
include incomplete and single-action events; unique usable parent-actions count
only training-eligible pairs.

`usable_comparisons_per_hour` requires an explicit measured time denominator.
The owner-run end-to-end diagnostic must report whole-pipeline wall time,
including rollback, collection and publication, alongside Growth/collection
component timings. A short run's rate is an observed diagnostic, not a forecast.
No experiment or test result is implied by these prepared metrics.

## Validation ownership

Focused evidence tests are in
`tests/environments/test_morpion_action_comparisons.py`. They cover native report
types driven by real Morpion legal transitions, full action identity, orientation
changes, terminal initial children, raw interrupted events, replay/authentication
failures, rollback/idempotence, duplicate publication, ties and canonical split
membership. Runner/publication integration tests separately exercise actual native
Growth, staging failure/retry, checkpoint recovery and retention. Follow the [testing guide](../testing.md) for
validation scope. Historical qualification receipts retain their original source,
inputs and outcomes; this contract is not new execution evidence.


## Explicit value-only natural continuations

The fresh B2 contract uses `--rollout-evidence-mode value_only`,
`--rollout-allocation-count 1`, explicit independent seeds and
`--rollout-max-extra-steps none`. These are explicit opt-ins, not changed defaults
or a launch authorization. Existing finite comparative recipes retain their
serialized identities when the evidence-mode field is absent. Count remains
configurable; count two does not imply comparative collection.

This mode preserves alternating Linoo depth selection, within-depth Zipf ranking,
native representative actions and `random_legal_prefer_openable`. Every remaining
initial action of the selected parent is opened before uniform allocation. A
terminal allocated child consumes its allocation, with zero extra decisions and
no replacement. Continuation stops naturally or at a genuine resource boundary;
accepted prefixes receive ordinary evaluation and all-parent backup. No actor
collector, comparison anchors, trajectory replay or actor training is created.
D loss, EMA, evaluator architectures and activation criteria are unchanged.

A complete initial batch is conservatively admitted against remaining global
node/branch capacities before graph mutation. Refusal restores native selector
ordinal/parity and RNG state; it produces no completed-selection outcome. Actual
new nodes are charged separately from connections and existing-edge traversals.
Resource checks run before every extra decision, including traversals; actual
terminality takes precedence at the boundary. Conservative admission can leave
unused space, and zero remaining node capacity also stops existing-edge suffixes.

Natural Growth requires the original managed deadline, node cap and a committed
outcome context. The monitor derives the deadline from original consumed time and
this session's monotonic clock, intersected with existing earlier watchdogs.
The existing shutdown grace is reserved **inside** that deadline for evaluation,
backup and publication, not added to the scientific allowance. Per-decision checks
read only the clock and cached signal cancellation. A first signal within a
native step allows coherent finalization; repeated signals and the supervisor's
hard termination retain the last-authoritative-capsule fallback. Publication
rechecks the hard deadline. The reserve is not a guarantee that a large export
can finish: a failed/late private attempt cannot become committed evidence.
C's soft node/time batch targets are checked only between complete steps and do
not truncate natural paths. Fresh value-only genesis is root-only; search starts
under the managed monitor. Cold restore rebinds resources without renewing them.

`morpion_value_only_outcomes_v1` writes a compact
`metrics/rollout_outcomes.json` inside each existing publication capsule. It binds
run/source/output generation, immutable policy, active model and accepted patch
reference once per batch. Per-selection scalars include ordinal/parity, parent,
rank/frontier count, decision-time direct/effective values/source and available
direct prediction origin. Per allocated action, retain the full native action,
initial child, candidate count and uniform inclusion probability, creation/edge/
traversal counts, endpoint, actual terminality and completion/resource reason.
Unknown freshness remains null; a direct origin does not describe every ancestor
of a backed-up value. Absolute terminal moves include root moves, and total points
add the 36-point cross. Incomplete paths receive no achieved-terminal label.

A passive K64 marker records node/depth/terminality after exactly 64 **extra**
decisions; the final outcome supplies subsequent work and terminal return if
completed. It does not stop play, consume RNG or alter values. Its counterfactual
meaning is limited to that observed uncapped path, not an entire alternative
capped-search run. Continuation trace copies are disabled. Storage is proportional
to allocated outcomes, not trajectory length (provisionally 1–3 KiB per outcome
plus selection/context; no workload benchmark is claimed).

Only the existing durable run-state switch accepts these metrics. Failed attempts
and sealed orphans are excluded; retry uses the same source/event identity and
commits once. Activation-only publications preserve policy with an empty outcome
batch. `iter_committed_rollout_outcomes` verifies seal inventory, content, lineage,
policy and duplicate selections without restoring old graphs. Historical
comparative evidence remains separate and unchanged. This fresh-only contract
adds no historical migration, fork adoption or prepared-evaluator v1 capability.

Deployment requires the approved Anemone resource-hook release, exact downstream
artifact/source pins and installed consumer acceptance. Source-overlay unit checks
are development evidence, not an installed qualification or fresh-launch approval.
