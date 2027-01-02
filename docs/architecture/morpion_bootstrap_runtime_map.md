# Morpion bootstrap implementation and ownership map

## Where to check the current contract

The detailed map below captures a November revision. Use the same revision of
the source, tests and configuration when checking a change. For an existing
experiment, start with the recorded producer and saved recipe.

- **Dependencies.** Check [project pins](../../pyproject.toml) and the
  [scientific producer check](../../src/chipiron/environments/morpion/bootstrap/sharded_training_v2.py).
  The release numbers in the November snapshot describe that revision.
- **Fresh automatic defaults.** [`Policy.activation`](../../src/chipiron/environments/morpion/bootstrap/continuous_contract.py)
  defaults to `owned_cold_model_only_v1`.
  [`prepare_continual_experiment`](../../src/chipiron/environments/morpion/bootstrap/continual_operator.py)
  and the scientific `prepare-continuous` launcher supply `Policy()` when automatic
  activation has no explicit schedule or conflicting mode choice. Full activation
  remains an explicit supported policy; ordinary resume keeps its stored recipe.
  See the [operator guide](../../src/chipiron/environments/morpion/bootstrap/README.md)
  and [default-resolution tests](../../tests/environments/test_morpion_progressive_default.py).
- **Actor and evaluator.** Offline actor training, recovery and frozen scoring
  are implemented. [Live rollout binding](../learning/morpion_actor_live_rollouts.md)
  remains future work. [Evaluator encoder copying](../learning/morpion_actor_initialization.md)
  has an independent tensor-copy regression, but no authenticated warm-start mode
  in the actor trainer or CLI. These are separate from evaluator activation.
- **Terminology.** Use the [glossary](../../GLOSSARY.md) for values, counters,
  comparison eligibility and scientific provenance.
- **Growth publication.** Trace admission and final publication separately in
  [the stage](../../src/chipiron/environments/morpion/bootstrap/pipeline/stages.py).
  Prepared Growth may wait within the configured budget. It still has to revalidate
  the source. See [contention and stale-source tests](../../tests/environments/test_morpion_growth_publication_wait.py).
- **Activation lifetime.** See the [transaction and warm-runtime contract](../research/morpion_activation_runtime_lifecycle.md) for private preparation, retained accepted drains and the distinction from future cross-job graph reuse.
- **Opt-in live authority.** See [live execution and global recovery](../morpion_run_lifecycle.md#explicit-live-execution-and-global-recovery-checkpoints).
  [`live_worker.py`](../../src/chipiron/environments/morpion/bootstrap/live_worker.py)
  composes the existing four-role loop, while
  [`live_growth.py`](../../src/chipiron/environments/morpion/bootstrap/live_growth.py)
  retains Growth's native graph and accepts logical interactions.
  [`live_recovery.py`](../../src/chipiron/environments/morpion/bootstrap/live_recovery.py)
  prepares and restores complete cuts; the ordinary durable mode remains separate.
  Within one frozen dependency inventory, accepted Training borrows the immutable
  identity returned by that inventory's full accepted-Dataset validation. Source,
  proposal, rows and model files retain their original inventory fences, and the
  complete run state is checked unchanged before return. Every Training model,
  selection, provenance and expected-Dataset comparison still runs. Preparation
  and precommit start independent inventories; cold recovery and ordinary Training
  readers retain full validation. No validation trust is persisted or shared
  across transactions. See [semantic reuse tests](../../tests/environments/test_morpion_dependency_semantic_reuse.py).
- **Queued Reevaluation.** [The queue](../../src/chipiron/environments/morpion/bootstrap/reevaluation_queue.py)
  can hold several chunks. Growth commits progress through the receipt.
  Distinguish pending files from accepted updates.
  For live compact inputs, the existing persistent Reevaluation reader retains
  a private offset index after validating the complete inventory. Later windows
  decode only selected rows, while every call still performs three complete source
  hashes: input-reference validation plus explicit checks before and after reading.
  The same reader serves Python and native projections;
  finite inclusive cursors, Python Unicode ordering and text newline semantics
  stay unchanged. Growth retains its own independently validated session only around
  `_pending`, including queue promotion, under the accepted-runtime owner. Cold
  acceptance without an eligible retained session still performs the full scan. Offsets live in the existing accounted reader
  scratch namespace, close on source/scope change or failure, and are discarded
  on session shutdown. Interrupted files are never reopened as validation evidence;
  modified or replaced live indexes refuse, including replacement during construction
  or reopening. Cleanup removes only the created inode and preserves unexpected
  replacements as evidence. Main and TEMP SQLite page limits fit the available existing scratch,
  workspace and reservation envelope; journals are disabled and window queries use
  the primary-key index without sorting spill. Insufficient capacity or SQLite FULL
  disables this optional index for that session/source and retains the complete scan.
  Source/schema failures still refuse, including after capacity fallback. The existing
  native monitor continues to own aggregate concurrent usage. Neither model selection, source pins,
  deadlines nor recovery authority moves into this cache. Thus warm parsing is
  O(window), full authentication remains O(source bytes), and independent cold
  acceptance remains O(inventory). See [live index regressions](../../tests/environments/test_morpion_live_reader_index.py).
- **Continuation.** Compare [ordinary resume](../morpion_run_lifecycle.md) with
  [explicit recipe changes in a descendant](../research/morpion_quiescent_fork.md).
  See [transition tests](../../tests/environments/test_morpion_recipe_transition.py).
- **Rollout comparisons.** Use [the history reader](../../src/chipiron/environments/morpion/bootstrap/action_comparison_publication.py)
  to trace committed observations across eligible ancestors. Repeating a parent
  under a new observation ID differs from replaying a duplicate ID.

See [validation scope](../testing.md) and the
[pre-change checklist](#required-pre-change-review-discipline) before extending a contract.

## Current scientific ownership

| Owner | Committed responsibility | Boundary |
| --- | --- | --- |
| Growth | Live native search, checkpoint and immutable generation publication | `run_state.json` plus its sealed publication identify accepted state; workers do not mutate a second authoritative tree. |
| Dataset | Authenticate a published source, select declared supervision and publish accepted rows | A prepared file is not an accepted Dataset; target selection and train/validation membership are explicit. |
| Training | Continue each candidate's own weights and Adam lineage and publish accepted results | Acceptance does not by itself promote or activate a model. |
| Promotion and activation | Compare on the same validation population, retain the incumbent on equal loss, then switch the committed evaluator under Growth ownership | Model-only activation does not refresh every direct prediction; historical full-refresh recipes remain distinct. |
| Reevaluation | Compute bounded proposals outside Growth, queue eligible chunks and apply through the checkpoint-bound receipt | Accepted cursor, receipt and checkpoint commit together. Traversal completion is not newest-model coverage. |
| Offline actor | Read authenticated comparison ancestry, train independent action scores and recover through its own `HEAD.json` | No live rollout registration or evaluator warm-start CLI is supplied by the offline trainer. |
| Dashboard | Read saved artifacts and render browser-local Record navigation | A legal saved preview does not certify current snapshot membership or its tie winner. |

Start at the [operator](../../src/chipiron/environments/morpion/bootstrap/README.md),
[ordinary lifecycle](../morpion_run_lifecycle.md),
[actor training contract](../learning/morpion_actor_training.md) and
[Record guide](../learning/morpion_dashboard.md). The source links above identify
actual owners; the historical review below supplies context, not new defaults.

## Computational contracts and their consumers

These are current execution contracts, not timing promises. N denotes population
size, E links and K selected rows. Full authentication, complete scientific checks
and cold reconstruction can remain global even when a warm computation is bounded.
Use the same revision's source, dependencies and installed test selection.

| Operation and actual consumer | Work avoided; retained boundary | Executable protection |
| --- | --- | --- |
| Growth `prepare_requested_inputs` → `live_inputs.prepare_native_dataset_input` → [compact extraction](../../src/chipiron/environments/morpion/bootstrap/compact_dataset.py), Python/native observation adapters | Encode full export anchors for K selected rows, not all N. Validate excluded nodes, physical histories, values and topology; shared sampling and ordered JSONL remain exact. | [Python selected-anchor counts and excluded-node refusals](../../tests/environments/test_python_population_sampling.py); [native projection equivalent](../../tests/environments/test_native_population_sampling.py). Native DTO tests alone do not qualify a compiled application. |
| Compact extraction → [PV family resolution](../../src/chipiron/environments/morpion/bootstrap/pv_family_targets.py) and scalar confidence consumers | Reuse selected-link suffixes across deep chains and transpositions; avoid discarded full annotations and repeated contract copies. Ordering/sorting, exact targets, equal-score origins and cycle refusal remain. | [PV traversal/order/cycle guards](../../tests/environments/test_morpion_pv_family_targets.py); [scalar output parity, copies and calculation counts](../../tests/environments/test_dataset_scalar_reuse.py). |
| Python observations → runtime-owned physical proofs | Reuse complete immutable physical validation only after an exact typed guard. Prune with the population; clear on validator/runtime replacement. State resolution after eviction still happens before lookup; this is not decoded-state retention or a persisted recovery proof. | [Warm/cold, corruption, replacement, eviction and real restore](../../tests/environments/test_python_population_proofs.py). |
| Python population → scalar node snapshot | Pass the existing absent-reference dumper explicitly: one state access per population node, plus two independent accesses per selected row. A no-op dumper would still resolve the state in Anemone. Keep all physical guards and selected anchors; retain no additional decoded state. | [Real materialized, evicted anchor/delta, zero/tiny-cache and cold-restore consumer](../../tests/environments/test_python_population_state_access.py) compares complete ordered JSONL and rejects the previous caller with the same work bound. Zero-cache decoding decreases; a warm cache may only avoid a lookup. This is not a throughput or full-scale memory claim. |
| Frozen checkpoint → `live_recovery._runtime_dependencies` | Reuse file references and accepted Dataset semantics within that one frozen inventory. Independent precommit and cold recovery repeat validation; all Training models, expectations and mutation fences remain. | [Reference inventory guards](../../tests/environments/test_morpion_live_dependency_reuse.py); [semantic validation counts and hot/cold refusals](../../tests/environments/test_morpion_dependency_semantic_reuse.py). Successful accounting/final closure requires its own lifecycle evidence. |
| Persistent Reevaluation producer and Growth `_pending` → `ReevaluationReaderSession` | One private validated offset index per eligible session/source. Warm windows decode K rows; three full source hashes remain. Producer and consumer authenticate independently; cold, changed-source and capacity-fallback paths still scan the full inventory. | [Index, cursor, mutation and resource guards](../../tests/environments/test_morpion_live_reader_index.py); [actual Growth boundary, runtime lifetime and bypass control](../../tests/environments/test_morpion_growth_reader_retention.py). |
| Persistent dispatch → [worker cleanup](../../src/chipiron/environments/morpion/bootstrap/persistent_worker.py) | After a completed CPU Dataset cleanup, freshly owned no-generation/no-retirement attempts omit dispatch and repeated disposal. Every attempt retains process/session checks, clocks and job accounting; other states keep full cleanup. | [Real-loop pinned/released roots, prior-behavior work guard and changed-source/refusal cases](../../tests/environments/test_morpion_dataset_idle_retirement.py); [cleanup ordering and failures](../../tests/environments/test_morpion_cleanup_attribution.py). |

P3's independent population handoff is described below as a candidate. It is not
part of the active production path merely because a capture adapter passes tests.

### Decision: retain the reader in each real consumer — 2027-01-01

The producer's indexed reader did not remove the independent Growth consumer's
full semantic scan. The shared `live_node_window` helper stayed optimized, but
Growth called it without a persistent session. The old path was scientifically
correct and repeatedly decoded the complete source.

Reuse the existing reader inside Growth's real `_pending` boundary, including
queue promotion. Its accepted-runtime owner retains the session, bound to the
owner incarnation and weak identity of the actual scientific runtime. Replacement,
failure and disposal close it; a periodic cut preserves it only for the same
runtime. A non-weak-referenceable runtime reuses it only within one boundary.
Source/Ref/scratch changes remain the reader's responsibility. The surrounding
producer context is restored and never borrowed as consumer validation evidence.

Alternatives were keeping the complete scan or sharing the producer's trust.
The former repeats decoding; the latter weakens independent acceptance. A separate
index costs cold CPU and scratch, and keeps three complete hashes per call. The
full scan remains necessary for cold validation and capacity fallback. There is
no new sampler, scheduler, checkpoint format or persisted cache authority.

The Growth regression exercises real queue promotion and pending validation with
small deterministic projections. It observes bounded warm decoding and unchanged
full authentication. Its test-only cold-session bypass must violate that work
bound while preserving output. Native application in that fixture is stubbed;
compiled-backend and complete lifecycle qualification remain separate obligations.
Reconsider retention if representative sources do not amortize index construction
or if bounded scratch cannot be maintained; record the tradeoff and replacement
guard rather than silently reverting the consumer to a full scan.

### Decision: a false dispatch is not an idle proof — 2027-01-01

A dispatch return reports scientific progress, not allocations or all work that
may release capacity. The following alternatives remain unsafe:

- Dataset retires consumed inputs **before** selecting a source. Waiting merely
  because capacity is full can suppress the retirement that releases it.
- An input request survives preparation until consumer admission. Waiting for the
  request to disappear can deadlock an already prepared input.
- Training services comparisons before selecting a training generation. Its
  `waiting_for_handoff` flag cannot establish that these comparisons are unnecessary.
- Requiring no prepared entries misses normal waits with pinned Ready/cohort roots.
  Neither an unchanged generation nor `False` proves an empty or clean process.

The narrow Dataset path instead reuses the actual retirement selection under fresh
Growth receipt ownership and the actual `dispatch_generation` reader. It requires
RUNNING authority, the same incarnation and worker, no admitted/parked job, only
COMPLETE prepared entries, no eligible retirement and no selected generation.
A pending generation without prepared rows still dispatches and requests input.
Every poll decodes current roots and source eligibility; no cached False, input
request, revision or proof grants permission. A newly unrooted entry dispatches
real retirement even if its final progress Boolean is false. Training, Growth and
Reevaluation keep their existing dispatch behavior.

The persistent process uses this proof only after its own successful full Dataset
cleanup and reader disposal, on CPU with automatic GC enabled and CUDA not
initialized. Cold/restarted processes execute their first full attempt. Cache
clearing and explicit GC are omitted for subsequent proven idle attempts; ordinary
automatic collection remains active. All attempts retain configuration/device and
managed authority checks, boundary/checkpoint handling, original clocks, finite job
accounting, heartbeat updates, interruptible polling and real session/descendant
scans. Contention falls back to existing cleanup. An invalid record, authority loss
or surviving process still refuses. No resource monitor, deadline or shutdown
safeguard is disabled; the optimization does not apply to a GPU process.

The [actual loop regression](../../tests/environments/test_morpion_dataset_idle_retirement.py)
prepares real Dataset rows, holds a pinned Ready across two polls, then releases
its root through the ordinary transition. Four logical attempts require only two
dispatch/full-cleanup calls and four process checks, with identical row and recovery
bytes. Disabling the idle proof reproduces four full calls and fails the same
work bound; always-wait loses retirement, while always-dispatch crosses the terminal
barrier. Separate real-loop cases exercise a new source, changed authority, corrupt
root evidence and a process-check failure. Existing
[input-request](../../tests/environments/test_morpion_live_source.py),
[cleanup failure](../../tests/environments/test_morpion_cleanup_attribution.py),
[comparison](../../tests/environments/test_morpion_live_comparison_contention.py) and
[shutdown](../../tests/environments/test_morpion_persistent_shutdown.py) guards remain.

This shared application decision uses the same readers for Python and native
backends; small Python consumer evidence does not establish compiled native scale
or GPU parity. Keep cumulative CPU/cleanup measurements separate from exclusive
elapsed time and scientific throughput. The population and frequency of eligible
waits in a production trajectory remain unmeasured. Reconsider the path if fresh
admission/observation starts retaining resources or populating job caches; preserve
real-consumer work and memory witnesses when extending it.

A small installed CPU-only comparison used that fixture with real cleanup in
isolated sessions, alternating two processes per arm. Across eight logical
attempts per arm, disabling only the idle proof required eight full cleanups;
the candidate required four, while both executed eight session/child scans.
Cumulative loop CPU was 4.134 versus 3.176 seconds, including cleanup CPU of
2.005 versus 0.987 seconds. Split caches stayed empty and sampled RSS stayed flat
across the two idle polls in each process (about 409 MiB). This is a bounded
work-benefit witness, not a long idle-streak memory qualification, timing threshold
or throughput estimate. The earlier approximately 99 ms empty-cache GC observation
does not predict an exclusive elapsed saving in a real workload.

A subsequent installed witness extended the same loop to 128 consecutive idle
attempts. It performed 130 process checks and only two full dispatches/cleanups,
kept 129 byte-identical pinned-root observations, and retired the input on the
first attempt after its root was released. Original deadlines, per-attempt
heartbeats and counters remained checked. Sampled idle RSS was unchanged at
428,363,776 bytes across all 129 samples, with empty split/state caches and
automatic GC active. This addresses accumulation in that fixed idle fixture;
it is not a full-scale memory or ten-hour throughput qualification.

## Immutable population handoff: engineering contract

The population handoff is an engineering candidate, not an enabled live execution
mode. The current live path still publishes Growth-owned `dataset_rows`.
An independent capture reader must qualify before changing admission or defaults.

![Population handoff: Growth captures and publishes an immutable Source before
resuming search; Dataset admits that exact Source, derives rows independently,
and rechecks authority before atomic acceptance.](immutable_population_handoff.svg)

For one fixed source, the complete JSONL bytes must match the existing extractor:
selection, order, metadata, physical histories, values, topology, origins and
targets. Python and Rust feed the same capture contract and sampling algorithm.
Capture or consumer failures cannot authorize an alternative source, a partial
population, a fresh deadline, recovery from an orphan, or another scientific run.
An output digest authored by Dataset alone does not establish correct derivation;
authentication must independently bind the complete result to the captured
population and recipe. Keep the historical `dataset_rows` authority intact.

Capture must hold no mutable graph aliases after ownership is released. A complete
first representation can serialize every node and replay anchor; its cost is
O(N + E + total history lengths), not O(selected rows). This can reverse some of
the savings from deferred anchors. Measure capture occupancy, consumer CPU and
elapsed time, total bytes and peak memory separately. Moving work to Dataset is
not eliminating that work.

Before enabling the handoff, reserve capture publication and concurrent output
capacity under existing workspace/scratch/floor limits. Keep admitted sources
pinned across later Growth and source coalescence. The current prepared-tensor
retirement proof does not authorize removal of population captures. Conservatively
retaining them under the absolute workspace cap preserves evidence, but grows with
history and can exhaust capacity; it is not a bounded-count retention design.
Checkpoint construction must enumerate every capture file explicitly and validate
its domain contract even when no Dataset has yet been accepted. Keep independent
cold validation and the four-worker checkpoint barrier.

Required adoption evidence includes source/output mutation and corruption refusals,
interruption before and after publication, original-deadline exhaustion, pinned
admitted sources, pending-source coalescence, checkpoint dependencies, independent
cold recovery, real accepted Growth during Dataset preparation, and representative
total cost and memory/storage bounds. Identical fixed-source outputs do not imply
identical asynchronous trajectories: generation cadence, model age and activation
timing must be reported separately. Scientific launches retain their own explicit
authorization and configuration identities.

### Shared-segment candidate: qualification method and retained negatives — 2027-01-01

This is evidence for an unpublished, disabled candidate, not adoption of the
transport above. Source `86cff8d4e0cf9b10374ce5c1bededc99334ae98b`, tree
`c742a19e1809d7ce3ed58048b8b571f55886ebee`, exports newly encountered physical
anchors into shared immutable segments and retains a complete projection for each
Source. Its wheel SHA-256 is
`572b7deff8ec8ba409e193dd3998a0bda45ebd6b5579067996ca797078fde6a9`;
702 installed members and 78 focused cases were qualified. Those checks do not
establish a throughput benefit or satisfy the outstanding strict static checks.

The fixed fixture uses seed 1729, eight selected rows, a 256-node ceiling and three
complete natural expansions. A batch request of one new node is checked after an
entire expansion; the observed populations are 67, 159 and 230, not increments of
one. Every completed arm retains three accepted cohorts, a complete cut and a
fresh-process comparison of the restored graph and native payload. Complete JSONL
parity includes metadata and key order, without normalization.

Retained failed attempts are part of the evidence:

| Attempt | Disposition |
| --- | --- |
| `SEGMENTS_COST_01` | The 128-node fixture reached its legitimate frontier limit. The corrected ceiling is 256; the search algorithm was unchanged. |
| `SEGMENTS_COST_02` | The oracle incorrectly nested output reservations. Its completed legacy arm predates the recipe correction and is historical only. |
| `SEGMENTS_COST_03` | Complete-byte comparison failed. Fresh fixture Growth received pre-serialization policy key order while Dataset loaded the persisted recipe; production loads that same recipe for every role. Expected bytes were not retained, so this is not proof of a production divergence. |
| `SEGMENTS_COST_04` | All arms load the persisted scientific recipe before Growth, preserving recipe bytes and options. Legacy and full capture completed; the aggregate deadline interrupted segments after partial progress. This is a supervision limit, not a candidate functional failure. |
| `SEGMENTS_COST_05` | Only the missing segments arm completed, with all three complete-byte comparisons and independent cold recovery. Comparisons with the earlier completed arms are cross-attempt observations, not robust timing estimates. |
| `CONCURRENCY_01` causal | The real three-cohort trace, complete-byte comparisons and cold recovery finished. Its postprocessor then incorrectly required one Dataset publication per job; the real path publishes rows, preparation state and readiness separately. The original exit 1 is retained. Corrected analysis reuses the saved trace without rerunning the fixture. |

On that last sequential protocol, shared segments stored 230 anchor records rather
than 456 repeated records. Unique retained Source bytes fell from 767,879 to
680,618 compared with full capture. All historical projections remain retained.
Reopening the previous Source also replayed and authenticated its entire physical
content under Growth ownership: 0.335 seconds for two additional opens in this
small trace. Export counts therefore do not count all codec or validation work.
Against the historical-path arm, observed phase elapsed increased from 20.809 to
28.999 seconds and role CPU from 12.540 to 20.626 seconds; independent cold restore
increased from 1.849 to 3.553 seconds. These cross-attempt sequential costs alone
neither establish nor rule out a concurrent critical-path benefit.

The subsequent candidate-owned `scripts/measure_morpion_population_handoff.py`
probe separates two questions. Its causal mode stops the original population iterator
after the shared extractor has consumed one real row, requires accepted Growth
beyond that Source, then completes extraction, exact output comparison and cold
recovery. This explicit barrier proves ownership, not performance. Timed modes
add no pause and no extra Growth-side Dataset oracle. They observe original
admission, extraction and acceptance calls while the same installed candidate runs
with the persisted opt-in off/on. Both schedules move one existing Growth
expansion before the first Training and omit the corresponding later expansion.
The serial control finishes Dataset before that expansion; the concurrent arm
starts it after Dataset admission. This holds useful work and model-use order
constant while changing the opportunity for overlap. It is an explicit controlled
schedule, not a reconstruction of production throughput.
The primary comparison is legacy-concurrent versus segments-concurrent: the
legacy path already permits Growth to overlap Dataset's work after materializing
its rows. Serial controls must not assign that existing benefit only to P3.

Report full request-to-completion critical path separately from overlapping phase
sums, useful accepted Growth during the job and during actual extraction, total
CPU, activation/model age, capture ownership, prior-source reopening, cut/cold and
retained bytes. Boundary RSS samples are not peaks; cgroup memory charges are not
process RSS. Scheduling can legitimately change later sources and model timing,
so cross-trajectory byte equality is not asserted. Fixed-source parity remains an
independent obligation. No result from this fixture predicts B5-scale benefit.

For the first controlled joint window, let `P` be Growth-owned input preparation,
`G` the following accepted expansion and `D` the admitted Dataset job. The
uncontended lower bound is `P + max(G, D)`, whereas the serial control does
`P + G + D`; publication contention and supervision add cost. Extra capture or
prior-source verification inside `P` cannot be hidden behind Dataset. This bound
helps distinguish work moved outside ownership from work eliminated. It does not
replace measured accepted progress, complete-path timing or cold/recovery costs.

### Shared-segment result: concurrency works, adoption remains refused — 2027-01-01

The causal trace accepted Growth G3 while the original shared extractor was
consuming Source G2. All three complete-byte comparisons and independent cold
recovery passed. Eight subsequent timed arms, two observations per cell in
alternating orders, also completed three cohorts and cold recovery. They used the
same 702-member installed candidate, fixture and dependency identities, with two
logical CPUs, one numerical thread per process and a 4 GiB cgroup limit. No
Dataset pause or extra Growth-side oracle was present in these timed arms.

The measured harness SHA-256 is
`1f93635322f1bc729a23ff5e2b7602ae5f4859950b2d3a835067b76c40f3eebf`.
All eight arms had identical scientific Dataset options, accepted 229 new nodes
and ended with 230 nodes. Their accepted Sources were G2, G3 and G8, with model
ages of 3, 4 and 2 generations at completed activation. These are observed values,
not an assumption that asynchronous trajectories must always match.

| Mode | First joint acceptance, seconds (range) | Three-cohort accepted-work elapsed, seconds (range) |
| --- | ---: | ---: |
| Legacy, serial control | 2.187–2.250 | 16.139–16.300 |
| Segments, serial control | 2.644–2.668 | 23.649–24.082 |
| Legacy, concurrent | 1.451–1.460 | 15.569–15.785 |
| Segments, concurrent | 1.832–1.858 | 22.886–23.077 |

The primary concurrent comparison therefore remains unfavorable. Median joint
acceptance took 1.845 rather than 1.455 seconds; useful accepted-node throughput
was 9.965 rather than 14.608 nodes/second over the three-cohort interval. Whole
process CPU, including startup, cut and cold work, was 40.905 rather than 30.431
seconds; external process elapsed was 44.487 rather than 34.086 seconds. These
are descriptive two-observation medians and ranges, not statistical estimates or
predictions for B5.

Both concurrent modes execute real Growth while Dataset works. In both segments
observations, 92 new nodes were accepted before Dataset finished its first job.
That acceptance occurred after the 0.044-second extraction had finished; no timed
arm demonstrates an accepted publication inside that short extraction interval.
The separately labelled causal barrier proves that the ownership contract permits
it. The historical concurrent arm finished its shorter Dataset job before Growth
accepted, yet still had the better joint critical path. Counting only publications
inside the job would reward a longer Dataset job and misstate useful throughput.

Concurrency saved 0.811 seconds of the first segments joint window versus its
serial control, but also saved 0.764 seconds for legacy. The additional overlap
benefit was about 0.047 seconds; it did not offset the 0.437-second serial gap.
First-source preparation occupied Growth's tree for 0.431 rather than 0.209
seconds. Across the trace, segments added eight Growth-side capture-reader opens
totalling about 1.650 seconds; that includes prior-source reopening and independent
source validation, not just serialization. Live phase CPU rose from 10.755 to
19.670 seconds. Moving extraction outside Growth did not eliminate this repeated
authentication work.

Complete-cut elapsed was 4.063 versus 2.490 seconds, and independent cold restore
was 3.498 versus 1.783 seconds. The candidate retained 681,265 Source bytes versus
109,987 for legacy, including 521,572 projection bytes and 156,526 shared segment
bytes. Physical sharing avoids duplicate exported anchors, but every historical
projection remains a dependency of accepted-cohort, Training and cold validation.
The absolute workspace cap still bounds failure, not history length or steady
storage consumption.

Boundary sums of process RSS were approximately 1.59–1.60 GB; they double-count
shared pages and are samples, not peaks. Recorded in-flight cgroup peak charges
were approximately 1.22–1.25 GB, distinct from RSS and not a final full-run peak.
The unit's final printed sub-megabyte peak contradicted those in-flight readings
and is unusable as whole-process memory evidence. Actual affinity, cgroup limits
and thread counts were verified in all four roles. The 4 GiB limit was preserved;
no memory-efficiency improvement is claimed.

Keep the candidate disabled and out of adoption. The missing benefit is now an
observed end-to-end result on this bounded fixture, not an inference from summed
sequential phases. Any future proposal must reduce Growth-owned capture or repeated
independent physical validation and address historical projection lifetime without
persisting unverified trust. It needs a new, explicit contract and representative
evidence; this result does not authorize another transport variant, a scale campaign
or a scientific launch. Pylint/type qualification and compiled Rust adoption remain
unresolved; passing Ruff and these Python fixtures does not substitute for them.

For scaling, distinguish the immutable anchors from each generation's mutable
projection. Writing new anchors can follow the changed population, but projection
construction and full physical authentication still traverse the population.
Retaining every projection grows with the sum of historical population sizes;
complete-cut and cold consumers still inspect those admitted dependencies. The
three observed sizes (67, 159 and 230) do not establish an asymptotic timing slope.
They expose the work that a larger fixture must account for, rather than justify
extrapolating the small throughput ratios.

Coherent source identity, complete scientific checks, atomic acceptance and
independent cold validation remain necessary. Reopening the same physical content
at several consumers is measured repeated work, but those consumers protect
different trust boundaries; removing it requires an explicit scoped reuse contract.
Here the additional overlap benefit would need to exceed the 0.437-second serial
gap, compared with the observed 0.047 seconds. The 0.044-second extraction alone
cannot explain such a gain on this fixture. A larger/deeper population could change
that balance, as could contention, so this is a measured local break-even condition,
not a universal rejection of asynchronous Dataset preparation.

### Cumulative qualification and B6 readiness

The accepted configuration retains the existing Growth-owned Dataset preparation
and the P1/P2/P4/P5 improvements; it does not adopt the disabled P3 transport.
The narrowly proven P6 path needs the ordinary exact-head installed/static and
documentation gates before integration. Milestone measurements cannot be added
to predict a total speedup.

| Remaining qualification question | Required evidence and decision |
| --- | --- |
| Cumulative performance versus the original B5 source | Bind both installed identities, dependencies and the final accepted configuration. Reuse earlier complete-output comparisons only for unchanged inputs; compare cold and successive-generation work, CPU, memory, retention, checkpoint and restore together. Earlier extraction gains exclude the final P5/P6 composition. |
| Useful end-to-end progress | Keep matched deterministic work separate from independent asynchronous trajectories. Count accepted Growth and learning, model age and complete-path elapsed, not overlapping phase sums or publications inside an artificially longer job. |
| Closure, interruption and recovery | Retain the existing composed accounting/failure and independent four-role cold witnesses. Requalify changed paths; do not infer full-size final-checkpoint capacity from tiny fixtures or reuse a frozen experiment's permission. |
| Resource and scientific readiness | Record the proposed source, recipe, absolute budgets, checkpoint/closure policy and fresh resource preflight. B6 remains a separate scientific authorization, not a consequence of successful engineering CI. |

No additional transport variant or scale campaign is implied by this checklist.
The next decision is whether the final qualified synchronous configuration has
sufficient representative evidence for a scientific proposal. Missing scale evidence
and any remaining performance risks must stay visible in that proposal.

## November 2026 snapshot

The remainder is a retained source-pinned review, including its then-current
"default-off" and full-activation wording and B4 research questions. Those are
historical claims, not current fresh-run defaults. Use the current entrypoints
above and the recorded recipe for an existing run.

> **Source-reviewed snapshot:** 2026-11-17, local C6 integration on shared
> `308e04f524369733c2acdbc38876b86ac1013be5` (reviewed main `4c882db5`, C2–C5).
> This candidate is not deployed or fully qualified. Exact source and validation
> identities belong to the C6 delivery receipt; remote/FULL qualification requires
> the owner's integration gate.
> This is an index of **implemented contracts**, not a new design, a readiness
> certification, or permission to enable experimental policies. Read the source
> at the pinned commit for exact behavior. Later changes must update this map.

## Why this page exists

Chipiron has several overlapping-looking Morpion bootstrap entrypoints:
historical single-process and artifact-pipeline modes, the opt-in closed
scientific publication/atomic activation path, and newer continual coordination
policies. The names *Reevaluation*, *refresh*, *promotion*, *Training* and
*activation* do not denote interchangeable operations. Older design and
implementation reports are retained as historical evidence; some describe
features that were incomplete *at their original commit*. This page records the
current source-level boundaries to prevent inventing a second implementation.

Review coverage includes the entrypoints, contracts and cross-boundary files named
below. The original architecture review did not exhaustively verify every branch.
C6 adds focused integration, native-state, mixed-source, promotion and recovery
tests; it does not replace the separately authorized final FULL qualification.

## One-page process and authority map

```text
chipiron-bootstrap start / lifecycle
                  |
         monitored supervisor
                  |
   +--------------+---------------+------------------+
   |              |               |                  |
 Growth        Dataset          Training         Reevaluation
 process       worker           worker           worker
   |              |               |                  |
   |     immutable published   accepted results   pinned tree
   |          source           + own Adam/weights  snapshot
   |              |               |                  |
   |              +---------------+                  |
   |                separate acceptance              |
   |                          |                  neural estimates
   |                optional accepted promotion      |
   |                          |                  immutable singleton
   |                   Growth-owned activation  reevaluation patch
   |                          |                  |
   +--------------------------+------------------+
   |            one authoritative tree/commit owner
   |      apply eligible patch -> Anemone backup
   |      grow -> closed export/checkpoint -> durable run_state
   v
 immutable generation publications, accepted receipts/cursor, model binding
```

The four roles may run in different processes. **Computing an evaluation
asynchronously is already implemented.** Concurrent mutation of a single
authoritative live tree is **not** implemented or desirable: Growth applies
reevaluation results at its owned boundary. Persistent workers reuse Python;
the accepted-runtime owner can also retain Growth's graph. In explicit fresh
live mode, that graph advances across scientific interactions and the four roles
park together for a complete recovery checkpoint. Dataset and Training still
consume immutable inputs; they never share mutation authority over the graph.

Dataset completion authenticates its immutable accepted Ready reference. Training
may already have admitted or consumed that exact Ready before Dataset returns;
the transient `ready` slot is therefore not a publication receipt. Job ownership,
source identity and the original acceptance deadline still fence completion.

## Which entrypoint is which?

| Entry point / owner | Implemented responsibility | Explicit non-responsibility |
| --- | --- | --- |
| [`operator_cli.py`](../../src/chipiron/environments/morpion/bootstrap/operator_cli.py), [`lifecycle.py`](../../src/chipiron/environments/morpion/bootstrap/lifecycle.py) | Operator `start`, current-run selection, preview and controlled native resume | Does not recreate scientific configuration, train or maintain another coordinator |
| [`launcher.py`](../../src/chipiron/environments/morpion/bootstrap/launcher.py) | Routes `--scientific` stages and explicit prepare/run/activation operations | Does not authorize a stage by the CLI flag alone |
| [`continual_operator.py`](../../src/chipiron/environments/morpion/bootstrap/continual_operator.py) | Owns monitored four-worker supervisor/resources | Scientific work scheduling is elsewhere |
| [`persistent_worker.py`](../../src/chipiron/environments/morpion/bootstrap/persistent_worker.py) | Reuses Python and delegates accepted graph retention or explicit live boundaries to the existing Growth owner | Does not grant another worker graph mutation authority |
| [`pipeline/stages.py`](../../src/chipiron/environments/morpion/bootstrap/pipeline/stages.py), [`pipeline_orchestrator.py`](../../src/chipiron/environments/morpion/bootstrap/pipeline_orchestrator.py) | Actual stage entrypoints and per-generation artifact dispatch | The local sequential `loop` path is not a replacement for four scientific workers |
| [`runtime/runner.py`](../../src/chipiron/environments/morpion/bootstrap/runtime/runner.py) | Adapts the Morpion game to one Anemone search runtime; Growth, checkpoint, export and patch APIs | Does not own a second generic search-value/backup implementation |
| [`generation_publication.py`](../../src/chipiron/environments/morpion/bootstrap/generation_publication.py), [`generation_publication_io.py`](../../src/chipiron/environments/morpion/bootstrap/generation_publication_io.py) | Closed capsule, model binding, read pins, Growth ownership and immutable publication | Discovery files do not supersede committed `run_state.json` |
| [`checkpoint_patch_receipts.py`](../../src/chipiron/environments/morpion/bootstrap/checkpoint_patch_receipts.py) | Exactly-one-committed-effect patch receipt and accepted cursor in durable Growth state | Producer publishing a patch does not commit its application |
| [`dataset_publication.py`](../../src/chipiron/environments/morpion/bootstrap/dataset_publication.py) | Dataset proposal, source identity, admission and acceptance | Does not promote a model |
| [`training_publication.py`](../../src/chipiron/environments/morpion/bootstrap/training_publication.py) | Immutable Training results, candidate continuation/selection and acceptance | Acceptance is not model activation |
| [`model_activation.py`](../../src/chipiron/environments/morpion/bootstrap/model_activation.py) | Growth-owned cold activation: full refresh by default, or fresh opt-in `owned_cold_model_only_v1` | No second scheduler, mutation owner or prediction authority |
| [`reevaluation_worker.py`](../../src/chipiron/environments/morpion/bootstrap/reevaluation_worker.py) | Independent active-model inference over bounded saved-snapshot windows | Does not mutate Growth's live tree or authoritative checkpoint |
| [`reevaluation_patch_consumer.py`](../../src/chipiron/environments/morpion/bootstrap/reevaluation_patch_consumer.py), [`runtime/reevaluation_patching.py`](../../src/chipiron/environments/morpion/bootstrap/runtime/reevaluation_patching.py) | Growth applies accepted direct-value patches and uses native Anemone propagation | Does not implement its own minimax/maximum backup |

## Distinguish the three execution families

1. **Historical inline/single-process bootstrap** is implemented in
   [`bootstrap_loop.py`](../../src/chipiron/environments/morpion/bootstrap/bootstrap_loop.py)
   and its `cycle_*` helpers. It remains a compatibility path.
2. **Artifact-pipeline/four-worker execution** uses the same stage entrypoints,
   worker claims, immutable files and a separate Reevaluation producer. Its
   older `active_model.json`-driven examples remain in the operator README,
   but are **not** the scientific model-authority contract.
3. **Opt-in scientific continual execution** requires fresh prepared genesis,
   checked installed source/runtime, closed scientific publication, accepted
   Dataset and Training, and Growth-owned model activation. The
   [`learning_schedule.py`](../../src/chipiron/environments/morpion/bootstrap/learning_schedule.py)
   policy dispatch can select no window, bounded lookahead, ready-result
   lookahead, or `bounded_continuous_v1`. For the latter,
   [`continuous_contract.py`](../../src/chipiron/environments/morpion/bootstrap/continuous_contract.py)
   defines six wire slots, [`continuous_transitions.py`](../../src/chipiron/environments/morpion/bootstrap/continuous_transitions.py)
   proposes transitions, and the `continuous_dataset`, `continuous_training`,
   `continuous_publication`, `continuous_lifecycle`, `continuous_resources`
   and [`promotion.py`](../../src/chipiron/environments/morpion/bootstrap/promotion.py)
   modules bind them to real admission, resources, common validation and durable
   publication. It does **not** replace Growth's tree owner or add a new optimizer.

The `bounded_continuous_v1` policy remains explicit/default-off. Its activation
default mode is `owned_cold_full`. Fresh genesis may explicitly select
`owned_cold_model_only_v1`, preserving the same six slots and promotion comparison. Do not describe successful
isolated pilot results as default-on or production-certified behavior.

## Persistent dispatch and cleanup observations

The opt-in phase collector in
[`persistent_worker.py`](../../src/chipiron/environments/morpion/bootstrap/persistent_worker.py)
times the actual dispatch, dispatch identity reads, post-dispatch Growth validation
and Dataset reader disposal. `worker.dataset_idle_admission` measures the fresh
owned decision; `dispatch.skipped.dataset_idle` counts accepted idle proofs, not
false returns. `worker.idle_process_checks` contains the retained session/child
checks on those attempts. `worker_cleanup` remains the inclusive operational
boundary; its nested `worker.cleanup` phase separates split-cache clearing, GC,
the CUDA initialization check, synchronization, allocator cache release, owned-session
scan and descendant scan. CUDA operations run only for an initialized context.
A known session survivor still refuses before the descendant scan; a skipped
scan is counted explicitly, not assigned a measured zero cost. Cache-clear counts
mean completed calls; the GC count is the collector's returned object count, not
bytes reclaimed. No extra cache inspection or scientific read is performed.

[`live_worker.py`](../../src/chipiron/environments/morpion/bootstrap/live_worker.py)
can retire prepared inputs before Dataset returns `False`. `dataset.retirement`
therefore records its own admission, attempted/completed/deferred key operations
and successful job finish. A completed key operation is the existing retirement
function's `True` result, not a byte-reclamation measurement. Dataset admission and
finish are separate counters, as are the three false-return reasons: the phase is
not running, no eligible generation, or an input request was published. A failure
after admission does not increment finish. The historical `dispatch.no_work_reported`
counter still denotes only a false Boolean; `dispatch.false_return_work_unknown` makes its limit explicit. Retirement and input requests can be real work during
such an invocation. Other uninstrumented work remains unknown.

These observations use the existing bounded detail slots and cumulative summaries.
Inclusive parent and child timings overlap; use `self_s` only to exclude observed
direct children, not as exclusive CPU time. A dispatch span's failure count includes
typed admission contention that the existing loop handles; the dispatch outcome
counters distinguish that refusal from a fatal failure. Disabled collection,
interrupted writes and dropped observations cannot establish zero cost. Cleanup,
identity verification, heartbeat clocks, ownership and supervised deadlines are
unchanged. See `test_morpion_cleanup_attribution.py` and the existing persistent
worker/phase-trace regressions.

## Current Reevaluation: exact producer → consumer sequence

The separate producer is real; it is **not** a proposed B4 component.

### Live promotion: bounded admitted-work drain

A verified promotion closes **new** live Reevaluation admission. The shared
`promotion.verified` binding authenticates the existing reservation, comparison,
candidate and current incumbent; both Growth and Reevaluation use it. The producer
checks it under existing producer → publication ownership, before requesting a
new input or admitting a job. Comparison publication uses the same publication
ownership, so admission is ordered before or after verification. Retain decisions
leave admission open. No new persistent flag or scheduling algorithm is added.

```text
Reevaluation                             Growth / Training
 producer + publication ownership
 admit existing job
 release publication; retain producer
 infer bounded batch  <------------------ publish VERIFIED promote comparison
 publish old-model packet; finish job
 release producer
 next admission refuses                  acquire producer → tree → publication
                                         apply admitted packet; accept; exact ACK
 next admission still refuses            acquire same ownership; activate once
 next admission uses new model           accept normal Growth / next learning source
```

An earlier job keeps producer ownership through selection, inference and packet
publication. It is honored even if verification occurs during inference. Growth
cannot activate until that producer releases ownership. Existing input hints are
not job admissions; materialization already underway may finish without advancing
the Reevaluation cursor. Publication, ownership, deadlines and resource refusals
remain authoritative. A failed or uncertain acceptance does not permit discarding
packets, granting new credit or retrying blindly.

#### Why completion of the whole pass is unnecessary

Schema3 binds an incomplete pass to its finite source inventory independently of
the active model. `rolling_source_generation` and `_validate_rolling_prefix` in
[`reevaluation_transaction.py`](../../src/chipiron/environments/morpion/bootstrap/reevaluation_transaction.py)
already preserve the accepted continuation through model changes. Existing
[`rolling tests`](../../tests/environments/test_morpion_rolling_reevaluation.py)
exercise A → B → C within one pass and reject stale-model inference. Completing a
pass means covering its inventory, not making every value equally fresh.

| Considered policy | Work after verification | Consequence |
| --- | --- | --- |
| Finish the whole pass | Remaining old-model batches of that fixed source, then activate | Activation latency and additional old-model applications scale with the unvisited source prefix. The pass may already contain predictions from multiple models. |
| **Adopted: finish admitted work** | Existing mailbox/queue and any already-admitted batch, then activate | Resume the same source at its accepted cursor with the new model. Earlier freshness changes model-age/EMA/search scheduling; this consequence was explicitly approved. |

The retained pre-implementation comparison used a 159-node graph and 67-node source.
Finishing the pass admitted three additional batches and activated at generation 8;
admitted-work-only activated at generation 5 with cursor 38 preserved. Accepted
old-model rows / numeric rows actually applied were 67/1 versus 32/0: repeated
predictions must not be reported as numeric EMA updates. These are tiny controlled
observations, not a scale benchmark or attribution of the historical 76-minute gap.

#### Progress bound and actual scheduling assumptions

For one fixed VERIFIED promotion, assume valid bounded packets, terminating
admitted work/I/O and fair ownership scheduling. There is at most one in-flight
producer job. After it finishes, no new packet enters the old-model drain.
`reevaluation_queue.promote` folds the finite queued suffix into one proposal; a
pre-existing mailbox may require a separate first drain. Hence at most two
accepted drain interactions and one activation follow producer completion. A
conservative row bound is existing mailbox rows + queued rows + one admitted
chunk, possibly double-counting mailbox/queue overlap. No wall-clock promise,
deadline renewal or fair-kernel-lock guarantee follows.

`ResolvePromotion` preserves a later pending opportunity. However live
`continuous_publication.on_publication_owned` offers Dataset sources only when
an accepted **Growth cycle changes**. Drain and activation generations do not
supply new learning input. Between Growth cycles, the finite pending-source,
Dataset, Ready, cohort, pending-opportunity and reserved-opportunity slots can
supply only finitely many resolutions: consumed source generations advance and
cannot be trained repeatedly. This prevents a self-sustaining chain of promotions
fed solely by its own drain/activation generations. Existing learning debt,
resource and source-validity gates still apply; progress assumes their admitted
work terminates or reports a failure.

After the first activation, a new comparison is not admitted until the current
incumbent has an accepted cursor or a valid queued cursor prefix naming that
model. This uses the existing transaction/queue authority under publication
ownership; it adds no flag, deadline or second progress ledger. Queue planning
checks bounded storage and the exact cursor chain. The shared proposal-identity
validator then checks workspace/epoch/producer, scientific source, patch/cursor
fields and numeric provenance, and the prerequisite binds the exact model
envelope to the committed incumbent. It does not reread graph/model payloads.
Full prefix, model-byte, EMA and receipt validation still belongs to the existing
producer/consumer acceptance paths; identity evidence alone never accepts science. A queued prefix
is deliberately sufficient: promotion debt may already block ordinary Growth
from accepting it. Requiring accepted EMA first would create a circular wait.
The next verified promotion still drains that prefix before changing the model.
While that comparison waits, Training discovery respects the existing
unreserved-promotion priority in `AdmitCohort`: a newer Ready remains retained,
and the worker yields instead of treating its expected admission refusal as a
fatal error. Recovered controlled schedules give Reevaluation the same turn on
both sides of their scientific oracle.

Thus an adversarial ordering that repeatedly runs Growth, Dataset and Training
first cannot close Reevaluation admission again before one current-model batch.
The producer remains eligible through those comparison attempts, rather than
needing to win an arbitrarily short gap. Progress still assumes fair scheduling
of continuously enabled work, terminating ownership holders/I/O, sufficient
resources and unexpired real deadlines. There is no FIFO flock or wall-clock
promise. A finished finite source moves to a later accepted inventory; incomplete
source cursors continue unchanged. An empty inventory is invalid (every valid
live graph retains its root); all-exact or numerically unchanged rows still count
as traversal and do not require a fictitious numeric EMA update.

The production regressions exercise two genuine consecutive promotions and the
opposite schedule: favor Growth/learning until debt blocks Growth, preserve that
wait through a complete cold cut, then publish a current-model packet and resolve
a genuine comparison without a debt/admission cycle. They also give the producer
every closed-gap turn and retain real losses rather than force improvement.

**Dataset cadence remains generation-based after the cycle-change guard.** An
eligible Growth publication must also satisfy `generation % dataset_every_generations
== 0` (and generation > 1). Fewer drain generations can therefore shift which
subsequent Growth cycle lands on that modulo, even with the same configured
cadence. Neither changing cadence to cycles nor silently normalizing this shift
is part of the admission fix. Ordinary sealed-head freshness repair is a separate
orchestrator path, not an extra live offer at every drain.

#### Recovery, evidence and timing

[`test_morpion_live_promotion_liveness.py`](../../tests/environments/test_morpion_live_promotion_liveness.py)
uses the actual gate, real models/comparisons and deterministic IPC, with no sleeps
or synthetic losses. It checks refusal at every producer gap, an admitted inference
straddling verification, queued-prefix/cursor/epoch preservation, genuine retain,
interruptions, stale authority/revision and deadline failure. A full native cut
restores exact graph, prediction origins, application ledger and cursor. Ordinary
queue tests cover interrupted ACK and a legacy mailbox plus queued tail.

Growth alone applies EMA, accepts the cursor and then ACKs exact bytes. Activation
changes epoch once without replaying either. Interrupted live acceptance is fenced
and cold restoration returns the last complete cut; uncheckpointed work may be
recomputed. Ordinary durable receipt deduplication does not make every live
acceptance durable or authorize a scientific restart.

Existing bounded diagnostics now expose matching `promotion.verified`,
`promotion.reevaluation_wait` and `promotion.accepted` events by reservation
identity, with generation/cycle/epoch and drained packet/row counts. Subsequent
`growth.accepted` events identify real search resumption. Join timestamps only in
matching experiment/boot/monotonic domains. Missing endpoints after retention or
restart mean an unknown interval; cumulative counts cannot reconstruct it.
`promotion.producer_wait` measures only lock acquisition;
`promotion.patch_apply` is nested packet validation/application;
`promotion.interaction` includes the existing execution through accepted
publication and ACK. They are inclusive/nested spans, not additive costs, and
none alone is VERIFIED-to-activation elapsed time. The latter requires a valid
paired event interval and includes other scheduling/preparation costs.

1. The scientific launcher dispatches
   `run_morpion_reevaluation_worker_once(...,
   use_streaming_sharded_reader=True, allow_scientific_v2=True)`.
   [`reevaluation_worker.py`](../../src/chipiron/environments/morpion/bootstrap/reevaluation_worker.py)
   requires managed execution for the scientific worker, finds an active model
   through committed sealed authority, and selects the latest published
   suitable tree snapshot. Non-scientific legacy mode has different discovery.
2. A source manifest is pinned; the bounded sharded
   [reader](../../src/chipiron/environments/morpion/bootstrap/sharded_training_reader.py)
   selects sorted node IDs through the historical circular cursor, or the fresh
   schema-3 finite rolling cursor. The built-in evaluator
   loads the pinned bundle, reconstructs selected Morpion states, predicts
   nonterminal direct values and preserves stored terminal scores.
3. **Historical schemas retain a model-bound cursor.** `cursor_matches_active_model` compares
   evaluator generation, name and bundle path. A mismatch resets the next
   selection to the beginning and resets the completed-pass count. Tree
   generation alone does not reset it. A full-pass count measures cursor wraps,
   not freshness against every future/new model. Schema 3 instead freezes one
   source inventory and accepts exact finite prefixes without wrapping a packet.
   Model switches preserve its source, continuation and pass count; future Growth
   IDs enter a later pass. Incomplete sources remain retention roots. Completion
   records traversal, not a claim that all direct predictions use the newest model.
4. Inference runs outside the Growth mutation ownership boundary.
   [`reevaluation_publication.py`](../../src/chipiron/environments/morpion/bootstrap/reevaluation_publication.py)
   creates **one** immutable `pipeline/reevaluation_patch.json` via
   create-only publication. A pending patch blocks additional publishing;
   the producer does not replace it. In the atomic protocol it carries the
   **proposed** next cursor, but does not advance the accepted cursor.
5. A verified model activation that supersedes a worker's captured model
   currently **discards the unpublished batch**. It does not allow a patch for
   the previous evaluator to overwrite the new committed model. See
   [`reevaluation_activation.py`](../../src/chipiron/environments/morpion/bootstrap/reevaluation_activation.py).
6. At a Growth-owned boundary, `GrowthPatchReceiptSession.apply()`
   validates patch ID/bytes, source generation, producer/cursor evidence and
   the **exact current model**. It applies the patch through the live runner.
   Native [Anemone value propagation](https://github.com/victorgabillon/anemone)
   updates affected ancestors/selector. A patch-driven save commits the
   checkpoint, receipt **and accepted cursor** together through durable
   `run_state.json` replacement. Publication and acknowledgement are
   distinct; crash recovery deduplicates accepted patch IDs.

Consequences: Reevaluation computation and Growth can overlap, but the consumer
only incorporates a patch at a Growth boundary, under the single owner. Patch
application may force checkpoint/publication work; very small frequent patches
can hurt total throughput. Workers do not directly edit saved checkpoints.

### Model authority is different in scientific mode

For the current closed scientific path, the authoritative evaluator is the
sealed committed generation's `active_evaluator` pinned to the model bundle.
`pipeline/active_model.json` is a repairable projection/discovery aid, **not**
a second activation authority. [`model_activation.py`](../../src/chipiron/environments/morpion/bootstrap/model_activation.py)
requires a verified accepted Training model, an explicit request or accepted
automatic promotion path, Growth ownership, complete certificate preflight,
the genesis-selected operation, and an atomic checkpoint/scientific commit.
An accepted Training cohort can legitimately retain the incumbent; each
candidate's accepted weight/Adam lineage continues separately.

Default `owned_cold_full` activation retains the synchronous native full refresh
and its original request/completion policy. Fresh model-only genesis requires
tracked actual origins, rolling schema 3 and explicit Dataset targets. Its sealed
genesis descriptor authenticates a distinct versioned policy; requests use schema
3 (explicit) or 4 (reserved continuous promotion), and completion schema 2 records
an evaluator switch with zero rewritten nodes, without a full-refresh assertion.
Historical workspaces cannot adopt this mode in place.

Both operations cold-restore a private runtime, verify certificates, drain one
valid pending old-model patch through the existing receipt/cursor commit, pin the
exact accepted candidate and use the same checkpoint/capsule/run-state commit.
Model-only uses the supported runner `switch_model_evaluator()` capability and
Anemone `set_evaluator()`. Existing direct/tree/effective values, proofs, edges,
selector and RNG remain unchanged; only future native direct predictions use the
new evaluator. Later accepted bounded patches update earlier nodes through native
propagation. A novel old-model packet refuses; an exact accepted retry only repairs
projections. Failure discards private RAM; a committed drain remains authoritative
if activation fails afterward. Existing automatic renewal validates that precise
adjacent drain before issuing another bound request.

C3 actual-write evidence and immutable creation IDs are sealed inside the same
capsule as the checkpoint. In the combined rolling/tracked path, C5 binds the
mixed header *after* origin evidence preparation and *before* export validation,
inventory, seal and run-state replacement. Header, descriptor and generation
identity share the same reference. Both readers call the real committed-origin
reader and authenticate every source node, including rows excluded from Dataset.
Derived tree/effective targets do not acquire a single neural model stamp.
C3-only homogeneous and fully untracked historical paths retain their contracts.
Model pins and origin sidecars survive checkpoint/science retirement; incomplete
rolling sources additionally retain their payloads.

Cold restore, certificate validation, checkpoint and export remain on the activation
path. Model-only does not establish homogeneous newest-model predictions, a
wall-clock staleness bound, learning convergence or a measured performance gain.

## Integrated J5 reliability: existing owners, stronger boundaries

The [continuous coordination contract](../morpion_continuous_coordination.md)
describes the operational sequence. J5 changes that sequence's failure handling,
not the target policy, Training selection or `owned_cold_full` activation:

- **J5.1 — Dataset backpressure and shutdown (#128).**
  [`continuous_resources.py`](../../src/chipiron/environments/morpion/bootstrap/continuous_resources.py)
  distinguishes unavailable completion capacity from invalid accounting.
  `dataset_publication.admit_dataset` releases only the unadmitted attempt's
  advisory claim; the paced worker defers that admission with pending Source,
  debt, existing consumers and their pins unchanged. No new job clock is
  created or renewed. Corrupt authority still fails. On stop,
  `continual_operator` durably records the decisive reason/clock before
  `continuous_lifecycle.close_admission` tries Growth ownership without waiting.
  If busy, supervisor acknowledgement and native reap precede the bounded retry
  under the original shutdown deadline. Finalization requires proven admission
  closure and native shutdown; uncertainty retains measured usage and pins.
- **J5.2 — authenticated terminal idle (#129).** Growth seals scientific
  node-budget termination into its publication.
  [`managed_sessions.py`](../../src/chipiron/environments/morpion/bootstrap/managed_sessions.py)
  authenticates that seal and the worker's actual live managed launch before
  raising `ManagedScientificTerminationError`. Existing persistent workers
  catch this typed refusal, including a terminal commit racing dispatch, and
  heartbeat in idle until native supervised shutdown. The finite fallback
  prevents an endless terminal wait. This authorizes waiting, never more
  scientific work; invalid/missing/stale worker evidence and unexplained exits
  remain failures. Historical unsealed runs are not migrated or refunded.
  The shutdown test fixture now hands off the actual post-`setsid` worker PID
  and verifies its published status before monitor sampling; production
  identity checks remain strict.
- **J5.3 — bounded prepared-Dataset contention (#130).**
  `prepared_dataset.borrow_continuous` computes one deadline from the original
  admitted job, capped by the original managed launch's remaining allowance
  and supervisor limit. It acquires stable Dataset then native preparation
  ownership without holding Growth while waiting. It revalidates authority
  after the stable wait and again under Growth ownership before the consumption
  commit in
  [`continuous_inputs.py`](../../src/chipiron/environments/morpion/bootstrap/continuous_inputs.py).
  Ready binding, admitted slot, claim, launch and Dataset state must still
  match. The same deadline bounds disposable recovery. Expiry refuses
  consumption/comparison completion; retries cannot renew the clock, and
  signals unwind ownership normally. Damaged inputs may rebuild only before
  consumption, for the same admitted Dataset and recipe; post-consumption
  corruption remains fatal evidence.

These guarantees are part of integrated main, while continuous scheduling
remains fresh opt-in/default-off. C6 adds the separately versioned model-only policy and actual origins above;
these J5 guarantees continue to apply to the existing owners.

## Values, targets and provenance: three different owners

- **Valanga** defines `Value` (score, `ESTIMATE`/`FORCED`/`TERMINAL`,
  outcome). It does not model model generation, wall-clock age or workflow.
- **Anemone** owns the generic node direct/tree/effective selection, proof,
  backup, DAG propagation, PV/ordering and local
  `direct_evaluation_version`. Its normal `reevaluate_nodes` updates direct
  predictions/version; `apply_node_value_updates` updates scalar values and
  propagates but **does not currently stamp a producer model identity or
  current `direct_evaluation_version`**.
- **Chipiron** owns Morpion feature conversion, model bundles, scientific
  producer/model SHA-256 identities and training-target choices. For **new**
  scientific preparation, [target policy](../../src/chipiron/environments/morpion/learning/target_policy.py)
  uses canonical exported *effective* targets by default (PR #127); explicit
  tree/direct policies and historical backed-up recipes retain their own
  compatibility semantics. Canonical effective value means Anemone's chosen
  direct-or-tree value, not necessarily the backed-up tree value.

A checkpoint/row containing mixed-old/new predictions cannot silently claim
that every direct value came from the latest model. C3 tracks actual direct-write origins separately; `direct_evaluation_version` alone is local to a
runtime and not durable model-digest proof. Do not add model timestamps to
Valanga's scalar `Value`.

## Caches and expensive work already implemented

- [`evaluator_input_cache.py`](../../src/chipiron/environments/morpion/players/evaluators/evaluator_input_cache.py)
  implements **default-off** `CHIPIRON_EVALUATOR_INPUT_CACHE=1`, scoped to
  owned candidate activation's full refresh. It stores canonical *input
  features*, not predictions or certificates. Only qualified strict CPU
  FP32 scalar flat linear/MLP recipes are supported; the normal linear-41
  admission ceiling is 20,000 total nodes. It is **not automatically attached
  to the independent Reevaluation worker** and is not a generic cache.
- [`prepared_dataset.py`](../../src/chipiron/environments/morpion/bootstrap/prepared_dataset.py)
  with [storage](../../src/chipiron/environments/morpion/bootstrap/prepared_dataset_storage.py)
  provides separately bounded, disposable accepted-Dataset preparation; it
  is not model-prediction caching or a second scientific Dataset authority.
- [`runtime/checkpoint_io.py`](../../src/chipiron/environments/morpion/bootstrap/runtime/checkpoint_io.py)
  and Anemone's native checkpoint/streaming restore supply lazy state
  resolution. The [closed snapshot](../../src/chipiron/environments/morpion/bootstrap/closed_scientific_snapshot.py)
  and [scientific stream](../../src/chipiron/environments/morpion/bootstrap/scientific_stream.py)
  are distinct from runtime checkpoint and reevaluation patch formats.
- [`managed_sessions.py`](../../src/chipiron/environments/morpion/bootstrap/managed_sessions.py),
  [`continuous_resources.py`](../../src/chipiron/environments/morpion/bootstrap/continuous_resources.py)
  and [`persistent_worker_state.py`](../../src/chipiron/environments/morpion/bootstrap/persistent_worker_state.py)
  already own original time/resource/session limits and quiescence evidence.
  Do not add competing monitors, leases, claims or process owners.

## B4: only the *remaining* experimental work

As of this source snapshot, **asynchronous inference is implemented; asynchronous
model-only activation with rolling cross-model coverage is not**. A narrowly scoped
B4 study should first verify these integration seams:

1. **Activation:** introduce an explicitly identified, opt-in scientific
   model-only commit without the current all-node synchronous refresh, preserving
   existing accepted model pins, Growth ownership, exact receipts, recovery and
   compatibility. The old complete refresh remains the reference/default.
2. **Traversal:** make the accepted Reevaluation scan cursor independent of
   evaluator identity **without** weakening batch/patch model identity.
   Continuous node coverage across growing snapshots needs a tested fairness
   invariant; a naive sorted cursor reset or wrap count is insufficient.
3. **In-flight model changes:** current model-bound proposals are rejected or
   unpublished work discarded. Decide whether to discard/retry only the affected
   batch (simple and safe) or prove a monotonic per-node provenance rule for
   accepting old-model patches. Neither may silently overwrite a newer value.
4. **Provenance:** worker scalar patch application lacks the direct-version stamp
   that native direct reevaluation emits. A durable mapping to actual model
   digests is still needed if consumers interpret mixed-model values.
5. **Science and latency:** current closed Dataset/export and activation receipts
   assume canonical source semantics. Mixed-model scientific targets need explicit
   coverage/freshness declarations or a safe refusal. Benchmark checkpoint-on-
   patch cost, application pauses and CPU contention; a separate worker is not
   zero-cost. Preserve every terminal/exact certificate and native propagation.

The C6 implementation above addresses origins, finite traversal and mixed
admission. Scientific quality, throughput and long-lived storage remain research
questions requiring separately bounded measurements.
Do not add another generic worker, event bus, tree database, backup, or model
authority before proving the existing protocol cannot supply the contract.

## Tests and reading order

Start with the entrypoint/source pair for the behavior under investigation,
then read its existing contract tests. In particular:

- `tests/environments/test_morpion_scientific_launcher.py`,
  `test_morpion_continual_operator.py`, `test_morpion_continuous_runtime.py`,
  `test_morpion_continuous_races.py`, `test_morpion_continuous_lifecycle.py`.
- `test_morpion_continuous_backpressure.py`,
  `test_morpion_continuous_shutdown_contention.py`,
  `test_morpion_scientific_terminal_workers.py`,
  `test_morpion_persistent_shutdown.py`, `test_morpion_continuous_lease.py`.
- `test_morpion_bootstrap_reevaluation_worker.py`,
  `test_morpion_streaming_reevaluation.py`,
  `test_morpion_atomic_reevaluation.py`,
  `test_morpion_atomic_reevaluation_crashes.py`,
  `test_morpion_reevaluation_activation_race.py`,
  `test_morpion_reevaluation_contention.py`.
- `test_morpion_checkpoint_patch_receipts.py`,
  `test_morpion_model_activation.py`,
  `test_morpion_model_activation_crashes.py`,
  `test_morpion_generation_publication_crashes.py`.
- `test_morpion_fenced_dataset.py`, `test_morpion_durable_training.py`,
  `test_morpion_prepared_dataset.py`, `test_morpion_target_policy.py`,
  `test_morpion_target_compatibility.py`,
  `test_morpion_evaluator_input_cache.py`.

See [operator README](../../src/chipiron/environments/morpion/bootstrap/README.md),
[continuous coordination](../morpion_continuous_coordination.md),
[normal lifecycle](../morpion_run_lifecycle.md),
[atomic Reevaluation cursor](../research/morpion_atomic_reevaluation_patch_cursor.md),
[activation](../research/morpion_atomic_model_activation.md), and
[effective target semantics](../research/morpion_effective_target_semantics_2026_11_15.md).
Their older historical implementation notes are not automatically today's
feature status.

## Required pre-change review discipline

Before proposing another Morpion bootstrap worker, coordinator, evaluator refresh,
cache, checkpoint writer or scientific schema:

1. Identify **which run family** is active (legacy loop, four-worker artifact
   pipeline, or opt-in closed scientific/continuous mode).
2. Search the **current pinned source and installed dependency** for the role,
   not only its documentation, then trace the actual launcher dispatch to the
   owning entrypoint and tests. Old research worktrees are not current main.
3. Write an **existing-versus-missing** table: which part is already implemented,
   which actual contract must change, and which other consumers depend on it.
4. Preserve **one authoritative owner** for each scientific artifact, and keep
   operational caches, proposals, projections and receipts in their documented
   non-authoritative roles.
5. State whether the proposal is **current default**, **fresh opt-in**,
   **historical compatibility**, or **research only**. Never claim production
   equivalence or speedup from a synthetic proof/prototype alone.
6. Update this map and the nearest operator document in the same PR when
   interfaces/ownership change. Do not silently rewrite historical evidence.
7. Require focused contract/crash tests and a new source/HEAD check before
   calling the change integrated. Do not merge or bypass protections based only
   on a previous green run.

This procedure limits architectural rediscovery; it cannot honestly certify
that every code path in the whole repository has been exhaustively verified.

## Version/status fence

J5.1/J5.2/J5.3 merged in order through #128 → #129 → #130 at
`2a5925be3e70b3eb736bb919c050c1aaa32a30f1`, before the B6 integration.
That J5 baseline's [post-merge CI](https://github.com/victorgabillon/chipiron/actions/runs/43878496866)
passed FULL, FAST/PR, integration, quality, strict static and aggregate gates.
This documentation refresh did not rerun those suites or a scientific pilot.
Earlier stacked-branch pilot results retain their original source identities;
they are not new experiments on this documentation candidate.

**B6 Anemone 0.4.1 is integrated through PR #132.** The current source baseline
above has tree `79038ddfc2c286c22c8db54889269b11017885c7` and pins
`algorhino-anemone==0.4.1` in [`pyproject.toml`](../../pyproject.toml).
The current scientific producer requires Anemone **0.4.1** in
[`sharded_training_v2.py`](../../src/chipiron/environments/morpion/bootstrap/sharded_training_v2.py).
Exact producer, evaluator and configuration checks still apply; this is not a
checkpoint migration. Historical 0.4.0 evidence, frozen contracts and experiment
environments retain their original identities. See the
[scientific dependency contract](../testing.md).
C6 integrates the reviewed local C3/C4/C5 contracts and the new fresh opt-in
model-only path. It remains a local candidate pending owner-authorized final
installed-package FULL qualification, review and remote integration.

Historical research reports and the September canonicalization audit retain
their dated/source-pinned claims. Their old branch, launch and unimplemented-work
instructions are evidence of those revisions, not today's operational checklist.
Use this map and the current operator/coordination contracts first. C6 changes
local runtime contracts as described above; dependency versions and historical
experiment bytes remain unchanged.

## Shared bounded learning coordination

`chipiron.bootstrap.bounded_contract` and `bounded_transitions` implement the
existing named `bounded_continuous_v1` policy, not universal scheduling rules.
Morpion's historical module paths remain supported for current configuration,
publication and recovery callers. Its configuration validation and required
flat/relational prepared inventory stay in `continuous_contract`. Canonical
encoding, digests, capacities, debts and transition decisions are unchanged.

`chipiron.bootstrap.coordination.publish_transition` publishes immutable records
before the existing owner saves the accepted state. It grants no admission or
acceptance authority. `prepared_dataset_roots` identifies active readers; accepted
history does not itself retain operational slots. The PR199 retirement service
continues to preserve independently pinned recovery-cut bytes.

### Bounded v1 selection after complete population validation

The shared [v1 selector](../../src/chipiron/utils/position_sampling.py) counts depth
capacities, reuses capped round-robin quota arithmetic, and retains only each
group's best winners in bounded heaps. It replaces the full priority/rank sorts;
it does not activate the held indexed-v2 sampler or change draws. Both Python
and native observations still enter the same Dataset consumer after independent
complete validation and canonical/split classification.

For N eligible positions, K selected occurrences and D depth groups, selection
uses two population passes, O(N log(K + 2) + D log(D + 1) + K log(K + 1)) work and
O(K + D) extra memory. Existing input inventories, canonical deduplication and
population-wide receipt statistics remain O(N). This is not a Growth throughput
claim. Historical negative slice counts remain supported by the helper; their
realized output size, rather than the negative request, defines K.
The tradeoff favors bounded temporary memory: heap maintenance can cost more CPU
than a full sort, especially without depth balancing or when K approaches N.

Stable ties are part of the v1 contract: within a depth the original encounter
order wins; across depths the retained round-robin rank, seeded depth priority and
depth win; terminal quota output precedes other strata before the final stable
priority sort. A global encounter tie breaker would change public helper results.
[The bounded-sampling regression](../../tests/environments/test_morpion_bounded_sampling.py)
compares the independent original algorithm, forces priority collisions and mixed
terminal/depth aliases, protects retained-winner/hash/sort bounds, and rejects the
old full-sort path through the real ordered-JSONL consumer. Complete capture,
excluded-node refusal, canonical identity, provenance, admission and cold readers
remain independent obligations. There is no new capability or backend surface.

### Owned public-ID lookup and the next Population boundary

The direct and EMA reevaluation callers already ask Anemone for the same public-ID
lookup. Anemone now retains that mapping at the existing `Descendants` owner;
Chipiron consumes its `Mapping` interface. Mutable/custom owners still audit the
complete population, including unrequested corrupt IDs. Explicit upstream
`enable_strict_public_ids()` admission independently validates the tree, detaches
escaped registry aliases and seals supported identities and bindings. Controlled
birth/removal maintains membership; interruption refuses strict reuse. Cold restore
validates independently and starts without the strict capability. Chipiron does
not enable it by default, serialize a trusted flag or remove scientific guards.

The [actual consumer regression](../../tests/environments/test_morpion_public_node_lookup.py)
protects direct/EMA values, complete Dataset bytes, exactly-once origins, corruption
refusal and cold runtime replacement. Two independent test-only controls preserve
outputs while restoring dictionary reconstruction or complete ID audits; the
corresponding work guards must reject them. Native already owns indexed nodes and
selected observation handles. There is one scientific update/backup algorithm;
Python ownership does not imply a new native feature or native scale evidence.
The ordinary CI dependency build pins and authenticates the reviewed Anemone
source through `.github/ci-source-contracts.json`; frozen replay identities and
published package versions remain separate from this candidate qualification.

Bounded installed comparisons measured concrete registry fixtures up to 500,000
nodes and a legal 10,018-node consumer fixture with 100 real CPU-model predictions.
Two observations per mode retain complete checkpoint, values/origins and selected
Dataset bytes. Strict application removes 20,036 ID visits; mean apply CPU is
about 78 ms versus 85 ms, while full-process CPU remains about 50.6–51.2 s and peak
RSS about 734 MB. This is no total-throughput gain. The fixture includes producer,
independent reader, neural evaluation and tracked apply, but excludes managed queue
admission/ACK. Default construction still pays identity guards and an extra slot.
See [Anemone's cost boundaries](https://github.com/victorgabillon/anemone/blob/main/docs/native_interop.md#strict-registry-cost-boundaries).
No 100,000/500,000-node application, default activation or scientific launch follows.

The next research recommendation is a **Dataset-owned derived view using bounded
pull plus optional hints**. Placement (Growth, Dataset, dedicated worker) and
communication (exhaustive push, bounded pull, hybrid) remain independent choices.
Growth remains the sole mutable-tree owner. No fifth process, new scheduler or
persistence protocol is adopted here.

```text
Growth owner -> coherent immutable response -> Population derived view -> Dataset
                 requested IDs / finite pass    per-row observation identity
```

Strict ID queries remove only their registry audit. The opt-in
`runner.observations(selective=True)` scope borrows that registry without constructing
the complete ID dictionary, order tuple or population proofs. Native uses its
existing `observation_nodes` transport without reading the full order pages. Both
use the existing selected exporter and one `project(ids, max_bytes=...)` consumer:
immutable source bytes plus JSON row bytes containing the unchanged snapshot, full
value contract and physical facts. No mutable graph, contract or nested payload
escapes. Partial, oversized or interrupted responses return no batch. The source
identifies an observation scope, **not an accepted generation or recovery root**.

Opening a Python scope still performs the complete prediction-origin audit. This
O(N) work cannot safely disappear while direct values permit unobserved writes;
strict IDs do not own those values. Warm queries reuse one scope only during the
caller's uninterrupted exclusive ownership, without intervening scientific writes.
The existing runtime/tracker/generation/model/count fences and interrupted strict
registry refusal remain active. New scopes detect unrequested direct corruption;
selected rows retain the existing legal codec/value checks. Full-population calls
still validate excluded nodes, topology, canonical representatives and provenance.
There is no claim of detecting arbitrary private mutation in O(K).

The ordinary constructors/defaults and live producer still capture, sort and export
N rows. Requesting `scope.ids` explicitly materializes the historical O(N) order.
The response path costs O(K + selected physical histories + adjacency + encoded
bytes), not simply O(K): one high-degree node can exceed the response byte cap
after its row is encoded. The cap bounds retained responses, not a hard per-row
allocation or wall-time guarantee. Physical decoding and adjacency/canonical
closure can exceed K and remain global in the worst case. The real Python
[consumer guard](../../tests/environments/test_morpion_selected_projection.py)
requests 100 IDs at distinct graph sizes, counts inventory/state/anchor/DTO work,
compares complete row bytes and rejects a test-only old inventory path. Native
transport fixtures exercise the same serializer; they are not compiled-native
scale qualification. No worker scheduling or scientific default changes here.

A small source comparison used actual 131- and 400-node graphs, two reversed-order
observations per mode and three warm 100-ID requests per observation. Complete
row bytes match. Mean scope-opening CPU fell from 0.220/0.396 ms to 0.145/0.207 ms;
traced retained scope allocation fell from 12,505/36,165 bytes to 2,215/2,151 bytes.
The full origin audit still gives cold transient allocation an N-dependent peak.
Warm response CPU remained about 14 ms in both modes (the selective means were
slightly higher), so this is an inventory/allocation benefit, not a demonstrated
consumer-throughput gain. Process peak RSS was about 329 MB including imports and
fixture construction. These source measurements are neither installed qualification,
large-graph application evidence nor a claim about asynchronous Growth occupancy.

For the smallest reviewable fairness proof, freeze an ID tuple and incarnation once
per finite background pass, then page it without restarting on births or hot-ID
requests. This deliberately costs O(N) Growth occupancy and references once per
pass, followed by O(K) ID access per page; it is not a fully bounded capture claim.
Deletions become explicit absent observations and still advance the cursor. An
existing strict registry does not promise durable birth ordinals, dense IDs or
creation order, so an O(1) high-water cursor needs an additional reviewed owner
contract. Do not invent a second index merely to disguise the tuple's cold cost.

The prototype must demonstrate completed passes during continuing Growth, bounded
count/bytes/backlog, hot-query fairness, missing/duplicate/reordered batch refusal
and independent reconstruction after interruption. Lost hints must not impair
background completeness. Compare complete recomputation for synchronous views;
a mixed-age view instead needs its own declared freshness, eligibility/sampling
bias, deterministic admission/source identity and recovery contract. All scientific
updates still apply; only derived observations may coalesce. Accepted Dataset
bytes and evidence remain immutable and pinned. Adoption requires that scientific
contract and measured cold/update/communication/memory costs; current lookup work
savings and the earlier whole-capture transport result do not establish it.

#### Three independent pull duties

The next Dataset request needs three explicit lanes, with count and byte shares
reserved for each so repeated hot IDs cannot starve either discovery or background:

```text
accepted cursor -> new creations since cursor ----+
optional hints  -> known changed IDs -------------+-> Growth-owned projection
finite pass     -> next older IDs before high-water+      -> immutable batch
                                                             |
Dataset durable admission <- source/cursor/row identities <----+
            | ACK only after admission
            +-> advance creation cursor and background position independently
```

`runner.observe_node_creation` wraps the actual `register_descendant` boundary.
Anemone's `record_tree_expansion` calls it only when `creation_child_node` is true;
connections between existing transposition nodes are separate expansions. The
callback runs after membership changes and may precede later rollback. Existing
[creation regressions](../../tests/environments/test_morpion_node_creation_observer.py)
prove that observed discoveries can outnumber surviving nodes and that a callback
failure stops immediately. Thus notifications are not committed membership or a
durable cursor. `GrowthPredictionOrigins.creation`, passed by `live_inputs` into
Dataset provenance, records scientific creation generations; it supplies neither
a total birth order nor range lookup. Value writes, edge endpoints, opening and
eligibility changes require refreshes even without a new node.

| Cursor option | Cold / maintenance / Growth occupancy | Guarantee and limitation |
| --- | --- | --- |
| Frozen ID tuple per finite pass | O(N) capture and references; O(K) pages | Simple finite-pass oracle; explicit startup/pause cost. Births join the next pass; removals consume positions as absent. |
| Existing dict iterator or generation filter | O(N) filtering, or iterator invalidation on mutation | Not a bounded cursor. Restarting on each birth can starve old nodes. Public IDs are not promised dense, monotone or never reused after rollback. |
| Owner cursor in the existing registry | O(N) independent cold admission; additional ordered-slot/ordinal storage and O(1) birth/removal maintenance must be measured | Recommended next owner extension: incarnation-scoped non-reused ordinals, tombstones and finite high-water pages. It must replace traversal bookkeeping at that owner, not create another scientific inventory or unbounded event history. Not implemented/adopted by the projection slice. |

A registry cursor must identify `(owner incarnation, admitted source, high-water,
position)`, preserve an unacknowledged immutable reply for idempotent retry, and
reject duplicate/reordered/conflicting ACKs. A successful scientific batch may
expose surviving births; rollback, interrupted registration, replacement and cold
restore invalidate volatile cursor authority. Cold reconstruction performs the
independent full validation and starts a new epoch: a cursor from its future cannot
be reused. Tombstones advance pages, with explicit gap/reset on retention overflow.
No persistent per-update event queue is needed. A bounded hint set can drop entries;
the creation lane and finite background pass must remain complete without it.
Background high-water is fixed until completion despite continuous births; a new
pass begins separately. Deletion and hot-ID adversaries must not reset that pass.

Placement and communication remain separate decisions. A Growth-owned view avoids
transfer but occupies the writer; a Dataset-owned view moves derivation off Growth
while paying immutable transport and lag; a dedicated worker adds coordination and
is not proposed. Each can use exhaustive push, pull or hybrid. Exhaustive push needs
complete mutation notifications and bounded backpressure; pull tolerates lost hints
but requires fair traversal and a freshness policy. The preferred Dataset-owned
hybrid coalesces only derived observations: every scientific update still applies.

Mixed-age sampling must declare row observation identities, maximum lag or explicit
unknown freshness, eligibility/quota/canonical-winner treatment and measurable bias.
It cannot label a mixed view as the current synchronous graph. Pin a declared
immutable admitted view and sampling recipe for reproducibility; checkpoint its
accepted identity/cursors or reconstruct and declare a new view on cold recovery.
Compare synchronous mode to full recomputation, and asynchronous mode to its own
declared contract. Before adoption, exercise omitted/duplicated/reordered replies,
lost hints, continuous births, transpositions, removals, overflow and crash-before-
ACK; account for full cold audit, transport, retained memory and actual Growth
occupancy. The current projection demonstrates only the safe first part of this
programme and does not attribute a throughput gain to the rejected full-capture
transport design.


#### Opt-in owner cursor and incremental direct provenance

The Python owner prototype now combines the existing strict registry with
`GrowthPredictionOrigins.enable_owned_audit(runtime, shadow=True)` and
`runner.population_reader()`. Enabling ownership remains explicit. Shadow mode
compares dirty-ID validation against the independent complete origin audit;
`shadow=False` enables only that qualified direct-origin delta check. Checkpoint
and publication callers still invoke the complete audit independently. No default,
Dataset admission protocol, asynchronous worker or scientific scheduling changes.

Anemone observes supported direct-value assignments on the concrete evaluation,
seals its structural/wrapper bindings and notifies the existing registry observer
on births/removals. The existing scientific evaluator, direct/EMA patch and backup
algorithms are unchanged. Origin-map admission detaches escaped aliases; ordinary
mapping mutations invalidate affected IDs, while container replacement/deletion or
bounded dirty-set overflow revokes the fast proof and retains complete audits.
Cold restore/rollback installs new objects and requires independent readmission.
Reflective private/base-dict mutation is outside this opt-in contract; the shadow
oracle deliberately demonstrates its detection. Physical state, topology,
backed-up values and eligibility retain their separate validators and exclusive
unchanged-scope requirement. This is not a complete mutation journal.

`Descendants.enable_population_cursor(capacity=...)` admits ordered weak slots
from its existing public-ID map once in O(N). It adds bounded traversal positions,
not another ID-to-node map or scientific graph. Slots use non-reused ordinals in
one volatile epoch; removed/replaced objects produce explicit absent positions.
Registration adds one slot, transposition edges do not. Slots never retain removed
node objects strongly. A capacity gap disables pages while Growth continues;
explicit O(N) readmission starts a fresh epoch. Current membership must fit the
chosen capacity, including room for births during the intended finite pass.

The reader reserves count shares independently for creations, optional hints and
background. Each pass fixes its high-water; births and hot IDs cannot restart it.
A response contains immutable source/position bytes plus the existing projected
row bytes. The one pending response replays exactly until a matching ACK; refused
or interrupted construction advances no cursor. ACK is traversal bookkeeping,
not Dataset acceptance authority. Runtime replacement, stale epochs, conflicting
ACKs and gaps refuse. Cold recovery reconstructs from the accepted graph and starts
at zero; no volatile cursor from the future is trusted or serialized as authority.
This may rediscover rows and requires the future derived-view contract to admit
idempotent observations explicitly.

Cold admission and re-admission remain O(N) and allocate O(N) bounded slots,
callbacks and detached origin dictionaries. Warm origin validation costs O(D) for
observed dirty IDs, plus existing EMA-evidence digest bytes; opening a scope after
many writes can therefore still be global. Paging costs O(K) slots including
absences; row projection additionally pays selected physical histories, adjacency
and encoded bytes. Population response bytes are bounded, but a single encoded
row can still have a larger transient allocation. The slot byte bound measures
identifier bytes plus position framing, not Python object overhead. Reader lag,
capacity resets and a fully changing population remain explicit global cases.

[Owner tests](../../tests/environments/test_morpion_incremental_origins.py)
exercise real births, direct/EMA writes, full row/Dataset parity, excluded changes,
container mutations, interrupted notification, cold replacement and the actual
three-lane producer. The prior full-audit path returns identical rows and fails the
same expected-value-read bound. The Anemone cursor regression separately rejects a
hidden inventory traversal. Native retains its existing indexed observation and
direct-revision contracts; this Python ownership extension does not claim a new
native cursor, compiled scale result or end-to-end throughput gain.


A small matched source comparison (131/400 actual nodes, two reversed-order
observations per mode) retained complete 100-row bytes before and after the real
100-ID reevaluation. Cold origin/cursor admission retained about 92/254 kB versus
4/14 kB for default scope setup and cost 2.23/3.51 ms versus 0.29/0.45 ms, including
the fixture's existing tracker attachment. Three fresh 100-row scopes averaged
14.45/14.28 ms versus 14.41/14.49 ms; the new complete producer response took about
14.7/14.6 ms. One ordinary Growth step remained about 31 ms; direct application
was 14.0/18.1 ms versus 13.7/17.4 ms. This establishes eliminated validation reads,
not an overall throughput benefit. Peak process RSS was about 336 MB including
imports and construction. A test-only prior attribute-setter control showed roughly
0.7–0.9% construction difference; it is not an installed historical-build comparison
and does not measure all default memory overhead. No default activation follows.
