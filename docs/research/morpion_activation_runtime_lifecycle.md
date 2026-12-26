# Activation runtime lifetime and publication granularity

## Implemented transaction boundary

Activation retains one tree owner and the existing queue-producer fence. Checkpoint
writing and scientific export are followed by private receipt/capsule preparation,
using the same machinery as ordinary Growth. Final publication still revalidates
the source, evaluator, pending bytes, promotion reservation and original allowances.
`run_state.json` remains the sole durable authority. An uncertain commit is inspected
through recovery; it is never blindly repeated.

An accepted old-model drain remains a separate durable publication. Native runners
supporting `ActivationDrainRuntime` keep their graph inside that activation call.
The receipt session binds this continuation to its exact accepted drain and uses
existing worker-progress/source rules to permit legitimate Dataset/Training metadata
updates. Attempt-local receipts and observations are reset only after acceptance;
creation maps, authenticated origins, native values, all graph objects, selector and
RNG state remain. The next patch therefore starts from the committed predecessor,
not from a repeated EMA application.

The transaction holds an additional lease on the initially restored capsule through
runtime disposal. Publication may close its own pins after a drain; lazy state
handles and the old evaluator still refer to the protected original source. Final
acceptance or any failed, stale, cancelled or uncertain operation disposes RAM.
Runners lacking this narrow capability retain the existing cold path. This is not
cross-job runtime reuse and introduces no persistence format or resume option.

Cold validation and all certificate checks remain complete. No generic "already
validated" flag bypasses graph/certificate checks. The existing model-only policy
identifier describes the same scientific transition; it does not promise a cold
reload between each internal drain. Model binding never relabels historical origins.

Timing children distinguish checkpoint, export, private preparation, publication
acquisition, source revalidation and final acceptance. The acceptance child still
includes several validation/publication operations; it is not pure atomic-write time.
Moving preparation outside a lock does not itself eliminate its CPU cost.

Regression references:

- `test_morpion_activation_warm_drain.py`: native cold equivalence, retained object
  identity, source lease, EMA origins, deterministic next selection, late proposals
  after sealing and invalid checkpoint observation refusal.
- `test_morpion_activation_certificate_boundary.py`: complete certificate gates and
  false-terminal rejection on both retained and cold paths.
- `test_morpion_model_activation_crashes.py`: real process death after private
  preparation and after retaining a committed drain, plus existing atomic boundaries.
- `test_morpion_reevaluation_queue.py`: multiple drain groups, ordered cursor and
  acknowledgement interruption without double EMA.
- `test_morpion_activation_phase_timing.py`: real nonblocking publication acquisition
  during private preparation, timing hierarchy and exact retry.

## Next step: one warm Growth owner (design only)

Process reuse alone is insufficient: `load_or_create` replaces RAM and successful
ordinary receipt commits currently discard it. Extend the existing dispatcher and
receipt session, rather than introduce another owner or runtime service.

Proposed narrow interfaces, subject to review:

1. `session.accepted_runtime_binding()` records a successful ordinary head's exact
   capsule/checkpoint, evaluator digest, recipe identity, cursor and origins revision.
   Create it only after durable acceptance and successful required cleanup.
2. `session.resume_accepted_runtime(state)` validates that binding using existing
   source and worker-progress rules, adopts the next attempt's pins and resets its
   observation scope. On mismatch/error, discard and use ordinary cold recovery.
3. The existing runner remains the only graph. Its handles retain pins for every
   source component still referenced; release them only after rebinding/materializing
   the affected handles. Do not retain obsolete attempt directories by accident.
4. Session/dispatcher teardown, uncertain commit, refusal and cancellation invalidate
   the binding. Do not reuse provisional no-save results under a committed-head label.
5. Keep full cold proof checks. Incremental proof reuse needs an explicit dependency
   set covering terminal facts, child completeness, direct/effective values and all
   affected parents. The current patch path already supplies all-parent propagation;
   a separate backup implementation is unnecessary.

Historical partial immutable-state copying and lazy restore already exist in the
current exporter/native checkpoint path. Preserve these simple mechanisms and
known recovery refusals. Do not revive older optimistic reuse based only on a
filename, evaluator name or generation number.

## Small evaluator-binding publications (design only)

The existing capsule descriptor would reference a complete immutable component set:
structural graph/state records, values/proofs, selector/RNG, origins and evaluator
binding. A pure switch after a validated quiescent boundary could reuse unchanged
components and write only the binding/descriptor. Native snapshot services still
encode changed graph components; the existing head replacement commits everything.

This requires an explicit new capsule/checkpoint contract: current v3 expects local
checkpoint/export members. Proposed interfaces are
`prepare_binding(previous_components, candidate, reservation)` and the existing
owned `publish` acceptance, with exact component digests and complete retention
closure. Do not create unbounded parent chains, a second HEAD, an event journal or
a compatibility bridge without an actual consumer requirement.

All readers, installed package acceptance, scientific export headers, cold restore
and garbage collection must understand the component set before publication. Old
predictions retain their old origins. An old-model drain is still accepted first;
its worst-case all-parent propagation is not constant time. Only the subsequent
pure binding cost can approach model-size plus small metadata rather than graph size.

## Selection frequency versus publication frequency

One native Growth step selects a parent and performs opening, rollout, evaluation
and backup. `max_growth_steps_per_cycle` batches these steps before the expensive
export/checkpoint/publication path. Reevaluation is integrated at the owning boundary;
its receipt, values, cursor and checkpoint must commit together. Ordinary cycles,
publication generations and individual selections are different counters.

Current coupling:

| Boundary | Required relationship |
| --- | --- |
| Selection and native backup | Complete a coherent native step; global interruption must not fabricate completeness |
| Multiple selections | Can run on one private graph without an intervening checkpoint |
| Patch acceptance and checkpoint | Atomic values/origins/receipt/cursor publication is required |
| Checkpoint and scientific export | Current scientific capsule must contain a coherent pair |
| Dataset | Reads only an accepted immutable source; need not run for every selection |
| Training | Reads accepted Dataset and continues each candidate's own weights/Adam; no direct selection clock |
| Comparison and activation | Accepted candidate, reserved common population and owned quiescent boundary |

`cycle_timing` already offers tree-growth-factor and elapsed-time save triggers.
They are checked after `grow` returns, not within a long rollout. Patch acceptance,
node-budget stops and explicit barriers can force a save. Crucially, a no-save
receipt transaction currently discards private RAM: increasing the save interval
alone is not a safe amortization strategy. Current continuous freshness/debt rules
also count ordinary cycles (eight for learning/source age, two for promotion), not
selections, nodes or seconds. Larger batches change their scientific meaning.

For an ALL_CHILDREN plus one representative-uniform continuation baseline, preserve
all initial openings and distinguish selected paths from newly inserted nodes.
Removing the path horizon changes path length, transpositions and later parent
selection, so dividing node production by the old average path count is not a forecast.

Recommended minimal B2 extension for review: bound one existing `grow` invocation
by useful work and cooperative elapsed time, with an explicit selection ceiling.
A preliminary recipe target is about 5,000 new nodes, at most 128 selections and
about 30 seconds of expansion, yielding earlier for an admitted promotion,
reevaluation integration, cancellation or resource boundary. These numbers roughly
match B1's mean useful work/expansion duration per publication; they are not defaults
and have not been qualified or scientifically activated.

The node target is soft at coherent step boundaries, whereas the global node cap
is hard. D's per-decision interruptible continuation is needed to enforce time and
resource responsiveness when a natural-terminal path is long. Readiness checks must
reuse current admission state and final verification, not create another scheduler.
Reserve time/RAM/disk for finalization and publication inside the original allowance.
A hard stop recovers the last accepted checkpoint; it cannot promise uncommitted work.

Implement any new work/time limits as explicit recipe fields in the current runner
and config, preserving selection count, RNG order and coherent per-step evaluation.
Do not emulate batching by repeatedly invoking `grow(1)` without reviewing its
per-call diagnostics, node-budget snapshots and reset behavior. Do not silently
rescale the continuous debt clocks. A/D must approve how changed publication cadence
alters learning feedback before B2 is sealed.

With frozen model/values and no external patch, batching can preserve native search
semantics and RNG order. With asynchronous learning it changes when new models and
values influence selection: that is an experimental treatment. Compare fixed useful
work and report feedback latency as well as nodes/second; record batch policy,
resource-censored paths and original scientific identities.
