# Normal continual start and resume

`chipiron-bootstrap start` resumes a compatible current continual workspace by
default. Pass an explicit path for a new run:

```bash
chipiron-bootstrap start --work-dir /path/new-run --cluster-script /path/morpion_cluster.sh --dry-run -- --training-device cpu --max-tree-nodes 1000 --max-elapsed-seconds 60
```

Review the JSON plan, then omit `--dry-run` to execute. The first start requires
an explicit supervisor script. Later starts inherit its recorded path and hash.
Canonical recipe options follow `--`. Omitted options on resume inherit the
persisted recipe; explicit conflicts refuse. Preparation fixes its existing
artifact/sharded publication settings; omit overrides for those fixed fields.

New runs have no independent per-worker timeout (`--worker-max-seconds none`,
also the default). The cumulative managed time budget, memory/disk limits,
worker failure detection, ownership leases and shutdown grace still apply.
Dataset/Training admission and candidate subprocesses retain finite job ceilings
derived from the configured total run allowance; existing claim expiry can be
earlier. Disabling the watchdog never renews a claim or grants extra run time.
To opt into a shorter worker timeout, supply a positive number of seconds.
It applies to ordinary workers as well as persistent jobs; the existing
`--no-limit-growth-job-runtime` exemption is narrower and only covers verified
persistent Growth jobs.

Persistent workers publish an active `boundary` before input preparation or
ownership validation. Its clock continues through dispatch and cleanup; an old
idle heartbeat is never left behind during a blocking boundary. Idle freshness
still expires after five seconds, and missing or mismatched identities still
fall back conservatively to process age. A fresh heartbeat does not reset an
active operation's elapsed bound.

Live owner selection and pre/post-dispatch validation wait only until the
original authenticated live deadline. Waiting grants no ownership or additional
time: authority and RAM checks still run after acquisition. Explicit worker
limits and the independent native resource/deadline supervisor remain effective
while the lock is held elsewhere. The separate one-second waits in failure
fencing and final disposal remain bounded teardown attempts; they do not retry
scientific work or bypass publication uncertainty.

Before failure fencing or stopped-state publication, a persistent worker retains
its original exception and traceback in `pipeline/worker_processes/failure-*.json`
and the worker log. Each process receipt is at most 16 KiB, identifies the worker,
job and operation, and includes the actual ownership wait/hold interval and
original deadline when available. It survives the rolling performance trace.
Stopped status is published only after retained graph and reader disposal; a
late disposal failure cannot be reported as a successful process exit. The first
fatal exception remains primary if later cleanup also fails.
These diagnostics are not recovery authority. Failed storage or an operating
system kill can still prevent capture; resource supervision does not depend on
a successful diagnostic write.

Historical saved policies retain their recorded timeout (including 600 seconds);
metadata without that field retains its historical 7200-second default. Explicit
JSON `null` identifies the new uncapped-worker policy. This source change is not
a migration of an existing run: resume still rejects a changed recipe or producer
identity. Do not edit historical configuration, receipts or frozen runtimes to
disable their watchdog.

Focused owner validation (no installation, new environment, training or search):

```bash
bash scripts/validate_optional_worker_timeout.sh \
  /path/to/existing/env/bin/python /path/to/existing/evidence-parent
```

The script saves source commit/tree, dependency versions, pytest arguments, JUnit,
the detailed log and exit codes in one `worker-timeout-check-*` directory. It
exercises fake-clock monitor shutdowns and original job deadlines; it does not
qualify a replacement scientific runtime or migrate an existing workspace.

`--mode resume` requires committed state. `--mode fresh` requires an absent or
empty destination. The default `auto` selects between these two actions. Partial,
corrupt, foreign, legacy, sealed experiment or incompatible source/runtime/profile
state refuses without initialization. Existing experiment wrappers retain their
own entrypoints. An old-build workspace cannot resume merely because a new release
is installed.


## A readable recipe and one native command

Prepare and qualify the software runtime and supervisor once per version. Routine
operation uses its absolute executable; no environment activation, AI session,
Python adapter or hand-edited hash is needed. A recipe file contains ordinary CLI
arguments, with one or more arguments per line, shell-style quotes and `#` comments:

```text
# experiment.args — choose a NEW destination for a new experiment
start
--work-dir /data/experiments/example
--cluster-script /opt/chipiron/scripts/launch_morpion_gnome_cluster.sh
--
--training-device cpu
--max-tree-nodes 1000
--max-elapsed-seconds 60
```

Launch with one command:

```bash
/opt/chipiron/runtime/bin/chipiron-bootstrap @experiment.args
```

These are portable examples, not the approved B2 scientific recipe. The installed
operator expands the file once through its existing argument parser; it does not
execute shell substitutions or accept nested recipe includes. Preparation records
the parsed input in the sibling `-inputs/recipe_argv.json` and seals the effective
scientific configuration through the existing native mechanism. The file may
include `--dry-run` before `--` for a read-only preview. Relative paths are relative
to the invocation directory. A later fresh experiment changes the destination and
supported parameters in this file. Ordinary resume inherits saved science and
refuses conflicting explicit parameters; editing a file cannot migrate a run.

Inspect, request a voluntary pause, and resume with the same qualified executable:

```bash
/opt/chipiron/runtime/bin/chipiron-bootstrap status --work-dir /data/experiments/example
/opt/chipiron/runtime/bin/chipiron-bootstrap pause --work-dir /data/experiments/example
/opt/chipiron/runtime/bin/chipiron-bootstrap start --mode resume --work-dir /data/experiments/example
```

`pause` submits an idempotent request for the exact active managed session; it does
not signal guessed PIDs or claim shutdown is already complete. Inspect until the
status is `paused` before resuming. The native monitor closes admission, stops and
reaps its owned workers, preserves the accepted checkpoint and pending-work rules,
and authenticates the final close. Cleanup time remains charged. Resume uses only
remaining authorized credit and the recorded supervisor, source and recipe.
A request racing an existing stop cannot affect the next session. Resource or
scientific termination takes precedence over pause; cancellation signals retain
their cancellation meaning. Failure, forced cleanup, changed evidence or uncertain
closure refuse ordinary resume. A pause never grants time or retries an uncertain
commit. Budget exhaustion still needs an explicit supported additional-time grant.

The native monitor already supplies worker startup, resource checks, per-session
logs under `resource_monitor/`, accounting and bounded shutdown. The one-time
runtime setup must retain the qualified supervisor and reviewed operational
settings; this interface does not install packages or alter historical runs.
Remaining separate operational inputs (runtime location, supervisor location and
version-specific resource controls) belong to that setup, not another launcher.

## Explicit live execution and global recovery checkpoints

A **fresh** managed continual recipe can opt into live execution with
`--live-checkpoint-seconds 3600 --live-checkpoint-reserve-seconds 300`.
The existing operator, supervisor and four persistent workers remain the entrypoint.
The option requires the supported continuous, model-only, queued-reevaluation,
value-only rollout and bounded canonical Dataset recipe; incompatible options
refuse rather than being silently replaced. Ordinary saved recipes are unchanged.

Growth owns the one live native graph. Dataset, Training and Reevaluation consume
immutable compact inputs identified by accepted logical sources. Growth accepts
eligible patches and model activations without serializing or restoring the graph
at each interaction. Candidate-specific weights and Adam histories, prediction
origins, EMA, RNGs and queue cursors keep their existing scientific contracts.

Consumers request missing inputs through their existing live worker slot. Growth
prepares them at an owned boundary, once for the exact accepted source, without
changing its identity or advancing a scientific clock. An admitted reader or an
active reevaluation pass reuses that immutable input. Pending Dataset sources that
the cadence or learning gate will retain are prepared before their graph changes.
Model-only activation does not prepare a new Dataset or inference inventory merely
because the model changes. Input requests close with ordinary checkpoint admission;
preparation cannot extend the original resource credit or completion deadline.
Demand remains pending until actual consumer admission. The existing worker uses
a short interruptible poll during this handoff, then returns to its ordinary idle
interval; preparation alone cannot make it sleep through an available input.

Before new Dataset admission, its existing worker retires consumed, unreferenced
prepared inputs through live authority. Completed history does not occupy the two
operational slots. Active readers and comparison populations stay rooted; retirement
uses the existing exclusive artifact/native leases. Immutable Ready, consumption,
retirement and training evidence remain. Disposable rows/tensors already pinned by
the selected recovery checkpoint remain intact; other retired payloads are omitted
from later checkpoint dependency walks only after their exact retirement proof is
validated. This is not checkpoint garbage collection or a relaxed admission limit.

At a global checkpoint, admission closes, admitted work finishes, all four roles
park, and Growth synchronously saves and verifies the graph and complete consumer
closure before replacing `run_state.json`. That file alone selects crash recovery;
the live coordination file is never a substitute recovery root. Failed or uncertain
work fences the whole incarnation. Restoring one worker into an otherwise live
incarnation is not supported.

The interval is a **completion target**, including drain, construction, validation
and synchronization. The reserve starts that work early; it is not evidence of a
hard bound on filesystem latency. Admissions and accepted results expire at the
earlier of the original session deadline and the last checkpoint's conservative
start plus this interval, even if busy workers have not requested a barrier yet.
A missed deadline or resource limit fails closed. Unexpected
failure can roll ordinary progress and observations back to the last complete cut.
Independently certified improved legal records survive that rollback. A successful
voluntary pause or normal termination first saves all accepted progress in a complete
cut. Resume keeps the original recipe and remaining computational credit; neither
a checkpoint nor a restart renews the allowance.

A crash with uncertain managed-session accounting still requires the existing
explicit recovery decision. Restoring a valid scientific cut does not manufacture
a successful shutdown receipt or grant a new time allowance.

Use the same `status`, `pause` and `start --mode resume` commands above. This option
does not migrate historical workspaces, install a runtime or authorize an experiment.
Scientific counters in ordinary `status` describe the last completed global
checkpoint; uncheckpointed live progress is not presented as durable progress.

### Explicit continuation after a worker failure or forced shutdown

`chipiron-bootstrap continue-live --from /data/experiments/parent
--max-elapsed-seconds 25570` prepares a new workspace without launching science.
Use the reviewed corrected executable and unchanged scientific dependencies;
`--dry-run` first reports the selected cut, producer transition, remaining credit
and deterministic sibling destination. It is an explicit software transition,
not an exception to ordinary resume.

A failed worker may cause the native monitor to stop a still-running supervisor,
whose final status is then 143. That status alone never authorizes continuation.
The failed endpoint must retain the original pre-shutdown failed-worker observation,
matching monitor/worker birth identities, ordered failure and cleanup clocks, closed
admission, confirmed unforced shutdown and charged cleanup time. Original owned
processes and groups must be quiescent. Missing or conflicting evidence refuses;
this remains a failed endpoint, never a clean close or a same-boot forced-shutdown
exception. Ordinary resume, one-hour durability and uncertain-publication refusal
remain unchanged.

An explicitly approved larger operational save allowance can be recorded by
adding `--live-checkpoint-reserve-seconds 1200` to `continue-live`. The authenticated
origin records the old and new reserve; the historical recipe remains byte-for-byte
unchanged. The reserve cannot decrease, exceed the remaining credit or reach the
unchanged maximum-loss interval. Subsequent descendants inherit it, and ordinary
resume uses it without editing identities. Initialization consumes the original
credit too: final draining starts at the remaining deadline minus this reserve,
and draining, construction, validation and synchronization must finish before the
deadline. A larger reserve reduces search time; it does not extend the budget or
prove that saving will fit on every graph.

Recovery requires a complete live checkpoint and either a confirmed, fully reaped
`persistent_worker_failed` endpoint, or a confirmed forced `operator_SIGTERM`
shutdown followed by a reboot on the same host/PID namespace. The latter requires
the complete native decision, cleanup and cumulative-credit receipts; the old
boot proves that its workers cannot survive. Reused PIDs in the new boot do not
identify those workers. This does not turn the forced stop into a clean pause:
only the last complete checkpoint is restored, and later computation stays charged.
A power loss without a complete accounting receipt remains unsupported; the last
usage sample alone cannot establish remaining credit. Ordinary resume remains strict.
Uncertain accounting, active old processes, mutable control overrides and incompatible dependencies refuse
preparation. The parent stays unchanged. A second request cannot allocate another
destination or renew time; an incomplete preparation remains visible for explicit
recovery rather than being silently retried.

Preparation independently copies the authenticated native closure and retains
scientific generations, candidate-specific Adam, incumbent, selection and RNG
states, origins/EMA, queues, cursors and learning debts. It does not construct a
new graph or import post-checkpoint acceptances. Independently certified records
are retained separately, including improvements discovered after the cut. Native
restoration still validates the complete graph when the child starts.

The immutable continuation origin binds the original failed receipts, exact
checkpoint, unchanged configuration, reviewed Chipiron producer and new managed
ownership. Other scientific package fingerprints remain exact. Consumed native
time, including shutdown, is charged; any fractional remainder beyond the requested
whole-second allowance is forfeited, never rounded in the experiment's favor.
The absolute node ceiling and resource limits are inherited.

Copied prepared-input descriptors keep their original bytes and hashes. Shared
tensor readers bind relocated rows by authenticated content instead of the former
absolute path and modification time; native tensor/schema checks remain intact.
Historical cuts with a Ready descriptor referenced directly by checkpoint metadata
can include those exact verified bytes in the descendant closure without rewriting
the parent checkpoint.

Retained prepared Dataset inputs have a whole-code fingerprint. When it changes,
preparation reuses the native input builder once and requires byte-identical flat
and relational tensors and split membership. Only that exact completed input is
then usable under the recorded target fingerprint; its original Ready evidence is
unchanged. An incompatible result refuses the continuation. This bounded one-time
work does not reconstruct the graph or train a model.

After preparation and scientific authorization, use the existing `start --mode
resume --work-dir CHILD --cluster-script SCRIPT` command, then ordinary `status`
and `pause`. No second supervisor is introduced. Lost post-cut work may be computed
again but does not restore spent credit. A controlled serial continuation can
match graph, RNG and learning results; concurrent worker timing and bug corrections
can change subsequent feedback interleaving, so wall-clock trajectory identity is
not promised.

### Proposed first live run: B3

This is a fresh-run proposal for owner review, not a launch command or a migration.
Keep the reviewed B2 scientific controls: the nine-evaluator family, batch size
eight, continued candidate-specific Adam, D supervision, EMA alpha 0.1, model-only
activation, queued reevaluation and one naturally terminal allocated continuation
with all initial openings. Keep representative sampling and the native 5,000-node
/ 30-second soft Growth package. Opt into the one-hour interval and five-minute
reserve above; the native operator enables all four persistent roles.

Retain the existing resource ceilings pending measured acceptance: 8 GiB group RSS,
32 GiB workspace including at most 8 GiB managed scratch, 40 GiB aggregate experiment
retention, 20 GiB minimum free space and the conservative 60 GiB launch preflight.
The 500,000-node ceiling is a cap, not evidence that the full graph fits in memory.
The monitor waits for the coherent cut within the checkpoint reserve before
stopping the workers. Retain the separate 30-second process-shutdown grace; it is
not the checkpoint-construction budget. All elapsed work remains charged to the
original allowance. Checkpoint completion at the largest intended graph remains
a launch acceptance condition.

Fixed-work acceptance compares graph, numerical, optimizer, RNG and feedback
effects. Faster concurrent workers can change feedback interleaving in wall time;
the new runtime identity records that software change rather than promising a
bit-identical repeat of an old timed experiment. Use the existing readable recipe
and absolute installed executable; runtime preparation is a one-time software task.


## Five-year architectural direction

Preserve scientific knowledge and reproducibility over the long term, rather than
freezing today's software design. Retain experiments, negative results, provenance,
source identities, trained weights and optimizer histories, and the environments
and recovery evidence needed to interpret or reproduce them. Independently
recoverable archives can preserve historical code without keeping obsolete
branches, checkouts, interfaces or parallel implementations active indefinitely.

Ordinary resume keeps its strict authenticated source, recipe and runtime checks;
unsupported changes refuse rather than reinterpret old state. Do not build
speculative backward compatibility. A migration or compatibility bridge needs a
concrete scientific benefit, explicit scope, validation and separate authorization.
Prefer a fresh experiment when carrying retained state forward would not justify
that cost. A read-only preview or separately qualified artifact reuse does not
establish resumability or automatically transfer optimizer/search state. Retiring
an obsolete design never authorizes deleting scientific evidence or rewriting its
historical identities.

A read-only preview reports the committed head/incumbent, each candidate's accepted
weights and Adam parent (including losers), accepted Dataset references, native
consumed/remaining budget and last decisive endpoint. A null parent declares a
candidate's first training lineage. Preview checks bounded metadata and dependency
presence; native restore/admission still validate payload bytes at use. It does
not load trees or tensors or initialize a GPU context. Ownership is checked again
before native execution; preview is not a reservation.

New normal fresh runs enroll in managed time sessions at genesis. Existing
unmanaged/old-build/sealed runs are never enrolled automatically. On a clean,
confirmed time end, authorize another bounded period explicitly:

```bash
chipiron-bootstrap start --work-dir /path/run --add-time 1800 --dry-run
chipiron-bootstrap start --work-dir /path/run --add-time 1800
# Automated retries should keep their original client identity:
chipiron-bootstrap start --work-dir /path/run --add-time 1800 --request-id renewal-01
```

Seconds must be decimal integers in 1..43200. Grants add to the original allowance;
actual monitored time, including launch overhead, cleanup and overshoot, stays
charged. An increment must cover existing overshoot plus one second. For example,
1202.75 consumed against1200 plus1800 leaves1797.25 seconds. Recipe, optimizer,
architecture, seeds, precision, node/goal and resource caps remain unchanged.

The default request ID binds the preceding closed native session. Repeating a
pending request recovers its admission; conflicting ID content refuses. Once its
successor has ended, a new no-ID --add-time means another intentional grant. Stable
explicit IDs are required for delayed automated retries across endpoints. Reusing
an already spent request adds nothing and launches no duplicate work. Plain start
can launch an admitted-but-unstarted request or use remaining credit.

Status/dry-run distinguish original allowance, total authorization, finalized
consumption, remaining credit, last native decision and cleanup, and managed state.
While running, remaining credit based on finalized consumption is an upper bound;
ongoing work and cleanup are charged at close, never refunded.
Native maximum_elapsed_time and an earlier supervisor_deadline remain distinct.
An early clean supervisor stop with credit left needs ordinary start, not a grant.
The native invocation ceiling remains unchanged. Successful preparation alone does
not establish a running or completed managed session.

Node/goal termination remains terminal. Cancelled, failed, forced, resource-limited
or uncertain stops cannot be reopened by --add-time. A launch committed without a
positively validated final close requires explicit recovery; dead processes or old
usage samples alone cannot supply free credit. An exact validated close can finish
an interrupted accounting commit without repeating scientific work. All native
receipts and scientific terminal evidence remain intact.

Finalized, positively confirmed native shutdowns can be inspected after a reboot
on the same local host/PID namespace. Historical monotonic intervals stay in their
original boot; old PIDs are never compared with unrelated current processes.
Unclosed launches, uncertain shutdowns and remote recovery still refuse. Pending
continuous jobs keep their original clock restrictions; a code-upgrade copy can
regenerate them from committed state without editing the parent.
The normal CLI uses fresh coordinator processes via exec. Remote recovery,
per-invocation --session-seconds, cap extensions, resets, forks, imports and migration
remain unsupported. Native restore/admission still verifies scientific dependencies;
renewal itself does not regenerate data, train, activate or refresh a tree. The
existing claim/source/quiescence protocol owns pending work and every candidate
continues its own accepted weights/Adam, including losers. Accepted weights are
separate from the active incumbent.

No-argument dashboard and run prepared-script delegation keep their behavior.
Existing advanced unmanaged APIs retain their policy/receipt contracts. Frozen
experiment wrappers/reporters are not managed-run completion authorities; use the
new normal status/accounting view. This interface adds no scheduler or training loop.

## Bounded reevaluation prediction cache

`reevaluation_queue_v1.prediction_cache_bytes` is the recorded SQLite database
limit (256 MiB by default), independent of available filesystem space. An
`SQLITE_FULL` error can mean this page ceiling was reached; disk free space alone
does not identify the cause. The producer uses the configured limit and actual
page/freelist counts, not a new connection's default `max_page_count`.

For native CPU models under verified `strict_math` execution with one intra/inter-op
thread, eval mode and matching bundle provenance, memoization is disposable.
The single producer retires other inference identities in transactions of at most
2,048 rows. Freed pages are reused without VACUUM. Near capacity, conservative
page headroom stops new cache writes while inference continues deterministically;
existing hits still authenticate the position, depth and result digest. Logs
report skipped writes. Oversized databases are refused, never silently granted a
larger allowance. The database and its rollback journal remain inside workspace
accounting; a transaction's journal can touch existing B-tree pages as well as rows.

This changes no accepted prediction origin, queue packet, cursor, EMA observation
identity or duplicate exclusion. Those scientific records own their exact operands
independently of the cache. Other execution profiles retain explicit capacity
refusal. Unexpected SQLite errors, including FULL, I/O failure and corruption,
remain failures; they are never caught and relabeled as cache misses. The page
reserve is conservative admission, not a guarantee about SQLite allocation.

Historical runs retain their producer and managed-session checks. Installing this
correction does not authorize deleting their cache, editing receipts, or resuming
a failed session with changed software.

## Explicit recovery after a worker watchdog stop

`recover-worker-timeout --work-dir RUN --expect-close CLOSE_SHA256 --dry-run`
uses the ordinary resume preview and requires a positively closed
`maximum_worker_runtime` endpoint, confirmed admission closure, no surviving
process group, no worker/control failure, and remaining original cumulative time.
Omit `--dry-run` only after reviewing the preview. The exact predecessor is checked
again under monitor/Growth ownership; a completed successor cannot be replayed.
This operation cannot grant additional time.

Recovery uses the existing monitor, native admission reopening and worker restore.
It appends a recovery record and binds the operational exception into the next
native session receipt. It leaves the scientific configuration, publications,
weights, Adam state and old receipts unchanged. Only the monitor's independent
worker-age watchdog is disabled for this recovery session. Existing finite
Dataset/Training claim deadlines remain part of the frozen scientific policy.
Resource limits, total elapsed time, tree limits and failure detection still apply.

For an older frozen installation, `scripts/recover_worker_timeout.py` loads just
this reviewed controller under a distinct module name, pinned by SHA256. It calls
the same native recovery entrypoint, without replacing installed modules or
changing scientific child-process imports. The native producer checks continue
to verify the original installed scientific sources. The new controller's digest
is recorded separately. No installation, environment or new trajectory is needed.

### Final live-session pause and closure

An explicitly bounded managed live session uses the operational environment variable
`MORPION_FINAL_PAUSE_CHARGED_SECONDS` (for example `34740`). The native monitor
authenticates its resolved deadlines in the managed launch and schedules the pause
from its original managed start and consumed credit. It reserves checkpoint time and a separate
closure margin **inside** the existing allowance. With a 36,000-second allowance,
1,200-second checkpoint reserve and 30-second shutdown grace, the pause is due at
34,740 cumulative seconds. Checkpoint work stops by 35,940; graceful termination,
forced termination and exit verification use the remaining credit. A resumed
session subtracts credit already consumed; it never receives another ten hours.

The monitor passes the original absolute monotonic endpoint to the shell. Its
five-second acknowledgement bound includes sending and every partial response;
receiving another byte does not renew it. TERM, KILL confirmation and reaping use
what remains, retaining 20 seconds for final verification/accounting. These phases
share the existing 30-second operational margin in addition to the configured TERM
grace; none adds credit. The shell's integer clock rounds its phase waits down
conservatively. A checkpoint that blocks cannot prevent the independent monitor
from initiating termination. Sessions without this explicit setting retain their
existing time-end and remaining-credit contract; they do not silently become early
operator pauses. The absolute closure guarantee described here must not be inferred
for those legacy/default or unmanaged entrypoints. A production launch requiring
this bound must record and validate the explicit setting in preflight.

The monitor does not wait for checkpoint ownership at the final cutoff. A stalled
or uncertain publication remains a failure, never a successful pause or a reason
to retry. Its last authenticated recovery root remains authoritative. Native waits
are bounded by the original deadline, and live scratch stays accounted in the
workspace for later authorized retirement rather than an unbounded recursive
delete during closure. Kernel scheduling and uninterruptible I/O prevent an OS
hard-real-time guarantee; failed exit verification must remain explicit.

`test_morpion_live_final_accounting.py` composes the actual monitor, managed launch
and finalizer, full one-node runtime cuts, and inspection after the monitor exits.
Its accelerated clock includes previously consumed credit. A normal final cut
permits a validated pause close; interruption at final verification preserves the
last positive cut and factual native usage. After confirmed native shutdown the
monitor seals an immutable `failed-<session>/record.json` in the existing managed
object store. It binds the active launch, native decision/session hashes, usage,
selected root and live-evidence hashes. Status exposes `accounting_status: FAILED`
and the actual cumulative consumption, including exhausted credit or OS overrun;
`committed_consumed_seconds` identifies the older root's accounting. The active
launch and scientific root are unchanged, and scientific status remains
`blocked/uncertain`. Existing recovery entrypoints still refuse this cutoff.
Inert participants
provide real kernel identities and group reaping without scientific dispatch.
This accelerated regression covers lifecycle composition, not full-size checkpoint
timing or permission to resume a failed session. Qualify the exact installed
candidate separately; matching version strings alone are insufficient.

Two additional composed cases prepare a fresh graph through one real, bounded
Growth interaction before the baseline cut, then exercise the SAVING pause and
cutoff with the same independent cold reader. Genesis remains root-only, with
ordinary origin tracking and owned Growth admission. These cases do not train
candidates or represent a long learning history; their opt-in phase trace uses the
existing performance collector. They extend the small regression beyond genesis,
not the production-size capacity claim.

The learned-state cases use the existing four-role interaction fixture for two
successive accepted cohorts of two linear candidates before the baseline cut.
They compare all native checkpoint fields and the accepted candidate bundles,
including the losing candidate's continued Adam state, against an independent cold
reader. The continuous state, accepted EMA cursor and candidate provenance must
also agree. Dataset, Training and Reevaluation run their actual services during
preparation and park through their registered workers. The new cases have bounded
learning setup waits; the earlier cases and all native resource deadlines retain
their existing bounds. These small cohorts do not represent nine candidates,
long optimizer history or production-size save capacity.
The fixture retains the existing 1024 MiB workspace/256 MiB scratch reservation
settings: Dataset admission includes 512 MiB headroom and 64 MiB preparation chunks.
These logical reservations are distinct from the engineering wrapper's physical
retention allowance. A failed setup publishes its bounded owner/role diagnostics
to the existing rendezvous instead of waiting for an unrelated baseline timeout.

The pending-EMA case adds one ordinary Growth interaction after these two cohorts,
then the registered Reevaluation service performs real inference and publishes one
two-row packet. Growth does not consume that proposal. Its exact bytes, identity,
source/model envelope and speculative cursor remain distinct from the accepted
cursor at the authenticated final-pause request, final publication and independent
cold restoration. This proves preservation of one unconsumed packet without a
duplicate application; it does not prove a running Training job's drain, a full
queue, or a production-size pending-work workload.

The active-Training cases extend that same learned fixture with a third admitted
cohort. A test-only rendezvous holds its registered Training worker immediately
after a genuine continued Adam update, while the original claim, consumed Ready,
candidate parents and live job remain bound. The final pause arrives in `DRAINING`:
an active job cannot be parked or included in a `SAVING` cut. Releasing it before
the original deadline must accept the complete cohort exactly once, release its
claim, park normally and preserve the accepted models, optimizer/RNG history and
pending EMA packet through independent cold validation. Holding it to the native
cutoff must preserve the previous authoritative cut and unaccepted attempt evidence,
seal FAILED accounting after confirmed shutdown and refuse continuation credit.
An in-memory optimizer step is not a published candidate and is not recoverable
merely because its admission remains on disk. Neither case applies the pending
packet after a cold resume or establishes capacity for a full retained history.

The overlap cases also put a separate, registered Growth process under actual
checkpoint ownership when the planned final pause arrives. A periodic barrier in
`DRAINING` or `FROZEN` converts to the final pause without renewing its identity or
deadline. After publishing and reading back a complete periodic cut, Growth checks
the launch-authenticated pause request while all participants are still parked
under the original owner. A request observed there makes that same cut `PAUSED`,
retaining its identifier, requested time and deadline; it requires one prepare,
validation and publication. The successful path proves managed closure and
independent cold restoration with the original remaining credit. Holding that owner
until the cutoff proves termination, preservation of the prior authoritative root
and refusal of unproved recovery credit. It does not produce a positive managed
close merely because the previous graph can be restored. Equal node counts alone
do not establish that the complete scientific and operational states are equal.
The immutable pause writer deliberately does not wait for Growth ownership. A
request published after Growth's final request read can race the transition to
`RUNNING`, even while the on-disk phase still says `SAVING`. That request uses the
existing second final cut under the original cutoff. The deterministic late-pause
case protects this fallback. Malformed requests, interruption and expiry at the
last parked boundary fence the publication instead of claiming a positive pause.
These one-node, accelerated tests do not establish that the remaining save work
or the fallback's two full cuts fit the reserve at production size/history.

Failure accounting uses the existing native evidence and immutable object writer,
not a scientific checkpoint or a positive close. It independently checks native
clock linkage, admission closure, shutdown confirmation and absence of the recorded
process/group identities. Confirmed forced reaping can seal FAILED facts; missing
or inconsistent evidence cannot. An already sealed FAILED record remains readable
after a reboot on the same host/PID namespace: its clocks and process identities
belong to the recorded boot, so they are not compared to reused current PIDs or a
new monotonic epoch. This read-only status does not authorize recovery. An unsealed
launch retains its cross-boot refusal. If sealing itself fails, the original exception
is raised with the accounting failure attached. Repeating the same owned write is
idempotent. No accounting retry takes over a dead monitor, changes the original
deadline or authorizes a new run. An interrupted or absent failure record retains
the existing uncertainty fence. `test_morpion_failed_accounting.py` covers these
authentication/refusal boundaries with controlled telemetry; the composed live
suite exercises the native monitor and independent cold reader.

Keeping this record outside `run_state.json` avoids coupling factual termination
to a final scientific publication. It does not certify that a selected root whose
publication was interrupted is valid: independent full cold validation remains
required, followed by the separate recovery authorization. A completed periodic
cut after returning to `RUNNING` is not reused as a successful final cut: the current pipeline has no proof that
all scientific and mutable operational state remained identical after that cut.
Such a proof, rather than equal graph counts, is required before changing this
behavior. Large-save capacity under the unchanged one-hour durability and absolute
closure deadlines remains a separate qualification requirement.

### Waiting on operational ownership

Admitted publication, shared preparation and split-cache locks inherit the earliest
explicit caller, native work, live-session or Growth-job deadline. They do not start
another 60- or 600-second limit while a healthy owner is busy. An expired inherited
native deadline refuses even an uncontended acquisition. Existing-only cache readers
retain their immediate nonblocking probe. Without any original bound,
standalone callers retain the existing finite fallback. Initial Growth admission
is still nonblocking, and an OS lock release grants no scientific authority: the
normal lineage, identity, phase, immutable-input and publication checks still apply.
Interrupts propagate; a dead owner releases only its kernel lock, and existing
recovery protocols validate or reject its partial artifacts.

The two existing one-second live failure-fencing paths use closure credit instead
of admitting scientific work after expiry. They retain their one-second limit and
are additionally clamped to the original absolute endpoint. This does not authorize
new search, training, publication or retry during closure.

This changes operational waiting, not the one-hour durability contract. Owned live
acceptance still checks the earlier checkpoint deadline, and the independent monitor
still enforces resources and native closure. Healthy slowness is not proof of deadlock;
an owner that never releases eventually exhausts its original finite allowance.
