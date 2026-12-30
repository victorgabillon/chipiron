# Bootstrap performance observability

Bootstrap has boundary measurements in `performance.py`, bounded worker/wait and
ownership observations in `runtime_performance.py`, and an optional nested phase
collector. All are diagnostic evidence. Acceptance, durable roots, scientific
clocks, limits and recovery remain with their existing owners.

## Collect and export

Phase collection is disabled unless `CHIPIRON_BOOTSTRAP_TRACE_DIR` is set. Use a separate
accounted diagnostic directory, never a frozen installation or historical run.
Apply this configuration only to a separately authorized future execution:

```bash
export CHIPIRON_BOOTSTRAP_TRACE_DIR=/approved/diagnostics
export CHIPIRON_BOOTSTRAP_TRACE_SOURCE=exact-source-identity
export CHIPIRON_BOOTSTRAP_TRACE_EXPERIMENT=explicit-experiment-identity
# Optional explicit session override; otherwise the native monitor session is used.
export CHIPIRON_BOOTSTRAP_TRACE_SESSION=explicit-session-identity
# Supply the original cumulative accounting offset at THIS session's start.
export CHIPIRON_BOOTSTRAP_TRACE_BUDGET_OFFSET_SECONDS=0
```

The offset is an owner-supplied accounting observation. It neither grants credit
nor represents continuous active computation. If unavailable, it stays `null`.
Every invocation carries its own restart anchor, boot/process birth identity,
native session, experiment, source and (for persistent jobs) job ID. Persistent
workers supply their already-known work directory as an experiment fallback.
Standalone callers should supply the explicit experiment identity.

UTC and monotonic readings are paired at entry and exit, with sampling uncertainty.
The domain is host monotonic, qualified by boot and process identity. These are
operation anchors, not a reconstruction of preceding imports, experiment launch
or unobserved work. C's launcher owns the first launch anchor and original budget
offset; it can configure these observations without changing scientific clocks.
Unknown anchors, boots and resource counters remain unknown. Cross-boot monotonic
subtraction and interpolation through restarts are forbidden.

The existing JSON report entry point is unchanged:

```bash
python -m chipiron.environments.morpion.bootstrap.performance_report --work-dir RUN
```

For phase-only export, `--work-dir` names the diagnostic root:

```bash
python -m chipiron.environments.morpion.bootstrap.performance_report \
  --work-dir DIAGNOSTICS --phases --html > report.html
```

To join existing worker lifecycle, sampled waits, ownership and accepted-attempt
evidence through G's unchanged Operations reader:

```bash
python -m chipiron.environments.morpion.bootstrap.performance_report \
  --work-dir RUN --phases --trace-dir DIAGNOSTICS --html > report.html
```

Omit `--html` for JSON. No tree, model, recovery routine or external web resource
is needed. The joined Operations reader retains its existing metadata limits,
validation, warnings and scientific-acceptance distinctions; the phase report
retains at most512 Operations timeline rows and declares truncation. No dashboard
source or frontend is added by this feature.

Accepted graph snapshots append to `pipeline/performance/runtime/graph-history.jsonl`
after live Growth acceptance, completed checkpoint publication and restoration.
They retain every emitted point across sessions, including generation rollback;
earlier samples are never rotated or overwritten. A repeated last event keeps its
original timestamp. The journal's byte offset is its stable sequence identity.
Each line is at most 4 KiB. Before an authorized launch, explicitly set
`CHIPIRON_BOOTSTRAP_GRAPH_HISTORY_MAX_BYTES` to its approved journal allowance
(reader ceiling: 64 MiB), unchanged across sessions. Also reserve 8 KiB for the
loss marker and its temporary file. This is separate from other diagnostics.
No scientific run allocation or sampling interval is selected by this feature.
`CHIPIRON_BOOTSTRAP_GRAPH_HISTORY=0` disables recording.

A missing allowance, capacity exhaustion, partial tail or write failure emits a
warning and attempts to retain the first loss marker. A partial tail is preserved
and further appends are refused; no repair deletes historical bytes. The bounded
reader exposes the valid prefix and its incomplete status. Disk failure can also
prevent the marker from being written; the ordinary log remains the fallback.
No fsync is added: power-loss durability and complete coverage are not inferred
from an existing journal. A launch's full-run coverage needs a sufficient declared
allowance and explicit review of all gaps; saturation is not successful retention.

Overview and Operations consume the same journal as the phase report. Counts reuse
accepted state scalars without loading the graph. UTC/monotonic anchors date the
observation after acceptance, not individual discoveries or root replacement.
Boot/process/session identities and incarnation boundaries are retained; chart
lines and count comparisons do not cross these boundaries or mix live and durable
points. Managed native observations authenticate their small immutable launch
record once per process/incarnation: enrollment, workspace, session, monitor birth,
host, boot and PID namespace must agree. Their observed cumulative charge is the
launch's already consumed credit plus same-boot monotonic session elapsed time.
The Experiment budget view can plot these points during execution without waiting
for a final receipt; it labels them observational, never finalized accounting.
Restart offsets come from the next authenticated launch, not wall-clock gaps.
Unbound clocks stay unavailable. Scientific active/exposure time remains unavailable
unless separately established; saving and shutdown are included in observed charge.
Recording failures never change accepted progress, credit, RNG or recovery authority. Older diagnostic ring files are left
untouched; they are not silently promoted into this append-only history.

## What the measurements mean

`bootstrap_phases_v1` extends the existing schema-version1 runtime sink. Fields are
additive; `format` identifies the phase payload. Each invocation has:

- Paired UTC/Unix/monotonic anchors, explicit domain/boot/session/experiment/source
  identities, original accounting offset if supplied, and process/job identity.
- `phases`: bounded synchronous spans with invocation-local ID/parent, elapsed
  wall time, process CPU, observed self time, outcome and scalar events.
- `aggregates`: call/failure counts and inclusive/self/process-CPU sums by phase.
  These include calls whose individual timeline rows were dropped.
- `counters`: existing native/learning timings, completed hash logical bytes,
  file/stat inventories, copied bytes and completed synchronization calls.
- Current-process IO deltas and scoped `StageMeasurement` resources. RSS is a
  process-lifetime peak; child CPU covers reaped children only. CUDA completion
  remains unverified unless an existing measurement explicitly establishes it.
- Original failure type and bounded traceback on a failed observed invocation.
  Publication failure never causes telemetry to retry, repair or accept science.

Elapsed intervals use monotonic clocks. Self time subtracts observed synchronous
direct children; it still contains uninstrumented work, waits and observer cost.
It is neither exclusive CPU nor proof of a bottleneck. Inclusive parent/child CPU
and elapsed costs must not be added. Native step-report and existing learning
phase durations can overlap and are labelled as existing counters.

The static report reuses G's finite-number, wall-clock consistency and interval
union functions. A wall adjustment invalidates placement while preserving valid
monotonic costs. Observed coverage/overlap is not a causal critical path,
utilization or a diagnosis of idle time. Different boots/sessions stay separate;
no line fills a missing interval. Observations alone never prove scientific
acceptance. Root-replacement attempted/returned markers describe those calls,
not unconditional completed checkpoint acknowledgement.

Hash accounting observes already consumed streams with `tell`/`fstat`, without
another payload read. Successful instrumented hashes report total logical bytes
and unique observed paths, inodes and SHA256 content identities. Hardlinks share
an inode; separate copies can share content. These are not allocated disk sizes.
An inode or path can also change contents during an invocation; these inventories
do not replace mutation fencing. A saturated inventory is explicitly partial.
Third-party/native reads outside these hooks are not included.

Linux `rchar` includes cached logical reads. `read_bytes` is current-process
kernel-attributed storage IO, not whole-device traffic or per-phase physical IO.
Read-ahead, other workers, shared cache, writeback and child processes prevent
subtraction of these counters from wall time to obtain exclusive IO/wait costs.

## Coverage and remaining uncertainty

| Area | Observation seam |
| --- | --- |
| Growth | Existing public stage/live dispatch and backend-independent `grow_runtime_batch`; Python native step reports supply selection/expansion/evaluation/backup counters where present. |
| Dataset | Population/sampling/materialization, row authentication and acceptance/publication boundaries. |
| Training | Round and candidate service, shared preparation/split, model/Adam load/save, existing learning phase durations, validation and acceptance/publication. |
| Reevaluation / EMA / activation | Existing worker services, patch application, origin audits and existing activation phase contexts. |
| Workers | Persistent job identity and existing runtime lifecycle/wait/ownership records; observed file/JSON handoff operations. |
| Checkpoints | Barrier request/worker park/frozen events; dependency/source/origin/closure validation; graph save; copies/sync/authority replacement; post-commit rebinding, owner release and disposal. |

Backend-independent macro intervals cover both existing runners. Python-specific
step subcosts are absent when a backend does not expose them; no hooks are injected
into Anemone, native transports or R's parity backend. Native IPC serialization,
execution and wait therefore remain combined inside their existing macro call.
File-based handoff observations are not end-to-end IPC latency. An in-progress
preparation can legitimately overlap draining. Records, optimizer histories,
queues and original fatal/retry decisions retain their existing implementation.

The graph-save wrapper includes origin binding/cleanup done inside the runner;
its earlier serialization marker is nested and may end before those operations.
The checkpoint lifecycle continues after root publication through binding and
owner release. A root-completion-to-deadline gap cannot all be labelled idle.

## Cumulative totals and live boundaries

The persistent loop opens a separate trace for live registration and each
pre-dispatch boundary, including cold initialization/restoration and requested
input preparation. These are separate from job dispatch, cleanup and polling;
the scientific scheduling and cleanup decisions are unchanged. Counters separate
boundary refusal (paused, initialization or barrier), dispatch calls, returned
progress/no-work, ownership contention and failed dispatch. A progress return can
be coordination only: it is not a count of accepted samples or new graph nodes.
Non-live return values remain explicitly unclassified.

Five fixed `cumulative-{role}.json` files in the existing runtime sink retain
invocation counts, phase sums and counters before detail-ring trimming. Unknown
roles share `other`. They survive detail replacement and process restarts without
resetting earlier totals. Each file and its exclusive temporary is at most64KiB;
five first-loss markers add at most4KiB each (660KiB logical reserved capacity in
total, plus five empty stable lock files and filesystem overhead). No fsync,
payload read, new process, blocking lock or scientific ownership is added. A
nonblocking advisory lock per role excludes active observational writers. Its
inode is never unlinked; the kernel releases ownership on process exit. Only
after acquiring it can a restarted writer remove an abandoned temporary, mark
the uncommitted update lost and continue from the last committed totals. Age is
not an ownership test. Contention, invalid/linked prior records, capacity, short
writes and disk failures preserve earlier bytes and report a warning and first-loss
marker when possible. A full disk can prevent that marker too.
Changed source/experiment identity refuses accumulation instead of mixing runs.

Each role retains first/latest process/session/boot clock anchors and a process
segment count, not the entire segment timeline. An invocation start is persisted
before work; an unmatched start remains open or is counted as unclosed when a
later invocation begins. Missing duration is never interpolated. The existing
phase JSON/HTML report exposes these cumulative records and gap warnings separately
from retained-detail costs. Phase sums overlap; they are not makespan or active
time. Disabled collection, loss before the start write and unobserved work remain
unknown. This is not a complete ten-hour interval/critical-path ledger.

The existing persistent-worker cleanup/GC and post-dispatch poll measurements
also accumulate in a separate `boundaries` map. Their intervals now finish during
exception unwinding too: cleanup failure is `failed`, an interrupt is `incomplete`,
and an unavailable measurement stays unavailable. Observer errors never replace
the original exception. Per-stage process/job cursors suppress repeated delivery;
earlier jobs, conflicting intervals and old-process deliveries are refused visibly.
The latest measurement's original UTC endpoints remain in the cursor; no new
monotonic anchor or active-time estimate is invented. Restart registration permits
job numbering to start again while preserving prior sums. Process CPU and measured
elapsed time remain separate; child CPU has its own observation count and stays
unavailable when absent. Incomplete boundaries contribute only the measured prefix.
Separate opt-in invocation starts expose interruption before a boundary finishes;
these intervals are not also added to named inclusive phase costs.

Pre-dispatch refusal sleeps, terminal waits and pre-dispatch ownership validation
use the existing invocation IDs and named phases. Repeated refusals before job1
therefore accumulate without changing scientific job numbering. A trace marked
failed records an escaping exception, including orderly `SystemExit`; the existing
worker stopped/failure evidence still determines the process/scientific outcome.
No sleep, ownership deadline or charged clock is changed.

Final synchronous resource release has its own invocation. `worker.reader_disposal`
observes the existing successful-path private reader/cache close;
`worker.resource_release` spans the actual retained `ExitStack` callbacks, after
dispatch/cleanup traces end. It forwards the original exception triple unchanged.
An incoming scientific failure alone does not mark release failed: a new exception
escaping a callback does. `worker.final_status` separately covers the existing final
performance/status writes and process-registration lock close, including failures.
All three reuse the existing process/session/boot/job identity and bounded sink.

The retained Growth finalizer exposes `runtime.close_live`, its nested
`runtime.close_owner_wait`, and the existing `runtime.disposal`. The acquisition
span includes entering the existing ownership context, not just blocked kernel
time. It retains the one-second teardown expectation and observes failures before
the existing primary-exception suppression. Thus a nested wait can fail while
the outer release callback returns normally; this is not successful scientific
fencing. Inclusive parents and nested disposal/acquisition costs must not be added.
Normal cold disposal also retains its existing `runtime.disposal` observation.

Forced process death can leave only an incomplete invocation start; duration after
that start is unavailable, not zero. Interpreter/native-process exit, independent
supervisor TERM/KILL/reaping, unobserved library teardown and unsampled waits remain
outside this slice. These observations neither prove process exit nor extend a
closure deadline. No source instrumentation reconstructs older missing intervals.
Detail-ring intervals and cumulative intervals describe the same samples;
they must not be added together. Summaries are separate from durable graph history.

Each aggregate/counter map has128 keys; saturation is explicit. Summary writes
add two bounded metadata updates per observed invocation and one per emitted
cleanup/poll interval. Boundary cursors have two fixed stage keys. Enabled overhead has
not been production-qualified. Initialization/restoration regression coverage in
this slice is synthetic caller coverage; native installed overhead and linked
promotion milestones remain separate qualification work.

## Bounds and failures

The phase ring has256 final slots, at most16KiB each, across all processes:4MiB
logical payload. At most one exclusive temporary per slot adds another4MiB
logical bound (roughly8MiB plus filesystem allocation/namespace overhead).
A busy or stale temporary drops that slot's observation; it is never removed by
another writer or made a launch prerequisite. No synchronization or scientific
ownership lock is introduced by this sink. Slot collisions and restarts can
replace observations. This is intentionally lossy, not a permanent event ledger.

Each invocation retains the most recent64 span/event rows,128 aggregate/counter
keys, and8192 identities per hash inventory. Oversized path identities are omitted
with a saturation flag. Wire trimming drops older rows first; discarded rows or
aggregate keys are counted. There is no per-node log, graph traversal for metrics,
background thread or process sampler. Recording more than8192 unique files leaves
logical total counters usable and uniqueness explicitly partial.

Ordinary observer, permissions, encoding and sink failures are isolated from the
operation's return or original exception. A hard process death can leave only an
incomplete start record, or lose its record entirely. Neither is silently closed
by a restarted process. Disabled collection uses existing code paths and creates
no phase output. Optional resources can be unavailable while phase clocks remain
valid. A missing ring is unmeasured, not zero cost.

## Controlled demonstration and validation

This standalone synthetic fixture is not a scientific launch or qualification:

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src /existing/python -B \
  scripts/demo_bootstrap_observability.py --output /new/approved/demo-directory
```

It runs five alternating enabled/disabled pairs, four invocations per arm. Each
invocation sums one million integers, hashes the same992-byte fixture four times,
and records four counters. It retains actual timings, cache assumptions, sample
sizes and absolute/relative overhead in `overhead.json`, `actual-summary.json` and
`actual-report.html`. A separate `four-worker-example.html` explicitly uses
illustrative concurrent coordinates. The actual work executes sequentially; its
example graph-size values are fixture scalars, not measured scientific progress.

The microfixture limits itself to30CPU-seconds and small outputs. It measures
collector/writer overhead for that workload; it cannot bound large-cut, threaded,
GPU, filesystem-contention or per-node production overhead. No cache eviction or
large-payload qualification is part of it. Source, dependency and execution-mode
identities must accompany any result. See `test_morpion_phase_trace.py` and the
nearest existing performance/recovery regressions for fault and semantic parity.

For a broader bounded synthetic control, add `--representative` and use a new
output directory. Seven alternating pairs per profile, three invocations per arm,
cover a five-million-integer CPU macro, sixteen repeated64KiB dependency reads
across hardlinked/copied paths, and256 short serial phases. The last intentionally
exposes unfavorable instrumentation granularity. Results retain every sample,
paired delta range/standard deviation, medians, fixed answers and CPU/RSS scopes.
The baseline uses the same decorated functions with collection disabled, not
historical unwrapped code. Outputs include report-slot writes. Tiny repeated
payloads use uncontrolled page cache; these controls cannot establish production
or cold-IO overhead. The same30CPU-second limit applies.

Before adoption M reconciles this diagnostic candidate with C's exact recovery
corrections and current integrated source, then owns applicable hosted acceptance.
Scientific execution and any change to checkpoint/resource policy remain separate.
