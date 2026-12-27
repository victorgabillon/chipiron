# Persistent Python worker jobs

The native monitored operator defaults to `MORPION_PERSISTENT_WORKERS=growth`:
Growth uses a persistent Python process while Dataset and Training keep their
existing fresh-process jobs. Explicit `0` preserves the cold mode; explicit `1`
opts all four existing workers into persistent Python processes. Direct use of
the supervisor shell retains its default `0`. `MORPION_PERSISTENT_REEVALUATION`
defaults to `auto`: a recorded reevaluation queue enables persistence for that
worker alone. Explicit `0` keeps Reevaluation cold unless the global setting is `1`.
These are operational settings, excluded from scientific
configuration identity. Initial support requires explicit CPU or `cuda:0`,
`strict_math` with one intra/inter-op thread and serial continual candidates.

Each process repeatedly calls the existing bounded launcher/stage API. Growth
still performs at most one cycle per job. Every job re-resolves configuration,
run state and permitted source through existing admission. J2 reservations/gates, candidate seeds and
own accepted parents, publication, activation/refresh and source pins are unchanged.
Training optimizers remain governed by accepted per-candidate artifacts.

Growth retains its native graph only after positive durable acceptance, including
model activation. Each job authenticates the actual source and reuses the graph
only under existing ownership. Compatible Dataset/Training progress is checked by
the existing publication rules. The graph, selector, RNGs, evaluator and prediction
origins survive; attempt-local collectors, resource handles and callbacks do not.
The immutable original source and latest model donor stay pinned, with no chain of
intermediate pins. Superseded evidence is dropped from RAM, not from disk history.

This worker-private cache never becomes checkpoint authority. Changed configuration,
external graph/model publication, failure, uncertain commit, pause, shutdown or RAM
pressure discards it. Cold recovery remains independent. Activation keeps its
producer → tree → publication fencing, certificate checks and existing drain/cutover
publications. Checkpoint/export formats, bounded work and learning cadence are
unchanged. A new software default does not authorize changing an existing scientific
runtime or its recorded execution configuration.

The queued Reevaluation worker retains one authenticated immutable reader/source
pin and its existing one-entry evaluator cache. Each chunk rechecks source bytes,
index replacement/modification, model authority, cursor and epoch. Source rotation,
job failure and shutdown close the reader before retiring its private cache.
Dataset scope rotates per job. Split LRUs are cleared, garbage collected and initialized GPU allocator
slack released at job boundaries. No GPU context is initialized just for cleanup.

The existing process execution-profile owner configures Torch once. Incompatible
policy/device changes require restart. There are no new RNG seeds or training
loops; existing per-candidate continuation resets remain authoritative. Interpreter,
imports, libraries and possibly driver memory remain resident, so idle RAM can be
higher than with fresh workers. Existing aggregate memory/disk guards still apply.

Python is the session/process-group leader, with output appended directly to its
worker log. Unexpected worker exit stops every owned group, including orphans,
before supervisor cache cleanup. An unavailable nonblocking Growth lease skips the
job, cleans up and polls again without owning or replacing a claim. Only this typed pre-ownership
contention is retried; unrelated I/O errors remain fatal. Orderly SIGINT/TERM exit
codes are retained in the saved stopped record. Any job or cleanup failure exits the process;
there is no same-session retry. Existing conservative claim quiescence checks
remain unchanged: idle status does not authorize replacing a claim from a live
worker or surviving old session. Explicit restart is allowed only through the
existing admission and recovery protocol. SIGINT/TERM unwind normal ownership;
existing bounded group termination remains the fallback. No tree or publication
ownership is held during idle polls. A retained runtime keeps its immutable source
and model pins until disposal; these pins prevent collection, not other workers'
independent publication.

`pipeline/worker_processes/<stage>.json` records current process/monitor identity,
job number, active-job clock, boundary/idle heartbeat, cleanup and dispatch
configuration/state hashes. A separate operational stage lock prevents two live
registrations. Dispatch hashes are observations, not the admitted source/model;
existing claim/publication evidence provides that authority. Monitor timeout uses
matching active-job age and excludes fresh idle polls. Missing/stale/mismatched
status falls back conservatively to process age. Heartbeats occur at boundaries
and idle polls, not from an independent progress thread during computation.

Startup is recorded once per process. Bounded runtime slots distinguish each job,
cleanup and poll interval; lifetime RSS peaks remain lifetime measurements.
`--persistent-worker`, `--worker-poll-seconds` and `--worker-max-jobs` are launcher
controls for supervised bounded probes; the cluster supplies each stage's existing
poll delay and the monitor bounds total lifetime. This is not a new scheduler.

J3 latest-source scheduling, parallel candidates and new experiment recipes are
outside this change. Accepted-runtime reuse preserves the existing one-cycle job,
checkpoint/export and scientific cadence. Exact equivalence and performance claims must state the
validated device/job sequence and distinguish startup from restore, reader,
preparation, training and activation costs. Raw validation evidence stays outside
Git; final qualification and review remain with integration.

## Transaction-local validation reuse

For a closed v3 capsule, `DurableGenerationPublication.validate_state` can use its
authenticated descriptor to resolve the committed evaluator without validating the
same capsule a second time. Reuse lasts only for that call. Existing artifact
identity checks bind membership, device/inode, mode, size, mtime and ctime before
and after authentication; the head and descriptor contents must also match.
Changed inputs require full validation, and corruption still refuses acceptance.
Independent `committed_evaluator` readers always validate their own source.

This does not cache trust across jobs. Prediction evidence, receipt validation,
export-source verification and both model-switch certificate boundaries retain
their existing checks. Avoid inferring a wall-time speedup from the reduced call
count alone: the remaining complete scans and the identity checks still cost work.

## Queued reevaluation throughput

New queue configurations use 2,048 rows per chunk. Existing recorded chunk sizes
remain authoritative; the supervisor reads the stored setting. Successful
publication immediately dispatches another bounded job after cleanup. Queue-full,
contention and missing-input outcomes retain idle polls. Capacity remains 16,384
rows / 16 MiB, so Growth applies a bounded group through its existing checkpoint
receipt path. Growth is still the only tree writer; producer inference runs
outside its publication lock.

Producer publication borrows its already authenticated reader instead of opening
and validating a second complete index while holding Growth's lock. The Growth
consumer still independently authenticates the combined finite prefix. Source
hashing, receipt checks, EMA duplicate protection and once-per-node/model semantics
are unchanged. Measurements now include `publication_lock_wait_s` and
`publication_lock_held_s`, alongside reader, inference and publication timings.

`scripts/measure_queued_reevaluation.py` prepares an offline owner-run cost probe.
It uses the existing native test fixture (real tiny linear network, not the live
Transformer) and compares Growth alone, cold 256-row producers, and retained
2,048-row producers. Two reverse-order repetitions retain six fresh small runtime
directories under one evidence directory, with a 900-second overall ceiling and
4 GiB free-disk admission. No environment or source checkout is created. It saves
source diffs, dependency versions, initial-tree equivalence, process/resource
snapshots, logs, exit codes, produced and committed rows, Growth cycle costs and
lock timings. It is an overhead probe on the current source, not a qualification
against the previous revision or proof of full Transformer refresh coverage.

The `fresh_model_refresh_v2` probe activates its trained candidate through the
native model-only activation path before timing **every** mode, including Growth
alone. It verifies different inference identities from the initial seed model and
matching initial trees/candidates across modes. It refuses to qualify application
cost if committed updates are mostly duplicates or do not cover a full chunk of
the initial estimated positions. The earlier unversioned probe reused the seed
evaluator: its producer timings are informative, but only one row changed, so its
Growth timings do not establish the cost of applying fresh predictions. Keep that
evidence as a limitation rather than relabeling it as a fresh-refresh pass.

Review refresh throughput **and** the Growth wall-time ratio against the
no-producer control. Background load, resulting search-tree differences and
thermal effects limit inference from this small probe. A full-refresh claim still
requires measuring a complete finite sweep against the interval between accepted
models on the actual Transformer workload. Activation is neither delayed nor
changed by this optimization; intermediate evaluator versions may still be missed.

Do not install these edits into an active frozen scientific runtime. Its normal
resume identity checks remain in force. Any continuation on a different source
requires a closed endpoint and an explicitly validated source-transition gate.
