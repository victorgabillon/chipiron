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

Durable acceptance is this cache adapter's current admission boundary, not a new
requirement of the native graph or every in-memory operation. A future explicit
live-versus-recovery contract would change admission at the existing owners; it
must not silently reinterpret today's durable receipts. No periodic recovery or
independent record archive is implemented here.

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

The same publication object also avoids repeating prediction-evidence semantics
for unchanged closed v3 inputs. It remembers one successful-validation fingerprint,
not the reader's mutable tracker. Each call still authenticates the current capsule
bytes. Reuse additionally requires the same head, descriptor, complete persisted
run-state context and filesystem identities of current and earlier local capsules.
This covers historical model/descriptor donors, receipt authority and cursor state;
a current-capsule-only key would be insufficient. Changes during a full read do not
establish reusable validation. Imported evidence always follows the independent
recursive reader because its dependencies extend beyond these local capsules.

Closing the publication clears this volatile result. The first read after a commit
rechecks the changed authority, including its now-accepted patch ledger. New output
seals, cold recovery, external readers and export-source verification retain their
full validation. Receipt, admission, evaluator and model-switch certificate checks
are unchanged. There is no cross-job cache or recovery authority in this mechanism.
Avoid inferring a wall-time speedup from the reduced call count alone: complete
scans at independent boundaries and the identity checks still cost work.

## Accepted-runtime cost comparison

After the small correctness cases pass, the owner can run
`scripts/measure_accepted_growth_runtime.py` from a clean, committed checkout with
an existing compatible offline CPU Python. It creates a new synthetic native graph
and reuses the repository's tiny linear-evaluator fixtures; it accepts no historical
checkpoint or existing experiment as input. The large measurement is not a quick
test and is not launched as part of implementation checks.

```bash
"$runtime_python" -I -B scripts/measure_accepted_growth_runtime.py \
  --python "$runtime_python" --output-root "$scratch_root" \
  --nodes 100000 --max-seconds 2700 --memory-mib 16384 --disk-mib 8192
```

Set the two paths to an existing compatible interpreter and scratch directory.
No activation, installation or download is needed. The command prints its fresh
`accepted-runtime-*` result directory; `RESULT.json`, per-step JSON and child logs
remain there, including on failure. Bounds cover preparation and all four arms:
45 minutes, 16 GiB sampled process-group RSS, 8 GiB allocated output blocks and a
20 GiB minimum free-space floor. The guard checks every half-second and terminates
only its own child group, allowing five seconds for teardown. These sampled limits
can overshoot between observations; reaching any guard is an incomplete result.
Each child also retains a `*.resources.json` observation on failure, naming the
triggered guard and recording elapsed time, CPU, peak RSS, disk, free space and
exit status. The overall time allowance includes synthetic graph preparation;
45 minutes is a ceiling, not a promise that 100,000 nodes will complete all arms.

If preparation and both cold controls completed before a later timeout, a separate
owner-approved additional allowance can reuse them:

```bash
"$runtime_python" -I -B scripts/measure_accepted_growth_runtime.py \
  --python "$runtime_python" --output-root "$scratch_root" \
  --reuse-from "$previous_probe" \
  --nodes 100000 --max-seconds 1500 --memory-mib 16384 --disk-mib 8192
```

This creates fresh private copies for both warm arms, never continues an uncertain
publication, and leaves the original failure intact. Only a previous synthetic
probe with complete cold observations and unchanged production, fixture, measured
work and dependency identities is eligible. Reused seed and receipt bytes are
fingerprinted and checked again at completion; all four cold-recovery oracles must
still agree. The new receipt identifies the previous evidence explicitly. Its time
limit is additional; retained output from **both attempts**, including the unfinished
arm, shares the original disk cap. No allowance increases automatically.

The fixed sequence is two Growth publications, a queued old-model patch and
activation (drain plus cutover), then further Growth. The arms are fresh Python
per job, persistent Python/cold graph, accepted graph, and accepted graph plus
transaction-local reuse. The first three add back P2a's removed validation but
retain its cheap file-identity fences: they are conservative cost controls, not
execution of a historical revision. Each arm uses a private copy of the same
prepared source, identical dependencies, deterministic work and single-thread math.

Results separate preparation, process wall/CPU, fixed-step wall/CPU, restoration,
origin reconstruction, authentication, certificates, checkpoint/export,
preparation/acceptance and boundary GC. Instrumented operations include call counts
and nested/exclusive time; do not sum overlapping inclusive costs. Process totals
also include imports, copy and independent recovery-oracle work outside step timing.
RSS and disk are observed at boundaries; source leases are checked while idle and
after cache disposal. A cold reader must match the accepted graph and the next
actual expansion across all arms. The fixture has little historical evidence and
a small model, so it cannot establish Transformer activation/training throughput,
long-run memory stability or a live experiment's learning-feedback timing.

P1 removes reconstruction of unchanged graph state after acceptance, not full
checkpoint/export or certificate work. P2a eliminates only one identical capsule
validation within a call. Measure the remaining costs before proposing incremental
certificates or persistence; neither is implemented by this comparison.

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
