# Morpion dashboard and Record replay

The five pages are Overview, Tree, Record, Evaluator and Operations.
Evaluator curves use distinct colors, marker shapes and line patterns. Checkboxes
show or hide each model; **Show all** and **Hide all** keep every model reachable.
Hiding a model does not reassign the remaining models' styles or change their data.
Training uses open markers and fine dotted lines; retained rolled-back history
keeps its separate label and open markers.
Overview and artifact-pipeline Operations are read-only. Legacy single-process
controls remain available for old runs. No monitoring action launches scientific
work, loads weights, probes GPU hardware or initializes Torch.

The canonical implementation is `dashboard/app.py`; installed and source
entrypoints delegate to it. For development or recovery observation, launch the
checkout explicitly with an existing compatible Python. This prevents a source
wrapper from silently displaying an older installed dashboard:

```bash
python scripts/morpion_dashboard.py --python /path/to/existing/env/bin/python \
  --work-dir /path/to/experiment --port 8505 --no-browser
```

The sidebar's **Dashboard implementation** shows the actual source module,
interpreter, installed distribution and its location. The selected experiment's
absolute path is always available beside it. This launcher sets `PYTHONPATH` to
this checkout's absolute `src`; it installs nothing and does not change the
selected experiment or its environment. Installed users can keep using
`chipiron-bootstrap dashboard --work-dir PATH`; the installed package then owns
the displayed implementation. Do not mix these launch methods for the same view.

For legacy supervisor evidence, the underlying Streamlit entrypoint additionally
accepts `--runtime-root`. Without `--runtime-root`,
only workspace evidence is used; a parent's `status.json` is never discovered.
The B3 legacy adapter verifies `LAUNCH_READY.json`'s runtime, scientific work-dir
(`scientific_work_dir` or older `work_dir`) and exact run command. Its receipt's
run command must agree. Unknown explicit schema versions are refused.

Completion requires agreement between the declared early goal, status, current
scientific head, chronological receipt and lease release, and confirmed child
cleanup. Normal SIGINT/143 worker shutdown does not turn that goal into a stop.
Manual cancellation, failure, unconfirmed cleanup and contradictory evidence are
reported separately. PID identity includes boot/start ticks and, where recorded,
command/session/namespace; timestamps alone cannot establish liveness. Missing
historical process identity is deliberately unknown.

## Observation contracts and bounds

The dashboard reuses J1's `EvidenceReader` for bounded metadata and workspace-path
containment. Current stage paths come from the saved publication index, limited
to 64 recent publication generations. Legacy stage discovery is capped at 256
artifacts before retaining 64; if the cap is exceeded, current stage status is
withheld rather than treating an arbitrary sample as the latest generation. Oversized/corrupt/missing artifacts produce unknown values
or visible errors. History reads retain at most 4 MiB / 2,000 rows. Stage artifacts
use J1's 256 KiB ceiling, active bundle metadata 1 MiB, run authority 4 MiB.
No overview read walks a full workspace or reads science/result reports, tree
payloads or weights. Full history, storage, J1 performance and detailed evaluator
diagnostics are explicit/lazy. Evaluator reads at most 32 candidate manifests.

I6.1's optional v1 `pipeline/worker_processes/<stage>.json` is capped at 16 KiB.
Growth, Dataset, Training and Reevaluation validate worker and monitor identity.
Idle needs a heartbeat within five seconds; starting/running/cleanup use the
active job clock, since active heartbeats occur only at job boundaries. Process
lifetime is not job age. Missing/unknown versions never become live workers.
Existing J1 lifetime/wait records are bounded by their 256-slot retention and
use verified identities; sampled wait decisions require freshness. Saved waits
are translated into input/learning-gate/ownership/activation context without
claiming scientific ownership. The current persistent status does **not** record
admitted source/model or a precise wait reason; those remain unknown. A job
boundary timestamp does not prove continuous progress.

## Scientific and resource meanings

Lookahead and window progress count ordinary Growth cycles. Dataset/model lag
counts publication generations. Accepted Training references, selected candidate,
active pointer and committed activation outcomes are distinct. Pending activation
uses the latest Training's recorded request and its canonical digest in publication
authority; absent request evidence is unknown, not a guessed queue state. Candidate
lineages retain each candidate's own parent bundle and optimizer continuation.

Active-model metrics prefer flat current bundle metadata (`num_epochs`,
`num_train_samples`, `num_validation_samples`, `validation_loss`, `learning_rate`,
`batch_size`) over legacy `training_config` / `validation_metrics`. Missing flat
keys fall back; explicit nulls remain null. Latest Training never supplies missing
active-bundle metrics. Validation loss is labeled MSE only when the recorded loss
name is `mse`; legacy explicitly named MSE remains supported.

Configured device/profile/threads are separate from reported active-bundle values
and historical worker environment receipts. `cuda:0` alone does not identify a
vendor; saved HIP/device-name evidence can identify AMD. Preparation opt-ins and
cache observations are shown only when saved. Missing GPU utilization, unique
physical memory or profile evidence remains unknown. Summed process RSS can count
shared pages repeatedly; Torch allocator peaks are not total GPU memory. Owner
elapsed time includes startup/cleanup and is distinct from canonical monitor time.
Resource session evidence is the session selected by `resource_monitor/usage.json`;
it is historical, not a new hardware sample or a safety guarantee.

The default axis is **Observation order**: recorded-date ranks, not elapsed work.
**Experiment budget** remains available: cumulative charged experiment time,
excluding interruptions, with the original authorization as its fixed range (B3:
0–10 hours). Incremental native durations, continuation rounding charges and
shutdown overhead stay distinct in Operations. The few seconds of terminal
overhead are retained in accounting; display positions are capped at the original
authorization. Native session IDs were created with `time.time_ns()` just before
the monotonic session start. They supply **estimated display positions**, never
new scientific timestamps. Exact monotonic operational offsets retain their
separate **Active elapsed** view. Missing or ambiguous evidence is not placed;
losses fall back to learning rounds. Paris calendar references accompany restart
markers R1, R2, … and each dated observation's hover.

Records use staircase curves, losses connected curves per candidate, and tree
growth connected retained graph measurements. Lines between samples are visual
guides, not reconstructed measurements or proof of uninterrupted execution.
Verified record histories from the same run/incarnation and accepted training
histories can have connected observations even before complete session timing is
available. Known session boundaries and distinct branches still break the lines;
unidentified histories remain isolated points. With only one dated tree count,
the graph explicitly explains the single point and opens the undated-count table.
Its count axis starts at zero rather than magnifying a one-node range.
Undated checkpoint manifests stay in a
table. Ancestor live endpoints have explicitly estimated display positions at
their supervisor session end (an upper bound); no observation date is asserted.
The Greek cross starts with 36 points; moves are separate from total points.

The reader authenticates every copied ancestor root and session receipt. It may
also inspect retained sibling ancestor workspaces when their root equals the
sealed copied root, their path stays in the same experiment directory and their
live incarnation/configuration agrees. Changed, missing or relocated ancestors
are withheld visibly. Later accepted training that was rolled back is retained
as separate historical curves and candidate histories; it never becomes the
descendant's active model or latest selected training. A completed B3 has four
native sessions, 37 selected training observations plus six rolled-back ancestor
acceptances, nine candidate histories, 88 record witnesses and 171,074 final nodes.
Losses span changing datasets and do not establish playing strength.

Future instrumentation should preserve paired wall/monotonic anchors, native
session/enrollment and boot identity, initial cumulative charge, and explicit
clock-adjustment segments in supervisor receipts. D's existing worker heartbeat
and stage-performance clocks remain observations; they must not be silently
promoted to exact scientific timestamps. This display reader changes no producer.

## Known heavy-view limitation

A small current closed-scientific fixture is valid through the current scientific
reader, but the existing full-history materializer only understands legacy flat
and sharded training snapshots and returns no snapshot for this format. Thus its
full-history classifications remain unavailable for that format. Explicit saved-tree
statistics and Record verification now use the authenticated indexed reader for
scientific v2/closed sources, independently of this legacy materializer. Overview
refreshes still avoid a full scientific oracle. No full-tree inspection of the
real L1/L4 experiments was performed.

## Record replay: compact previews and explicit source verification

The Record page opens the first saved 5T leaderboard entry in its persisted
order. The ordinary path reads at most 64 KiB for that entry, checks its run,
generation, strict producer flags and SHA-256 fingerprint, then uses Atomheart's
public checkpoint delta codec once per move. It verifies the Greek cross, legal
sequence, achieved point/move counts and terminal geometry. It imports no Torch,
Anemone, tree reader or checkpoint restoration pipeline. No leaderboard ranking
or scientific producer is changed.

This is labelled **Saved replay preview**, even when its score equals the current
reported record. The leaderboard ranks by descending points then ascending
saved timestamp, retaining earlier duplicates. The snapshot selector takes the
first maximum in export order. Leaderboard entries lack a snapshot/node binding,
acceptance receipt and export-order winner proof. An earlier-generation record
can remain first. The retained generation-22 reference actually has two different
89-move / 125-point entries from generations 21 and 22. Small dataset statuses,
publication manifests and run status report scores/source identities but contain
no exact winning sequence binding. They cannot resolve this ambiguity.

**Verify current source** explicitly uses the existing authenticated reader and
unchanged snapshot selection contract. Older runs without a compact witness use
this same button. It can take minutes for a large source. Verification is labelled
with its observation time; navigation does not renew that observation. A changed
source authority invalidates session verification. Changed underlying immutable
bytes are detected on explicit re-verification, never certified from cached data.

The shared board SVG is rendered once at fixed final-board bounds. Move tags let
the browser reveal prefixes, number points and highlight the current point/line.
Previous/next, first/last, the slider, play/pause, speeds from 0.5 to 8 moves/s and
focused keyboard shortcuts work locally. No control sends a component value or
reruns Streamlit. Refresh retains the cursor for the same identity; a new run,
source or sequence starts at its final position. Move zero is the 36-point Greek
cross. Checkpoint replay order need not be original search chronology.

After explicit verification, a restart preview may be saved outside the experiment
at `$XDG_CACHE_HOME/chipiron/record-replay-v1` (default `~/.cache`). Eight hashed
slots retain at most 64 KiB each, plus one bounded pending file and a lock per
slot. Atomic replacement and nonblocking writer locks protect concurrent readers;
slot collisions only evict a disposable preview. A cache stores the compact
sequence, never executable data or pre-rendered SVG. Version, envelope checksum,
run path, full small authority, source path/manifest digest and replay fingerprint
are checked. Changed/missing/oversized source descriptors or damaged caches miss.
These checks bind descriptors, **not all tree bytes**: every restart cache hit is
still a saved preview, not current-source certification. Unsupported local file
locking disables persistent writes without preventing session replay. No cache
or index is written inside the scientific run. The existing temporary authenticated
index remains separate and retains its unchanged full validation on reuse.

The smallest future producer improvement is to append the exact winner witness
and node ID to the existing accepted record/status publication, bound to its
immutable source digest and versioned export-order selection contract. Persist it
where the existing selector already knows the winner; do not add another scan or
database. This requires separate producer review and is not part of this PR.

### Owner measurement gate

Targets, not established results: compact cold load <1 s, cached opening <500 ms,
perceived navigation <100 ms. Quick fixture checks are correctness evidence, not
real-run performance measurements. The owner probe separates backend imports,
metadata, compact cold/cached loads, one-pass reconstruction, SVG rendering,
server readiness, first Record request, real headless browser frames and process
restart. Optional authenticated cold/reuse timings expose the reader's nested
index observation. Source-byte verification is timed around the unchanged reader
method. Reader/index timings also contain canonical/contract checks; overlapping
observations are not additive.
Manual physical-display latency still requires observation in the owner browser.

One fresh external output directory; total cap 600 seconds; aggregate retained
allowance 4 GiB; preflight at least 8 GiB free on the output filesystem. There have
been no owner probe attempts for this revision. Existing Chrome, Node and the
compatible offline Python dependency donor are reused; no environment, package
or browser installation. This is read-only dashboard observation, not a scientific
trajectory, migration, training or benchmark of the search algorithm.

Run the command in the independent replay handoff after quick checks. It invokes
`scripts/measure_morpion_record_replay.py --work-dir RUN --output NEW_DIRECTORY`.
Add `--verify-source` to include two authenticated opens (cold/index reuse) within
the same cap. Keep completed or failed evidence; a retry counts against the same
allowance. `source.json`, backend/server/browser logs, `startup-{1,2}.json`,
`ui-{1,2}.json`, screenshots and `exit-code.txt` are retained. Success is exit 0;
missing stages/timeouts are inconclusive, not passing measurements. Required
repository integration/CI classification remains C's gate; no automatic FULL run
is added by these quick tests.

### Packaged replay acceptance

The installed CI selection builds and installs the wheel with the dashboard extra.
`test_replay_component_resource_is_packaged` loads its HTML with
`importlib.resources`, constructs the actual component and requires the exact
Streamlit dashboard pin declared in `pyproject.toml` under
`CHIPIRON_TEST_INSTALLED=1`. CPU constraints must match that declaration.
The installed distribution version and actual imported module version must agree.
Local source checks with a compatible
older donor do not satisfy that pinned installed gate. For a separate owner-built
wheel, `scripts/verify_morpion_replay_wheel.py --wheel WHEEL --output NEW_DIRECTORY`
checks the archive member, extracts it into a fresh external directory, asserts
wheel import provenance, verifies its dashboard requirement against the source
declaration, and constructs the component under that exact Streamlit version. It
installs nothing and fails before creating output if that dependency is missing.
Measurement retries can use `--seconds REMAINING` to preserve the original shared
time allowance; completed and failed attempt directories remain evidence.

The Record router requests `load_dashboard_snapshot(..., record_only=True)`.
It retains the existing bounded authority/history/Dataset reads and the same
record/frontier precedence, while skipping Training, active-model bundle,
activation, runtime-worker and managed-time inspection. Its header says **saved**;
Overview remains the source of lifecycle and worker status. The history chart is
loaded only after selecting **Show record history**, so initial replay opening
does not import or render Plotly on that route. Explicit source verification
rechecks the same lightweight authority before retaining session verification.

## Family interface and linked observations

The five views share Chipiron's local ivory/green visual identity and packaged
fonts; no font, illustration or scientific artifact is fetched from a public
service. The horizontal navigation keeps Overview, Tree, Record, Evaluator and
Operations separate. Chipiron accompanies the overview, Anemone the saved graph,
Coral the model evidence, Atomheart record replay and Parsley operations.
Illustrations stay outside plots and the replay board.

Overview and Tree expose the same lightweight graph-observation selector. Its
orange dot and **Selected observation** label connect the chart to a card showing
the retained count, change from the prior observation on the same ancestry and
available interval. Keyboard selection uses a native Streamlit control. A zero
change is shown as zero; the first observation or missing evidence stays unknown.
Negative changes are retained because recovery can reduce a graph. Wall intervals
retain gaps; budget-display intervals are explicitly estimated. None of these
quantities is a search-operation count or proof of continuous activity.

The card's source expander uses already loaded small observations. Selection does
not inspect a checkpoint, load weights or execute a search. Undated counts remain
in the existing table, and full checkpoint/branch navigation and statistics retain
their separate explicit load controls. No principal variation or branch geometry
is inferred from aggregate node counts. Source precedence, accounting, published
versus live evidence, Record verification/cache semantics and the read-only run
boundary are unchanged. The five-observation B3 example exists only in a focused
presentation regression; production views continue to read the selected run.
