# Incremental validation: prototype and implementation proposal

The short
[CI latency decision](ci_latency_decision.md) records the current baseline and the
historical PR197 proposal, including runner variability,
scheduling/capacity models and proposed profiles. None of those profile changes
is active. The investigation history below retains its original scope.

This is the investigation baseline retained at `2c816294`. The subsequent integrated
implementation of same-candidate retries is described in
[CI scope and evidence](ci_validation.md#evidence-and-operational-limits).
Impact-based covered selection remains a proposal; the historical projections
below are not measurements of that implementation. The separately approved
37-case uncovered PR policy now lives in [CI scope](ci_validation.md); nightly,
local FAST and release retain their complete uncovered selection. See the
[PR195 results and separate FAST proposal](#pr195-results-and-separate-fast-proposal)
for the measured integration outcome and the next policy decision.

Prefer the existing evidence verifier and shadow selector, adding authenticated
reuse of successful jobs before introducing authoritative test selection. Keep
NORMAL and release qualification unchanged. Static imports and coverage contexts
are useful advisory evidence; neither currently establishes safe omission for
Chipiron's scientific runtime. This document proposes future changes, not a new
permission, scheduler, branch-protection rule or qualification contract.

The investigation starts at main `e26b59e0` (PR193). PR194's candidate
`e2167c59` is included in offline impact analysis, using PR193 observations;
its active retry is deliberately left to its existing CI owner. The completed
first attempt was inspected once after that owner reported its failure. No new hosted
run, installation, FULL or scientific execution was performed.

## What the existing evidence establishes

These are observed CI workflow times, from creation to final update, and summed
job start-to-completion seconds divided by 60, not rounded billing minutes.

| PR / ordinary run | Elapsed | Runner-minutes | Critical shard test step | Coverage combine step |
| --- | ---: | ---: | ---: | ---: |
| [191 / 52013438265](https://github.com/victorgabillon/chipiron/actions/runs/52013438265) | 18m18s | 101.13 | 755s | 84s |
| [192 / 52072241776](https://github.com/victorgabillon/chipiron/actions/runs/52072241776) | 17m56s | 102.63 | 757s | 67s |
| [193 / 52085358596](https://github.com/victorgabillon/chipiron/actions/runs/52085358596) | 16m01s | 101.05 | 619s | 73s |

PR192's fixture families saved about 363 cumulative phase seconds, but other
families grew by about 303 seconds. Its 22-second elapsed reduction did not reduce
runner consumption. PR193 changed runtime behavior and inventory; its improvement
cannot be attributed to validation infrastructure alone. PR192 retained every
PR191 test ID, adding nine. Its installed fixture witnesses passed; coverage had
the same file/exclusion and executed-branch universes, with two fewer executed
lines on an ephemeral-file disappearance path. That is not exact line equality.

PR193 has 6,049 NORMAL IDs. Its critical `full-0` job took 812s, including 108s
installing the test environment, 24s independent reference collection and 619s
testing. The evidence job took 97s, including 73s coverage reconstruction.
The whole workflow has 342s outside that shard's test step. These costs overlap
across runners; summing them does not give a new critical path. The six suite jobs
consume 4,486 runner-seconds. FAST separately consumes 724s, so it remains a
substantial floor even if the covered suite becomes perfectly balanced.

[PR194 run52090403144, attempt1](https://github.com/victorgabillon/chipiron/actions/runs/52090403144/attempts/1)
subsequently supplied a concrete retry case: all six suite jobs succeeded, but
dashboard evidence upload failed and aggregation correctly refused qualification.
The jobs consumed 6,818 runner-seconds (113.63 minutes); successful jobs accounted
for 5,847 seconds (97.45 minutes), including 4,580 seconds in the suite shards.
The first-job-start to final-job-end interval was 18m44s. This is a failed attempt,
not an improved qualification result. At inspection, the run's artifact listing
contained no attempt1 artifacts; no retained qualification or actual salvage of
that work is claimed. C owns the unchanged-source retry and its final outcome.

Keep six shards. Recalibration alone cannot remove setup, the longest indivisible
fixture units or FAST. Continue measuring these from ordinary required runs; do
not start another FULL solely to fit a duration plan.

## Tool comparison for this architecture

| Approach | Useful property | Material limitation / decision |
| --- | --- | --- |
| pytest-testmon 2.4.2 | Mature persisted runtime dependency selection and xdist support | Tagged code rejects concurrent pytest-cov **branch** coverage, which NORMAL requires. Its collector excludes interpreter library directories, including ordinary site-packages: installed-wheel body dependencies are not dependable. Do not add it to current authoritative lanes. |
| pytest-cov 7.1 + coverage 7.18 contexts | Reuses existing coverage machinery and records test/setup/run attribution | Child coverage does not automatically identify the owning test; shared fixture setup records its first consumer. Use advisory contexts, not an omission certificate. |
| AST reverse imports | No installation or application import; follows removed edges using both revisions | Dynamic imports, plugin registration, test import aliases, fixture injection, data files, shell and native code are incomplete. Use as an additional inclusion source. |
| Existing shadow selector | Already compares exact membership, failures and measured phases; tiny reviewed maps | Only two narrow maps; recent PRs all fall back broadly. Extend reviewed boundaries only when omission evidence supports them. |
| Combined evidence | Union literal callers, observed contexts and reviewed ownership, then broaden uncertainty | Preferred direction. A context map's missing edge never proves independence. Avoid a general dependency framework until an actual narrow component benefits. |

Testmon's tagged configuration explicitly selects `ctrace` on CPython3.14; its
matrix includes Python3.14/pytest9.0.1, but does not establish our exact
pytest9.2/xdist3.9/installed-wheel combination. Version-based environment tracking
also cannot establish identical bytes for a rebuilt same-version scientific wheel.
These conclusions come from [configuration](https://github.com/tarpas/pytest-testmon/blob/v2.4.2/testmon/configure.py),
[collector implementation](https://github.com/tarpas/pytest-testmon/blob/v2.4.2/testmon/testmon_core.py)
and [test matrix](https://github.com/tarpas/pytest-testmon/blob/v2.4.2/tox.ini);
testmon was not installed or benchmarked here.

For coverage contexts on this CPython3.14 toolchain, explicitly select `ctrace`:
the default sysmon core does not provide the required dynamic context support.
Retain branch coverage, parallel data and subprocess patching. See the
[coverage core contract](https://coverage.readthedocs.io/en/7.18.0/config.html#run-core),
[pytest-cov contexts](https://pytest-cov.readthedocs.io/en/latest/contexts.html)
and [subprocess guidance](https://pytest-cov.readthedocs.io/en/latest/subprocess-support.html).

A local pure-Python probe used the existing Python3.14.10, pytest9.2.0,
pytest-cov7.1.0 and coverage7.18.0 with branch/subprocess coverage. Both two-test
invocations passed: baseline 0.866s, contexts 0.666s. One ordered pair is **not**
an overhead estimate. A shared module fixture's setup line belonged only to the
first test; a shared body line belonged to both. Direct Python and bash-to-Python
children were covered, but their lines had only the empty context. xdist was
installed, not enabled in this probe. It does not establish installed-wheel or
native-worker attribution.

Any production context experiment therefore needs fixture-to-all-consumer closure,
explicit child ownership or broad fallback, and installed-path normalization using
the existing exact-byte source map. Native extension internals are not Python line
dependencies. External executable, dependency, config, generated-data and launcher
changes remain broad unless an explicit reviewed contract covers them. Abrupt
process death can leave coverage unflushed; absence is uncertainty, not zero impact.

## Offline replay and failure recall

The prototype compares literal reverse imports with the existing conservative
guard. The following **raw static proposals are unsafe hypotheses**, not proposed
CI routing. Costs use retained successful phase observations, hence hindsight;
they omit setup, collection, new cases, cold-fixture effects and runner variability.

| Change | Raw static IDs / reference | Raw static / all phase seconds | Guarded IDs | Planning time |
| --- | ---: | ---: | ---: | ---: |
| PR188 | 5,127 / 6,002 | 6,790 / 6,952 | 6,002 | 3.00s |
| PR191 | 403 / 5,993 | 909 / 7,012 | 5,993 | 2.88s |
| PR192 | 349 / 6,002 | 941 / 6,952 | 6,002 | 2.81s |
| PR193 | 5,098 / 6,049 | 6,440 / 6,587 | 6,049 | 2.86s |
| PR194 | 5,084 / 6,049 | 6,417 / 6,587 | 6,049 | 2.92s |

PR188 uses PR192's later inventory/costs; PR194 uses PR193's. Other rows use
their corresponding completed run. The replay uses each PR's base-to-head diff;
this is a retrospective counterfactual, not an authenticated baseline replay.
The CLI below instead requires the baseline tree to match its supplied evidence.
Recent runtime changes reach about 98% of measured work. PR191/192's smaller raw
sets omit infrastructure/build impact, so they cannot justify dropping the broad
suite. No authoritative selection savings have been demonstrated for these PRs.

Four retained logs from PR188 run51937751653 contain **72 unsuccessful node IDs:
58 FAILED and 14 ERROR**, not 72 failed assertions. All are in the later inventory
and both static and guarded proposals. The 14 setup errors concern Coral fixture
compatibility. The retained diagnosis distinguishes obsolete managed-storage
fixtures from production monitoring/storage failures; inclusion does not claim
72 independent production defects or successful replay of the failing revision.

The retained native resume/fork FULL failure is also selected by the broad shadow
proposal, but its pedantic exclusion means NORMAL would not execute it. PR191's
earlier eager-coverage-import and hidden-distribution-upload failures were quality/
build failures before runtime execution. A test-node selector cannot detect those;
their existing infrastructure gates must remain. These commits required fixes,
not unchanged-commit retries with completed runtime work to salvage.

The two existing narrow maps provide more promising **counterfactual** local costs:
the integer-reduction SVG adapter selects three IDs / 0.004 phase seconds;
Morpion symmetry selects 177 IDs / 16.23 phase seconds. Map planning took 0.018s
and 0.014s respectively. Neither is an actual isolated historical failure replay
or runner wall-time measurement. There is no held-out failure evidence yet that
justifies making either reduced map authoritative.

## Minimal prototype

Run with a compatible existing Python from the repository root:

```bash
python -m scripts.ci_test_impact \
  --qualification /path/to/qualification.zip \
  --baseline VERIFIED_COMMIT --candidate CANDIDATE_COMMIT \
  --output /existing/scratch/impact.json
```

The input must be an already authenticated complete qualification archive or its
JSON. This offline tool does not authenticate GitHub provenance. It checks full
phase receipts and exact profile membership, requires the evidence baseline tree,
and takes **all changes since that baseline**, not only the last commit. It reads
committed Python blobs without importing Chipiron or modifying the checkout.
Uncommitted edits are not evaluated. Renames become deletion plus addition.
Old and new import graphs retain removed dependencies. Dynamic/unparseable code
forces broad fallback outside verified prose scope; this deliberately conservative
prototype does not attempt to localize every unknown dependency.

Output always says `advisory_only`, `complete_qualification=false` and
`candidate_collection_required=true`. New/unobserved test files are exposed;
historical inventory is never presented as current complete selection. Its optional
two-worker cost replay is test-only, not a six-shard latency or billing forecast.
Nothing invokes pytest, changes a gate or supplies qualification to CI. Six focused
maintenance regressions cover deleted imports, package initialization, shared
helpers, unknown code, incomplete evidence, prose verification and cumulative diffs.
The real PR193-evidence-to-PR194 CLI invocation completed in 2.914s and retained
all 6,049 historical IDs.

## Reuse architecture: smallest safe sequence

1. **Successful jobs within the same candidate.** Use GitHub's existing failed-job
   rerun, not a new scheduler. It preserves SHA/ref and reruns dependent jobs; see
   [GitHub's rerun contract](https://docs.github.com/en/actions/how-tos/manage-workflow-runs/re-run-workflows-and-jobs).
   Current artifact names, aggregation and `check_qualification` require one
   attempt, so merely clicking this is insufficient: successful old lanes are
   rejected or absent from the new download pattern. Replace the single-attempt
   assumption with an explicit lane-to-job/attempt/artifact manifest. Authenticate
   exact source/tree, installed bytes, wheel/sdist hashes, dependency bytes and
   versions, interpreter/platform, profile, selection/order/workers, workflow and
   coverage configuration. Validate every original seal, phase and coverage union.
   Retain original attempts; never rewrite receipts as freshly executed. Reject
   missing/expired/corrupt evidence, changed inputs, ambiguous lane ownership and
   incomplete selections. A later failed lane cannot be hidden behind its older
   success. A passing retry keeps the original failure visible. Distinct attempts
   are not scientifically invalid by themselves; identity and isolation matter.

   PR194 attempt1 demonstrates 5,847 runner-seconds of successful work potentially
   avoidable on retry, **conditional on preserved authenticated artifacts**. Their
   availability was not established: the observed listing lacked attempt1 data.
   Prove prior-attempt retention/download behavior before enabling this path;
   a success status cannot replace the original sealed evidence. For scale only,
   PR193's successful dashboard and evidence jobs took 176s and 97s, respectively,
   suggesting a roughly five-minute retry rather than another complete suite if
   setup/network costs stay similar. This is a cross-run projection, **not an
   observed retry saving**. An all-green first run gains nothing from retry reuse.

2. **Identical tested merge inputs.** Preserve existing post-merge reuse, already
   observed after PR192. It authenticates merge parents, tree, source objects,
   workflow, profile and artifact identity; tree equality alone is insufficient.
   Generalizing to another PR attempt must also account for commit-sensitive
   packaging/provenance and trusted origin. Do not replace these checks with a
   cache hit or package version comparison. Immutable wheel/download caching is
   useful; sharing writable test environments or cached mutable fixture trees is not.

3. **Consecutive commits and isolated changes.** Only after reviewed dependency
   boundaries and recall evidence, retain a last-verified identity per reusable
   unit. Diff that identity against the candidate, including all intervening PR
   commits and main changes, additions/deletions and fixture/config/dependency
   changes. Never diff only HEAD~1 or blindly advance the baseline after a partial
   run. Unknown edges, new tests, missing evidence or changed tool contracts broaden
   validation. Extend existing literal maps first; union static/context evidence
   can add tests but cannot establish absence. Reuse existing verified prose rules
   for documentation-only changes, including their executable-content checks.

4. **Coverage and unattended validation.** Selected execution gets a selected-scope
   receipt with IDs, omitted/unverified work and original evidence sources. Do not
   merge old coverage across changed source universes or call the result freshly
   complete NORMAL. Same-candidate lane reuse can retain complete profile status
   only after exact membership and raw line/arc union checks. Keep ordinary broad
   NORMAL authoritative while selection remains advisory, retain scheduled NORMAL,
   and retain exhaustive release/manual pedantic qualification separately. Any
   authoritative reduced gate requires explicit review; this patch enables none.

## Targets, remaining evidence and implementation order

| Target | Practical path | Current limit |
| --- | --- | --- |
| Local affected tests within 30s | Existing environment, explicit node IDs, narrow reviewed map; `--lf`/`--ff` for prioritization | Symmetry's 16.23s phase work leaves limited collection/import headroom. Failure cache is not impact analysis. |
| Isolated PR feedback in 1–3m | Reviewed component contract and lightweight existing tooling; reuse unaffected exact work | Current scientific setup alone takes 73–110s per lane. No measured authoritative isolated-PR speedup yet. |
| Broader scientific integration in 5–10m | Runtime/fixture improvements plus existing six-shard scheduling; remove duplicate work only with mode-equivalence evidence | PR193 is 16m01s. Static selection retains ~98% of work; FAST and setup remain substantial. |
| Comprehensive unattended / exhaustive release | Existing scheduled NORMAL plus explicit complete pedantic/release path | Reduced feedback must never be relabeled exhaustive qualification. |

Start with this advisory prototype and concise CI-owner instructions, then implement
the bounded same-candidate retry manifest with refusal tests and one ordinary
authorized retry when a real failure makes it useful. Next collect contexts in an
ordinary authorized lane using existing coverage, measuring matched timing, data
size, xdist/installed-path and child attribution. No new FULL is needed. Keep
native and shell ownership broad until demonstrated.

Before enabling one reduced contract, replay held-out isolated failing changes and
canaries for deleted imports, later shared-fixture consumers, subprocesses, config,
native dependencies and rebuilt same-version wheels. Measure warm/cold collection
and matched context overhead; the tiny probe is not sufficient. Testmon needs a
separate approved tooling trial if its installed-package and branch-coverage
constraints become resolvable; it is not the first implementation step.

The permanent instructions assign one CI owner, native completion waiting, reuse
of exact evidence, minimal reporting and no duplicate whole-suite local/hosted
validation. Existing diagnosis/design skills already avoid per-phase approval;
the diagnosis addition points to retained evidence rather than adding a framework.
Standard pytest [failure-focused reruns](https://docs.pytest.org/en/stable/how-to/cache.html)
remain useful locally, with their ordinary scope clearly stated.


## PR195 results and separate FAST proposal

**Historical proposal, subsequently approved for ordinary PRs only.** The current
[selection contract](ci_validation.md#six-validation-shards-and-early-feedback)
retains complete uncovered FAST nightly and for release qualification. Local `make test-fast`, covered NORMAL,
independent installed-package checks and exhaustive release qualification remain
unchanged. No FULL or scientific execution was used for this investigation.

### Measured integration outcome

[PR195](https://github.com/victorgabillon/chipiron/pull/195) merged at
`10b2880ec44b93961236e9280db1cea863d979a2`. Its tree
`43c8f6611a85282a1bfb87b77a7c5f7a9a6be0b7` and parents match the tested PR merge
`f4a5a84dfaa40d7b097ec8a3d9b774158c725e7f` (head `a6032d39`).

| Work executed | Elapsed | CI runner-minutes | Acceptance |
| --- | ---: | ---: | --- |
| [Ordinary NORMAL, attempt1](https://github.com/victorgabillon/chipiron/actions/runs/52105677948/attempts/1) | 19m42s | 107.15 | 6,083 NORMAL IDs exactly once; 1,366 additional uncovered executions; complete NORMAL coverage |
| [Controlled dashboard retry, attempt2](https://github.com/victorgabillon/chipiron/actions/runs/52105677948/attempts/2) | 5m06s | 4.97 | Only dashboard, aggregation and final gate executed; 11 successful jobs inherited |
| [Equivalent-tree main reuse](https://github.com/victorgabillon/chipiron/actions/runs/52108996560) | 53s | 0.75 | Authenticated attempt2 evidence; scope, quality and final gate passed; runtime/static/aggregation skipped |

Elapsed means workflow creation to final update; runner-minutes sum actual job
intervals, excluding documentation and billing rounding. Attempt2 counts its three
new executions, not inherited jobs. These are different workloads, not a matched
full-rerun counterfactual. Documentation also passed on both PR and main.

The partial retry retained all 13 original artifacts and added two. Original
non-dashboard lane records, installed build identities, membership and complete
coverage files/totals matched exactly. Replaying producer authentication against
raw GitHub attempt metadata reproduced the accepted origins. The main route names
attempt2 and qualification ZIP digest
`20214292fb0bd5b63a1c4f831fcce2992b5b0d79e6372e40493f680221300359`.
Neither run claims exhaustive FULL qualification.

An earlier candidate failed on two test adapters: the profile-refusal mutation did
not change an already-NORMAL profile, and a progressive test wrapper omitted the
new origin fixture argument. Corrections `fe598e90` and `a6032d39` preserve the
refusal assertions and fresh model-only preparation. Its
[failed run](https://github.com/victorgabillon/chipiron/actions/runs/52103360677)
remains visible and separately cost 18m31s / 104.17 runner-minutes; its final gate
correctly rejected incomplete evidence.

Prediction-origin fixture families used 83.76 → 37.50 cumulative phase seconds in
covered execution (55.2% less), and 68.78 → 41.40 uncovered (39.8% less), comparing
PR194 with PR195. The earlier matched local check fell 74.99 → 37.38 wall seconds
with two additional isolation controls. Hosted phase totals are not wall time.

**Successful first-attempt CI did not become faster overall:** PR194 took 19m35s /
104.25 runner-minutes, versus 19m42s / 107.15 here. The critical shard's test step
fell 834 → 782s, while time before/after it grew 341 → 400s. This does not establish
that recalibration caused the 52s test-step reduction; runtime and runner variance
remain. The projected 122s placement improvement was not demonstrated end to end.

### Which duplicate execution has a distinct purpose?

All 1,341 PR194 FAST IDs also ran in covered NORMAL; the same holds for all 1,366
PR195 FAST IDs. The extra mode disables instrumentation. It can expose different
interleavings, process-start/death timing, lock/signal behavior and deadline races.
It does not add a different scientific oracle by itself. Neither observed PR195
failure was unique to uncovered execution, and no uncovered-only historical defect
was established in this review. A green run cannot prove equivalent defect recall.

The proposed 37-case set below retains real process deaths on both sides of durable
publication; both reservation policies; all five supervisor-handoff variants;
pre/post-setsid cleanup races; deadline/failure priority; kernel lock expiry and
release; signal cancellation; native grant idempotence; real Growth/Dataset/Training
overlap; prepared-input retirement; Torch ownership and Python3.14 forkserver use.

Configuration, provenance/hash refusal and numerical-policy matrices are stronger
candidates for covered-only execution: their existing assertions already run in
NORMAL. Not every omitted case is deterministic. Other signal, foreign-identity,
lock/stage and handoff combinations would lose their second execution mode while
remaining covered in NORMAL and retained in exhaustive release qualification.
Owner review must explicitly accept that boundary; this is a representative set,
not proof that all 1,329 omissions are mode-insensitive.

Proposed exact IDs, verified present and passing in the PR195 installed FAST and
covered inventories (this block is documentation, not an executable selection):

```text
tests/environments/test_morpion_durable_training_crashes.py::test_actual_crash_recovery[before_replace]
tests/environments/test_morpion_durable_training_crashes.py::test_actual_crash_recovery[after_replace]
tests/environments/test_morpion_fenced_dataset_crashes.py::test_crash_recovery[before_commit]
tests/environments/test_morpion_fenced_dataset_crashes.py::test_crash_recovery[after_commit]
tests/environments/test_morpion_learning_schedule_recovery.py::test_reservation_is_atomic_across_real_process_death[BoundedGrowthWindow-before]
tests/environments/test_morpion_learning_schedule_recovery.py::test_reservation_is_atomic_across_real_process_death[BoundedGrowthWindow-after]
tests/environments/test_morpion_learning_schedule_recovery.py::test_reservation_is_atomic_across_real_process_death[ReadyBoundedGrowthWindow-before]
tests/environments/test_morpion_learning_schedule_recovery.py::test_reservation_is_atomic_across_real_process_death[ReadyBoundedGrowthWindow-after]
tests/environments/test_morpion_persistent_shutdown.py::test_actual_supervisor_handoff_and_worker_descriptor_cleanup[False-False-False-False]
tests/environments/test_morpion_persistent_shutdown.py::test_actual_supervisor_handoff_and_worker_descriptor_cleanup[True-False-False-False]
tests/environments/test_morpion_persistent_shutdown.py::test_actual_supervisor_handoff_and_worker_descriptor_cleanup[False-True-False-False]
tests/environments/test_morpion_persistent_shutdown.py::test_actual_supervisor_handoff_and_worker_descriptor_cleanup[False-True-True-False]
tests/environments/test_morpion_persistent_shutdown.py::test_actual_supervisor_handoff_and_worker_descriptor_cleanup[False-True-False-True]
tests/environments/test_morpion_persistent_shutdown.py::test_owned_monitor_preserves_deadline_failure_and_cancellation_priority[running-1799.0-7199.8-False-0-supervisor_deadline]
tests/environments/test_morpion_persistent_shutdown.py::test_owned_monitor_preserves_deadline_failure_and_cancellation_priority[stopped-183.0-7199.8-False-1-persistent_worker_failed]
tests/environments/test_morpion_monitor_shutdown_edges.py::test_cleanup_discovery_exception_reaps_owned_processes_and_restores_handlers
tests/environments/test_morpion_monitor_shutdown_edges.py::test_supervisor_death_before_first_sample_reaps_registered_writers[forged_status]
tests/environments/test_morpion_monitor_shutdown_edges.py::test_actual_shell_dispatch_during_cleanup[False]
tests/environments/test_morpion_monitor_shutdown_edges.py::test_actual_shell_dispatch_during_cleanup[True]
tests/learning/test_torch_execution_profile.py::test_concurrent_scope_entry_rejected_but_workers_can_observe
tests/environments/test_morpion_ownership_wait.py::test_learner_waits_for_release_without_touching_authority
tests/environments/test_morpion_ownership_wait.py::test_learner_wait_timeout_is_bounded
tests/environments/test_morpion_continuous_shutdown_contention.py::test_native_contention_closes_and_finalizes
tests/environments/test_morpion_continuous_shutdown_contention.py::test_foreign_lock_expires_closure_without_mutation
tests/environments/test_morpion_continuous_lease.py::test_reader_waits_without_growth_and_keeps_original_clock[stable-TRAIN]
tests/environments/test_morpion_continuous_lease.py::test_reader_waits_without_growth_and_keeps_original_clock[native-COMPARE]
tests/environments/test_morpion_continuous_lease.py::test_expiry_does_not_consume_or_renew[stable]
tests/environments/test_morpion_continuous_lease.py::test_expiry_does_not_consume_or_renew[native]
tests/environments/test_morpion_continuous_lease.py::test_shutdown_interrupts_wait_and_releases_leases[15-stable]
tests/environments/test_morpion_continuous_lease.py::test_shutdown_interrupts_wait_and_releases_leases[2-native]
tests/environments/test_morpion_growth_publication_wait.py::test_prepared_work_survives_transient_contention_once[1]
tests/environments/test_morpion_growth_publication_wait.py::test_native_shutdown_or_deadline_interrupts_prepared_wait[15]
tests/environments/test_morpion_managed_native.py::test_installed_inert_two_sessions_and_duplicate_request
tests/environments/test_morpion_learning_schedule.py::test_real_dataset_and_training_overlap_growth_at_exact_gate[BoundedGrowthWindow]
tests/environments/test_morpion_learning_schedule.py::test_real_dataset_and_training_overlap_growth_at_exact_gate[ReadyBoundedGrowthWindow]
tests/environments/test_morpion_prepared_dataset.py::test_real_worker_handoff_and_retirement[False]
tests/players/test_python314_runtime.py::test_real_player_uses_python314_default_process_context
```

### Expected savings and the remaining critical path

The 37 retained cases account for 174.92 of 922.39 measured FAST phase seconds,
an 81.0% reduction in recorded work. Existing two-worker file-scheduling replay
estimates 89.22s versus 466.66s for the full selection; actual full FAST pytest took
495.26s. This is an offline fixed-cost projection, **not an execution of the reduced
suite**. Retained cases were charged only 0.040s of setup in that run: dropping
other first consumers can move cold fixture costs onto them. Collection, imports,
IPC and scheduling variation are not represented by phase replay.

The actual FAST job took 10m25s, including 91s building its installed environment,
and started 63s after workflow creation. Holding other costs fixed, replacing the
replayed test work suggests roughly 4m08s/job, 5m11s from workflow creation and
6.29 runner-minutes saved. Cold fixtures may erase part of that saving. This does
not promise 1–3-minute feedback, and FAST was off the critical path: reducing it
alone would not reduce the observed 19m42s broad workflow.

The next substantial successful-run opportunities are:

| Area | Observed cost / next investigation | Boundary to preserve |
| --- | --- | --- |
| Critical shard environment and coverage aggregation | 118s environment build; 101s coverage combination; 233s before and 167s after its test step overall | Exact installed bytes and complete raw line/arc aggregation; investigate existing dependency reuse and processing costs before adding infrastructure |
| Critical shard families | Continuous races 316s, durable closed crashes 185s, prepared Dataset 132s cumulative phase work | Real death/recovery and contention positions; measure preparation separately before proposing simplification |
| Activation edges | 16 stale-binding/corruption cases repeat preparation; 39.18 phase seconds in PR194 | One earned immutable non-managed baseline could replace 15 preparations; private mutations and all assertions remain. Preserve the progressive-refusal direct caller's model-only mode |
| Streaming Dataset | 36 size/policy parity cases, 115.81 phase seconds in PR194; input generation already shared, reader index rebuilt | Investigate one immutable index per size/worker with separate connections and policy tables. Keep every legacy byte/counter oracle, cold construction per size, malformed-input and interruption witnesses |

The last two costs are affected work, not claimed savings. Managed session parents
and absolute ownership roots cannot be copied generically. Quality's distribution
build was only 5s; optimizing that alone will not reach the broad under-10-minute
target. C retains priority on live-runtime changes and overlapping tests.

### Smallest subsequent implementation sequence

1. Review the 37-case boundary and omitted uncovered variants. Keep this policy
   separate from the already-integrated retry mechanism.
2. If approved, use explicit pytest node IDs for the hosted uncovered lane, binding
   the literal list to existing input identities and receipts. Validate every ID
   against independent collection and require exact resulting membership. Keep
   `make test-fast` unchanged; no new scheduler, marker framework or dependency tool.
3. Measure cold/warm installed execution during ordinary authorized CI, including
   setup transfer, runner cost and final gate. Retain all covered NORMAL IDs and
   exhaustive release requirements; do not describe the selected lane as complete
   qualification. Impact selection remains advisory.
4. Address the measured critical-shard preparation and environment/aggregation costs
   next, in bounded changes coordinated with their owners. No reduced selection is
   activated by this document.


## Approved FAST and latency implementation

Ordinary PRs execute the reviewed 37 literal uncovered witnesses. The independent
full collection supplies their marker membership, and authenticated qualification
requires the exact list, complete phases and JUnit. Other event/profile combinations
retain the existing full FAST selection. Post-merge reuse validates the original
PR event and successful producers; it does not pretend a nightly suite executed.
All covered NORMAL membership and exhaustive release requirements remain.

The local matched checks below used the same CPython 3.14 donor, source imports,
serial execution, explicit IDs and no coverage. They are developer measurements,
not installed-wheel qualification or hosted speedup estimates.

| Change | Before | After | Evidence and limits |
| --- | ---: | ---: | --- |
| 16 activation stale-binding/corruption cases | 34.05s | 7.58s | Earn one real parent, copy independent files and state; unchanged mutations/assertions. Progressive model-only callers still build their own parent. |
| Two 10,000-row streaming policies | 8.10s | 7.00s | Share read-only source/index bytes; fresh connections, TEMP tables and output. All nine policies and four populations remain selected. |
| Four smaller continuous/prepared fixtures | 41.90s | 42.98s | No gain; discarded. Existing fixtures remain unchanged. |

New controls verify that corruption of one activation copy leaves its source and
sibling intact, and that simultaneous streaming readers keep private TEMP tables
and output. The durable crash fixture already uses a tiny two-node parent; its
actual process starts and injected recovery boundaries remain. No runtime source,
scientific parameter, dependency or environment changed.

Coverage aggregation removes two disposable full-source JSON generations. Each
shard receipt is still independently reconstructed, the combined raw line/arc union
is exact, and an empty-data analysis still establishes the complete source universe.
Real child-process and corruption regressions compare fresh and receipt-checked
results exactly except for timestamps. This establishes equivalent output, not a
measured hosted latency gain. A synthetic timing probe failed to produce valid
branch data and supplies no performance claim.

Quality/build now starts alongside scope routing. Runtime execution still needs
both results; the final gate is unchanged. PR195 had 19s of routing before quality:
removing that dependency can save that interval on full runs, subject to runner
queues. Scoped docs/reuse runs now also do the small candidate build. This is a
latency/cost tradeoff, not a test-selection reduction.

### Environment evidence and next decisions

PR195's critical `full-5` job restored a 1.50 GB pip cache in 18s, installed system
packages in 15s and outer tools in 8s. The 118s Tox preparation included about
109.8s in scientific/application dependency installation, 4.4s in initial test/build
dependencies and 2.2s in candidate-wheel installation/freeze. Existing logs cannot
separate dependency resolution, network transfer, unpacking and compilation inside
that 109.8s. New sealed timestamped pip logs allow that distinction on ordinary CI.
The candidate wheel remains independently installed and its bytes authenticated.

A [pip cache](https://pip.pypa.io/en/stable/topics/caching/) stores HTTP responses
and wheels, not a prepared environment. Exact current constraints are retained.
A prebuilt dependency wheelhouse could avoid repeated downloads/resolution, but
must be tied to the exact closure and platform and compared with transfer costs;
a same-run producer would add a serial dependency to the critical path. A reused
installed environment would additionally need a reviewed isolation and provenance
contract. Neither is adopted here.

[uv's CI guidance](https://docs.astral.sh/uv/guides/integration/github/) offers a
plausible installation trial, but it is a new tool requiring review. Its
[pip compatibility contract](https://docs.astral.sh/uv/pip/compatibility/) differs
for configuration/index handling and default bytecode compilation. A fair trial
must pin uv, retain the exact CPU wheel identities, explicitly map the PyTorch
index and account for import/child-process time as well as install time. Do not
infer a gain merely from deferred compilation or an existing download cache.

PR195's 101s coverage step included environment creation, installation, combination
and verification; the unchanged partial retry took 78s. It was not 101s of SQLite
combination alone. Hosted measurements are needed to attribute the report reduction.

The broad target remains unmet: PR195's critical test step alone took 782s, with
400s elsewhere on the workflow path. Other shard test steps were 747s and 738s;
optimizing only the slowest shard will quickly expose them. FAST reduction mainly
saves runner cost. Sub-ten-minute CI needs substantial measured fixture/runtime
improvements across these shards as well as lower install/aggregation overhead.
C owns the live-runtime work; this package neither blocks nor substitutes for it.

### First installed acceptance of the approved policy

[PR196 run52114691074](https://github.com/victorgabillon/chipiron/actions/runs/52114691074)
passed first attempt on head `f4298500`, candidate `912939a2`. It took **17m17s /
97.02 runner-minutes**, versus PR195's **19m42s / 107.15**. This is an observed
2m25s elapsed and 10.13 runner-minute reduction, not isolated causal attribution.
All 6,083 prior NORMAL IDs remain among 6,111; the 28 additions are policy/isolation
regressions. Source membership, executed lines, executed branch arcs, exclusions
and coverage totals match PR195 exactly. No exhaustive qualification is claimed.

FAST executed exactly 37 installed-wheel cases in 84.76s; its job took **3m36s**,
versus 10m25s. Coverage combination/verification took **51s versus 101s**.
The critical path moved to `full-2`: **201s before testing + 707s testing + 129s
after testing**. Even its test step exceeds ten minutes.

Matched existing activation-family phase work fell **67.01→32.30s** and streaming
family work **136.00→77.49s**; new isolation cases add 2.16s and 0.02s respectively.
These are cumulative covered phase costs, not independent wall-time savings.
Other unmodified families also changed duration, so neither the entire shard gain
nor overall elapsed improvement is attributed to these fixtures.

The critical shard's 117s Tox preparation included **23.07s before dependency
installation and 85.48s installing packages**. The first interval combines index,
resolution, cached-wheel preparation and transfer; the second does not separate
unpacking from bytecode compilation. Raw logs are retained in the authenticated
first-run artifacts. Detailed pip logging produced about59MB per lane and evidence
assembly grew **10→32s**. The final candidate therefore limits this diagnostic to
Tox preparation in `full-0`, avoiding repeated large logs in the other eight lanes.
That follow-up needs its own ordinary acceptance; the timings above remain tied
to the original measured source.
