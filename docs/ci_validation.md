# CI validation scope and evidence

Local development uses focused regression tests and relevant static/scientific
checks. Normal push/PR/scheduled CI validates the exact candidate minus reviewed
pedantic cases over 60 seconds. Complete FULL qualification is available through
manual dispatch with `pedantic=true`. Existing release validation stays complete.
No local FULL is required merely to repeat a forthcoming normal PR run.
For the advisory impact prototype and measured retry reuse, see
[incremental validation](incremental_validation.md). It changes no current gate.
Routine installed local qualification uses NORMAL plus explicitly justified
expensive cases, with all static, packaging, provenance, installed-source and
ordinary coverage checks retained. See [the local policy](testing.md#routine-installed-qualification).

The final required gate receives the exact routing report through the successful
scope job's outputs. The original routing JSON is still uploaded with a required
nonempty artifact; producer authentication and acceptance checks are unchanged.
The report is passed as quoted environment data and missing output refuses.
No external action is downloaded merely to display that already-produced report.

## Explicit normal and pedantic profiles

The reviewed individual-case list is `.github/ci-pedantic-tests.json`; its source
identity is authenticated with all other CI inputs. The metrics plugin marks
these cases before marker selection and excludes pedantic cases before normal
sharding. FAST, dashboard and integration respect the same profile. All covered
NORMAL tests and scientific assertions remain; ordinary PRs use the approved
uncovered witnesses described below. Profile costs affect placement only.

The independent unsharded reference always uses the pedantic profile for
collection only. The shared `pedantic_reference_ids` verifier requires every
manifest ID to resolve in this reference and the marked IDs to equal the manifest
exactly, without duplicates. Collection rejects unreviewed manual pedantic
markers, so they cannot silently exclude ordinary regressions. Partial focused
collections may omit unrelated manifest entries; they are not complete references.
The aggregate derives the expected normal selection by removing only these
reviewed IDs, and checks each identity and every execution phase exactly once.
Pedantic execution retains the entire original selection.
Every runtime receipt binds its profile. Mixed profiles and a normal receipt
claiming FULL qualification are rejected. Post-merge evidence can satisfy only
the same requested profile.

`complete=true` means the declared profile completed, not that excluded tests ran.
`full_qualification=true` is set only after complete pedantic execution and coverage
verification. Existing `full-*` lane/artifact filenames are retained for stable
provenance plumbing; the explicit profile and required-check summary determine
their scope. Normal coverage is the union of normal shards, not complete FULL
coverage. Newly observed `over_minute_cases` are retained for classification review.
Pedantic is an explicit manual option, with a separate concurrency group so it
does not cancel normal feedback. Its final check is named `pedantic`, leaving the
required normal `test` check separate. Default manual and scheduled runs stay normal.

## Six validation shards and early feedback

Hosted execution of `scripts/ci_test_metrics.py` retains the original exclusions,
coverage, `--dist=loadfile` and timeouts. NORMAL uses the existing capacity vector
`[1,3,3,3,3,3]`: one serial covered runner and five with three xdist workers;
pedantic retains two per runner. Both use one Torch thread. FAST and integration retain
two workers and dashboard remains serial. Local invocations can explicitly set
`CHIPIRON_TEST_WORKERS`, as described in [local validation parallelism](testing.md#local-validation-parallelism).
Every candidate declares its covered-worker count, installer and Torch thread
limit before execution. The aggregate requires this identical plan in all lanes,
checks observed worker collections and thread settings, and rejects ambiguity.
Manual NORMAL comparisons may declare two, three or four workers per runner,
or `[1,3,3,3,3,3]` / `[1,4,4,4,4,4]`; pedantic permits two.
A vector gives each covered lane its authenticated capacity. The default serial first lane
keeps reviewed process/deadline witnesses away from competing pytest workers,
while their real child processes and original timeouts remain unchanged.
A local override cannot weaken that check. The metrics plugin
partitions the **already filtered** collection using reviewed profile-specific phase durations
in `.github/ci-test-durations.json`. Costs place units longest-first across the declared
virtual worker slots; lexical and slot ties are deterministic. NORMAL charges
same-file groups on the same runner to one slot because `loadfile` rejoins them.
The serial isolation lane is assigned its sensitive files before balancing the rest.
Unknown files cost one second per collected case. Shard-placement costs never select, skip or recreate tests. The separate pedantic
classification controls the explicitly requested profile. The duration plan is part of the authenticated source inputs.

Pedantic retains the original two G100 publication-order and three expensive EMA
splits and original placement. NORMAL additionally places two transition-parent mode groups independently;
each keeps its earned parent control and both dependent descendant cases together.
Two activation-crash encoding groups each retain their immutable prepared parent
and private mutable copies, including every real process-death position.
Eleven fork refusal/activation-crossing cases with completely private preparation
may move independently. The literal groups, splits, green PR200 median costs
and original artifact provenance live in the normal duration plan. No test is
selected or omitted by these data. Every independent split retains its full history. Cases sharing a file within one shard retain `loadfile` worker locality. Each shard
starts the reviewed cheap contract files first, then expensive files, preserving
the original order within each file. All remain mandatory. Phase receipts include
wall-clock start/completion times to measure useful feedback rather than infer it
from summed durations.
`--no-loadscope-reorder` prevents xdist 3.9 from replacing that order with test-count
order. The independent unsharded reference retains the original collection order;
the verifier recomputes placement and execution order from that reference.

`full-0` first collects the original unsharded selection independently. All six
jobs retain their complete pre-partition collections, selected/deselected IDs,
worker agreement and setup/call/teardown outcomes. `full-evidence` rejects missing,
extra or repeated test identities and incomplete phases. Parameterizations and
setup skips retain the existing reporter's semantics. This proves selection
against the current candidate, without freezing a historical test count.

Each shard retains original line/branch/subprocess coverage and its raw database.
The aggregate installs the tested wheel at the original environment path and
combines the six databases. Four fresh analysis processes reconstruct the original
shard reports; serial, two-process and four-process verification must agree exactly.
It checks identical source and statement/branch
universes, exclusions, and the exact union of executed lines and branches. Coverage is complete only for its declared profile; normal coverage is not FULL. Every runtime lane preserves its original
before/after installed scientific verification, origin check and `pip check`.
Every runtime shard also retains strict distribution checks.

Ordinary pull requests run the exact 37 uncovered witnesses in
`.github/ci-fast-pr-tests.json`. The independent unsharded reference records FAST
markers; the aggregate requires every reviewed ID to be present in that reference
and every selected witness to execute exactly once, with its JUnit and worker/phase
evidence. The manifest is part of both runtime and aggregate source identities.
Missing, extra, duplicate or newly excluded witnesses refuse qualification.

Scheduled nightly runs, manual/release qualification and main fallback runs retain
the complete uncovered FAST selection for their profile, checked exactly against
the same independent marker inventory. `make test-fast` is unchanged. Integration
retains its existing uncovered selection. All covered NORMAL cases remain.
Partial retries preserve the event/profile/manifest through original producer
receipts; equivalent-tree main reuse rechecks the PR's actual approved selection,
without claiming that main reran nightly FAST.
The dashboard now has its own short serial job, retaining its explicit Streamlit
and installed entry-point imports and both regression files. Three small CI
contract probes in that job give early feedback directly related to this CI patch.
`make test-pr` remains available locally; CI no longer repeats its broad selection.
The explicit pedantic profile still executes every crash, recovery and concurrency
case previously included.
This deliberately drops a second uncovered execution of cases outside FAST and
integration: identical IDs do not imply identical timing or process-global state.
It is not a proof that the removed execution could never expose another defect.

The first failed test phase is written immediately to `first-failure.json` with
node ID, phase, UTC observation time and full failure representation. The cause is flushed immediately to the controller log, including setup/call/teardown failures; GitHub also gets an immediate error annotation. Recording happens in the controller, avoiding
worker races and inherited xdist environment confusion in nested pytest processes.
The normal JUnit, phase receipts, logs, always-run uploads and required `test` gate
remain. Jobs keep collecting full failure evidence (`fail-fast: false`).

## Conservative documentation scope

Only modifications to existing regular UTF-8 prose files `docs/testing.md` and
`docs/ci_validation.md` qualify. Additions, deletions, renames, symlinks, unknown
paths, empty comparisons and unreadable inputs require runtime validation.
Dependency, workflow, source-qualification, test, script and application changes
also require runtime validation. The router calls this mode `full`; the separate
profile still selects NORMAL by default or FULL/pedantic when explicitly requested.
The comparison uses the event's base commit and actual checked-out merge candidate.
Quality still runs. The required `test` check reports scoped validation and says
explicitly that runtime tests did not execute.

This initial allowlist is intentionally small. A docs-only PR does **not** produce
a complete scientific qualification: its main push therefore falls back to runtime
validation of the selected profile, normally NORMAL.
Broader documentation-descendant reuse is deferred rather than treating scoped
validation as scientific evidence.

## Post-merge evidence reuse

Main pushes may reuse one complete successful PR run only when all these facts
are established through the repository's read-only GitHub API and artifact bytes:

- A unique merged same-repository PR points to the actual main commit. It is a
  two-parent merge, with the tested head and base parents in the same order.
- The successful run is this repository's `ci.yaml` pull-request workflow, with
  the matching head, exact attempt, and all required job names and successful
  conclusions. The tested head commit must have exactly one associated PR through
  GitHub's commit API. GitHub may clear a run's PR list after merge; a populated
  conflicting run list is rejected. Cancelled/partial/skipped validation is rejected.
- The recorded PR candidate commit is verified through GitHub's Git commit API.
  Its entire tree, parents and explicit source/test/build/configuration Git objects
  equal main's. Commit SHA equality is **not** required: GitHub can create a new
  merge commit with the same tree and parents.
- The qualification archive matches GitHub's SHA-256 digest. Its seven runtime
  artifacts remain present, unexpired and bound to their recorded IDs and digests.
  GitHub-digest-verified file manifests bind installed identities, dependency versions, test phases,
  coverage, the independent FULL collection, and the tested wheel and sdist.
- All runtime installed identities agree before/after and across runners, match
  the tested candidate and frozen scientific dependency contract, and pass the
  complete phase/selection checks again. The aggregate coverage must be complete for the same requested profile.
- Evidence is at most seven days old. Discovery is bounded; ambiguous pagination,
  unavailable artifacts/API data, malformed or contradictory receipts fail closed.

A new main base requires evidence for the new equivalent merge candidate. Changed
source/configuration/dependencies cannot reuse older evidence. Squash/rebase
merges, direct pushes, fork provenance and unsupported merge topology execute
the requested profile instead of reusing evidence.
The merge commit is not rewritten as the tested installed-package reference: the
receipt retains the original tested SHA, tree, workflow run, attempt and hashes.
Historical scientific contracts and frozen replay semantics remain unchanged.

Without qualifying historical artifacts, a main run executes its requested
profile. A reuse run executes quality and explicit scope verification;
`test` reports the original PR evidence and that no runtime tests ran on main.
The required check name remains `test`; no protection setting is modified.

## Evidence and operational limits

Runtime uploads retain `ci-validation-LANE-SHA-RUN-ATTEMPT`. A sealed file manifest
adds exact membership and hashes, including raw coverage. The aggregate produces
`ci-qualification-SHA-RUN-ATTEMPT`, with `qualification.json` and combined coverage.
Scope artifacts retain the decision, tested candidate/run and qualification digest.
Read-only GitHub credentials are stripped on artifact storage redirects.

For unchanged-candidate failures, prefer GitHub's **Re-run failed jobs**. Successful
producer-job outputs preserve the original distribution and scope artifact names;
consumers must not substitute the retry's attempt number. No result or artifact is
renamed, overwritten or represented as a fresh execution.

Qt/OpenGL system packages are installed only in the desktop-capable test lanes
and static job. The serial Streamlit dashboard lane does not import the desktop
widgets and skips this unrelated installation. Its explicit `MPLBACKEND=Agg`
also prevents Matplotlib from choosing a Qt backend. The existing dashboard entrypoint,
installed-package tests and exact evidence checks remain required.
System installation has a five-minute step limit, bounded network and package-lock
waits, and no automatic retry. Failed index updates fail the step. Its streamed
`system-dependencies.log` is retained in the existing evidence artifact, including
on failure; a lost runner can still make logs unavailable. Setup failure is not a
test failure or a passing test result. Diagnose the failed step, then deliberately
rerun failed jobs only for an unchanged candidate when appropriate. Do not retry
the entire suite, weaken a test timeout, or bypass the aggregate qualification.

The aggregate resolves one original artifact per latest runtime execution, then
uses the standard download action with explicit IDs and its existing read-only
permission. GitHub changes inherited job IDs, attempt fields and sometimes runner
group metadata. Origins instead follow contiguous matching execution facts: name,
status/outcome, start/end times, steps and runner identity. Resolution examines at
most ten attempts; a complete rerun establishes new origins if that window is
exhausted. Missing, ambiguous, expired or changed evidence fails closed. A newer
failed execution never falls back to an older passing one.

Schema-2 qualification preserves each original lane attempt and authenticated job
origin. In addition to existing source/dependency/selection/seal checks, all lanes
must match tested wheel/sdist hashes, their build producer and interpreter/runner
image identity. The retained distributions must match those hashes. Exact profile
membership and raw line/branch/subprocess coverage reconstruction are unchanged.
Post-merge reuse reauthenticates these producer origins. Historical schema-1
qualifications retain their original same-attempt restriction.

PR194 provides the observed retention case: partial-rerun internal discovery saw
earlier artifacts, but the old workflow requested current-attempt names and failed.
After its complete third attempt, sampled older artifacts returned 404 both in
metadata and direct ZIP access. Therefore neither the existence of successful
jobs nor a remembered artifact ID establishes availability. A complete rerun can
make old bytes unavailable; this mechanism does not promise recovery of them.
Failed attempts remain visible in GitHub's run history. The integration CI owner
checks the final exact source and aggregate once; others use that receipt.

Nine runtime environments remain: six suite shards, FAST, serial dashboard and
integration. NORMAL uses one serial shard and five with three workers; FAST and
integration retain two. The serial shard activates the reviewed `isolated_files`
placement for real process/deadline witnesses. A retained three-worker failure
overlapped the four-role lifecycle with producer-death and checkpoint-crash cases
on a four-CPU runner; accepted Dataset, Training and Reevaluation were present,
but promotion had not completed. Isolation removes those competing pytest calls
without relaxing any deadline or claiming that contention alone caused the failure.
Four-worker
NORMAL trials repeatedly exposed the installed four-role lifecycle's real timing
boundary, so four workers remain an explicit comparison rather than the default.
There is no shared
mutable environment, G100 fixture cache or test-result cache. Queue capacity,
runner speed, unknown/changed test costs and inter-file ordering effects limit
realized savings. A normal authorized GitHub qualification must validate the hosted
path; focused checks and historical replay cannot establish a hosted speedup.

The existing protection rule requires `test` and currently has `strict: false`.
This candidate does not make an old green PR check enforce an up-to-date merge
candidate before merge. If main advances, the actual merged parents/tree must have
qualifying evidence or the main push executes its requested profile. Owners must still check the latest
integration candidate when pre-merge freshness is required.

## Installed environment preparation and bounded comparisons

Hosted runtime lanes use uv **0.11.29** through the existing Tox `install_command`
override. Local Tox and static checks retain pip. Both use the same shared candidate
wheel, CPU dependency constraints and exact scientific source verification. uv
receives runtime and build constraints explicitly, preserves pip's combined-index
resolution, compiles bytecode and copies independent files from its download cache.
No cached environment is accepted as evidence. The original pip path remains
available as the manual `installer=pip` comparison; unknown backends refuse.

Manual NORMAL dispatch accepts `covered_workers=2|3|4|[1,3,3,3,3,3]|[1,4,4,4,4,4]`
and `installer=pip|uv`;
these inputs are authenticated in the common candidate receipt. Changing either
requires fresh producers, never relabeling successful evidence. Dispatch retains
the complete uncovered FAST selection, so its total runtime is not directly
comparable to a PR's 37-case lane. Compare covered steps and preparation separately.

Covered commands also retain a diagnostic `runner-resources.json`: actual CPU/quota,
memory, kernel pressure and sampled descendant RSS/process/thread peaks. Sampling
is scoped to the command every two seconds; unavailable fields remain unknown.
RSS sums shared pages and is not physical memory accounting or a new resource limit.
The wrapper streams the original output and retains a failed command's exit status.

## Review performance using ordinary CI evidence

Measure run creation to final verdict and summed job start-to-completion seconds
(runner usage, not rounded billing minutes). Keep queue/setup/collection/coverage
costs distinct from pytest phase durations. Compare exact selected IDs and outcomes,
source/dependency identities and execution modes before claiming a speedup.

The retained December 26 baseline measured about 25 minutes for NORMAL and
40.5 minutes for an unsuccessful exhaustive run. Historical sharding simulations
are projections, not measured improvements or successful qualification. New fixture
costs and shared-build savings must be measured by the ordinary required PR run;
do not start a duplicate FULL or benchmark campaign solely for a timing claim.

For a focused orchestration check, use existing compatible tools and the explicit
maintenance node IDs relevant to the change. The optional existing
`scripts/validate_ci_latency.sh` remains available for a broader external check;
it installs nothing and no longer requires Tox merely to parse pytest arguments.
The December 8 migration commands, old tool pins and machine-specific setup advice
are retained in Git history, not active installation instructions.

## Build reuse and cost drift

The quality job runs independently of scope: both must succeed before runtime
validation and at the final gate. This overlaps routing with tooling/style checks
and the single candidate build, without changing artifact provenance. Quality
also builds on scoped/reuse runs; that small cost is explicit, rather than adding
another scheduling job. It builds one wheel
and sdist for runtime validation. Each runtime downloads that candidate/run's
successful producer artifact, including its original attempt, and installs its
wheel through Tox's `--installpkg --notest` path.
Candidate source and dependency checks still run before and after tests. The
reference and covered execution call the same installed reporter directly with
Tox's test arguments; they do not rebuild or reinstall the application. Standalone
local Tox build behavior is unchanged. The full-0 artifact retains the tested wheel
and sdist for existing qualification/release consumers; strict metadata checks remain.

The committed schema-2 duration plan has separate `normal` and `pedantic` costs.
Its provenance identifies retained runs and artifact digests; the failed early native
case uses its prior successful cost, explicitly as scheduling data only. Unknown
units remain selected. Every metrics file records their identities and observed
phase-cost share in `duration_drift`, including null when no cost was measured.
`python -m scripts.ci_latency EVIDENCE --runs RUN_IDS --output REPORT` compares
observed verdict/runner seconds with fixed-cost 4/6/8-shard replays. `--write-plan`
requires successful complete evidence for both profiles by default. To refresh only
NORMAL, add `--write-plan .github/ci-test-durations.json --profile normal` and supply
only successful complete NORMAL runs. This preserves the committed pedantic costs,
their provenance and the reviewed split cases; mixed-profile receipts are rejected.
The NORMAL costs use median observations from retained runs `52013438265`,
`52072241776` and `52085358596`, with exact candidate and artifact identities in
the plan. Pedantic costs and reviewed split cases are unchanged. Placement changes
neither selected tests nor the six-shard coverage and installed-source checks.
On held-out PR194, this plan reduces maximum replayed worker work from 777.15s
to 654.78s, preserving all 6,058 IDs and fixture groups. That 122.37s projection
omits runner/setup variation; it is not measured hosted latency or runner savings.
A replay fitted to its own training run is an in-sample estimate. Review drift using ordinary
required runs; do not launch a separate benchmark campaign merely to refresh costs.
Six shards are the first candidate; eight is a later measured latency/cost decision.

Coverage aggregation authenticates every shard and validates all source paths
before reconstructing reports in at most two fresh Python interpreters. These
workers use the same installed coverage version and configuration as the caller;
any failed reconstruction fails the aggregate. Exact raw arc union, complete-source
membership, exclusions and totals remain checked in the coordinator. The serial
verification path remains available for focused tooling tests and comparisons.
The workflow generates the final combined JSON once, directly from validated raw
union data and the complete allowed source set. It does not generate a disposable
preliminary JSON and immediately reconstruct it. Supplied receipts still require
full independent reconstruction; fresh generation is an explicit API mode, never
a fallback for missing evidence. Six shard reconstructions and the independent
empty-source statement/branch universe remain.

The reference shard retains timestamped pip logs for Tox preparation alongside
sealed evidence. This separates dependency preparation from package installation
without retaining the same large diagnostic log in every lane. A restored pip cache is not
an installed environment and does not prove that these costs disappeared.

## Risk selection stays observational

The existing `scripts.ci_validation shadow` command classifies changed paths as
prose, isolated non-scientific, local algorithm, shared science/persistence,
dependency/build/runtime, release or unknown. Only two audited literal component
maps propose narrower test sets initially. Missing test modules, unknown changes,
renames/additions/deletions and shared contracts conservatively propose the entire
reference. This is intentionally a small reviewed map, not an inferred dependency
framework. The independent reference and broad results supply exact IDs, detected
failures, omitted failures and observed phase costs. Incomplete comparison stays
explicit; NORMAL results cannot establish execution of excluded pedantic tests.

The aggregate runs even after a failed test job so the advisory comparison can
inspect retained failures. Missing evidence is reported, not treated as zero cost.
The ordinary qualification still rejects failed or missing work. Shadow failure
cannot authorize skipping anything or change the final required `test` check.
Impact-based reductions of covered selection and coverage/branch-protection changes
require explicit review after comparison evidence; none is enabled by the shadow
implementation. The approved literal uncovered PR witnesses above are independent
of risk selection.
