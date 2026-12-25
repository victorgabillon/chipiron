# CI validation scope and evidence

Local development uses focused regression tests and relevant static/scientific
checks. Normal push/PR/scheduled CI validates the exact candidate minus reviewed
pedantic cases over 60 seconds. Complete FULL qualification is available through
manual dispatch with `pedantic=true`. Existing release validation stays complete.
No local FULL is required merely to repeat a forthcoming normal PR run.
Routine installed local qualification uses NORMAL plus explicitly justified
expensive cases, with all static, packaging, provenance, installed-source and
ordinary coverage checks retained. See [the local policy](testing.md#routine-installed-qualification).

## Explicit normal and pedantic profiles

The reviewed individual-case list is `.github/ci-pedantic-tests.json`; its source
identity is authenticated with all other CI inputs. The metrics plugin marks
these cases before marker selection and excludes pedantic cases before normal
sharding. FAST, dashboard and integration respect the same profile. No assertions
or tests are deleted. No shard cost or placement algorithm is changed.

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

## Four validation shards and early feedback

Hosted `tox -e py314` retains the original exclusions, coverage, two xdist workers,
`--dist=loadfile`, timeouts and thread limits. Local invocations can explicitly set
`CHIPIRON_TEST_WORKERS`, as described in [local validation parallelism](testing.md#local-validation-parallelism).
The hosted aggregate still requires exactly two workers per distributed lane and
zero for dashboard; a local override cannot weaken that check. The metrics plugin
partitions the **already filtered** collection using reviewed median phase durations
in `.github/ci-test-durations.json`. Costs place units longest-first across eight
virtual worker slots (two per runner); lexical and slot ties are deterministic.
Unknown files cost one second per collected case. Shard-placement costs never select, skip or recreate tests. The separate pedantic
classification controls the explicitly requested profile. The duration plan is part of the authenticated source inputs.

Files remain intact except the two G100 publication-order parameters, each of which
already creates its own real G1–G100 history under its own `tmp_path`. Each shard
starts its expensive files first, preserving the original order within each file.
`--no-loadscope-reorder` prevents xdist 3.8 from replacing that order with test-count
order. The independent unsharded reference retains the original collection order;
the verifier recomputes placement and execution order from that reference.

`full-0` first collects the original unsharded selection independently. All four
jobs retain their complete pre-partition collections, selected/deselected IDs,
worker agreement and setup/call/teardown outcomes. `full-evidence` rejects missing,
extra or repeated test identities and incomplete phases. Parameterizations and
setup skips retain the existing reporter's semantics. This proves selection
against the current candidate, without freezing a historical test count.

Each shard retains original line/branch/subprocess coverage and its raw database.
The aggregate installs the tested wheel at the original environment path and
combines the four databases. It checks identical source and statement/branch
universes, exclusions, and the exact union of executed lines and branches. Coverage is complete only for its declared profile; normal coverage is not FULL. Every runtime lane preserves its original
before/after installed scientific verification, origin check and `pip check`.
Every runtime shard also retains strict distribution checks.

FAST and integration retain their base selections and uncovered execution, with
pedantic cases excluded in normal runs.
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
node ID, phase, UTC observation time and full failure representation; GitHub also
gets an immediate error annotation. Recording happens in the controller, avoiding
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

Seven runtime environments remain: four suite shards, FAST, serial dashboard and
integration. Suite shards, FAST and integration retain two workers. There is no shared
mutable environment, G100 fixture cache or test-result cache. Queue capacity,
runner speed, unknown/changed test costs and inter-file ordering effects limit
realized savings. A normal authorized GitHub qualification must validate the hosted
path; focused checks and historical replay cannot establish a hosted speedup.

The existing protection rule requires `test` and currently has `strict: false`.
This candidate does not make an old green PR check enforce an up-to-date merge
candidate before merge. If main advances, the actual merged parents/tree must have
qualifying evidence or the main push executes its requested profile. Owners must still check the latest
integration candidate when pre-merge freshness is required.

## December 8, 2026 latency candidate

This branch starts at main `c180a2cc0527452cfb4a3875de820d322fa61397`, independently
of PRs #158 and #159. Application sources, scientific dependencies, marker selection,
G100 assertions and coverage configuration are unchanged. Only CI orchestration,
its tests, duration evidence and this documentation change.

All 21 downloaded runtime ZIPs matched their GitHub SHA-256 digests (45,437,350
compressed bytes in total). Completed receipts were analyzed, not re-executed:

| Historical run | FULL IDs | PR IDs, all in FULL | Observed verdict | Remove PR only, simulated | Balanced candidate, simulated | Runner minutes observed → simulated |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [main, 47813000825](https://github.com/victorgabillon/chipiron/actions/runs/47813000825) | 4,989 | 4,765 | 60.52 min | 30.35 min | 21.90 min | 161.38 → 96.45 |
| [#158, 47885107056](https://github.com/victorgabillon/chipiron/actions/runs/47885107056) | 5,000 | 4,776 | 61.55 min | 34.22 min | 21.03 min | 158.33 → 94.67 |
| [#159, 48008796433](https://github.com/victorgabillon/chipiron/actions/runs/48008796433) | 5,015 | 4,791 | 52.32 min | 39.33 min | 22.12 min | 155.38 → 104.25 |

Times run from GitHub run creation to completion of required `test`, including
observed queue/setup and aggregate overhead. They do not measure push-to-run latency.
Runner minutes sum actual job intervals, not billed rounding. The main row is the
comparison on this patch's unchanged application tree
`b77312c118aca246291f5a5ab6976e964c1921e6`; other rows replay their own application
trees without claiming they are the same tree. No patched GitHub run has executed.

Quality already finishes in 0.33–0.95 minutes. The first completed installed test
job currently arrives in 4.40–5.38 minutes, and FAST in 9.42–11.23 minutes. The new
dashboard job is projected at 3.02–4.00 minutes, before the small added CI probes
(their new execution cost is not measured). This gives early installed-package,
dashboard and CI-patch feedback. It does not implement a general mapping from
arbitrary application changes to affected tests; the five-minute target for those
changes still requires measurement and, if useful, a separate focused selector.

FULL retains coverage, two workers and loadfile grouping; PR and FAST used the same
installed environment with coverage disabled. FAST selected 1,075/1,086 IDs and
integration 29 IDs, all included in these FULL references. Integration nevertheless
keeps its explicit chess/scientific invocation. Dashboard's 22 IDs also overlap
FULL, but its explicit imports and serial uncovered execution remain distinct.
On failed run [47923202101](https://github.com/victorgabillon/chipiron/actions/runs/47923202101),
FULL-2 and PR reported the same three failures (admission closure and both current
admission-gate refusal cases). Earlier failed run
[47883140486](https://github.com/victorgabillon/chipiron/actions/runs/47883140486)
also failed FAST. These observations support removing repetition; they cannot
establish that every possible uncovered/order-dependent failure is redundant.

The simulation models xdist 3.8's actual file queue and refill threshold, retaining
each observed runner's baseline residual (setup, collection, coverage, IPC, uploads)
and the aggregate tail. Phase costs and runner start times are assumed unchanged.
The plan uses medians of these same three runs: these are in-sample estimates, not
an independent prediction or benchmark. A two-run exploratory plan without the
new progressive-default file underestimated #159 significantly. Unknown files and
future cost changes remain a risk; update costs explicitly from completed evidence.
The verifier still requires every newly collected case regardless of its cost.

For #159, G100's two cases consumed 824.42 and 820.43 phase-seconds. Independent
parallel execution has a fixed-cost lower bound of 824.42 seconds versus 1,644.86
serial seconds. The candidate runs each authentic history independently. Common
G100 preparation was not timed separately; its theoretical saved worker time is
at most 820.43 seconds, not a measured saving. Sharing it would require proving
copy isolation of durable paths, ownership/session state, locks and candidate/Adam
state, then preserving both publication orders. It is deferred from this patch.

### Reproduce the analysis without network or test execution

The evidence directory contains raw ZIPs, artifact metadata, extracted JSON/JUnit,
five completed run/job metadata sets, four failure logs and `comparison.json`.
Keep it alongside the review worktree; it is not an environment or a scientific run.

```bash
cd /home/pompote/oldata/victor/chipiron-ci-latency-20261208
/home/pompote/oldata/victor/python314-chipiron-20261028/venv/bin/python \
  -m scripts.ci_latency /home/pompote/oldata/victor/ci-evidence/latency-20261208 \
  --runs 47813000825 47885107056 48008796433 \
  --output /home/pompote/oldata/victor/ci-evidence/latency-20261208/comparison-replayed.json \
  --write-plan /home/pompote/oldata/victor/ci-evidence/latency-20261208/plan-replayed.json
cmp .github/ci-test-durations.json \
  /home/pompote/oldata/victor/ci-evidence/latency-20261208/plan-replayed.json
```

### Owner validation gate

Completed during implementation: source/workflow inspection, ZIP digest checks,
historical receipt/phase/selection analysis, deterministic replay, exact regeneration
of the checked-in plan, Python/YAML/JSON/shell syntax checks and `git diff --check`.
No pytest, lint suite, package build, experiment or patched GitHub qualification
was executed. Formatting used an existing local Ruff installation.

The following December 8 preparation record is historical; inspect and reuse
existing tools before considering any setup. By December 24, the separate local
Tox 4.67.16 installation below is available. Do not repeat its download or installation.
Run the existing focused script from the current clean, committed policy checkout,
with that tool directory on `PYTHONPATH`; it installs nothing. Required hosted CI
remains separate. No additional local scientific FULL is required for this CI change.

The original preparation used Python 3.14.10 and Tox 4.67.16. The
script installs nothing, disables package downloads, avoids writing to that
environment and stores each log/exit code, installed versions, source commit/tree
and JUnit in a fresh `focused.*` directory outside the checkout:

The named local environment currently needs the separate Tox setup below; this
command alone stops at preflight until a compatible Tox is supplied.

```bash
cd /home/pompote/oldata/victor/chipiron-ci-latency-20261208
CI_PYTHON=/home/pompote/oldata/victor/python314-chipiron-20261028/venv/bin/python \
CI_REPORT_ROOT=/home/pompote/oldata/victor/ci-evidence/latency-20261208 \
  bash scripts/validate_ci_latency.sh
```

This local environment has pytest 9.2.0, xdist 3.8.0, coverage 7.17.0, pytest-cov
7.1.0 and PyYAML 6.0.3. Its Tox 4.67.4 is too old: even `tox c` attempts provisioning
when the project requires 4.67.16. The preflight now rejects it, and the subprocess
uses `--no-provision`, retaining stdout/stderr on failure. It keeps the runner's
Tox executable: hosted Tox lives outside the installed application environment.
Ruff 0.17.3 is permitted for focused feedback only; hosted qualification retains
Ruff 0.17.6. A missing/incompatible dependency stops the script; do not install or
upgrade the scientific environment to work around it.

The completed owner run `focused.VGY9VJ` at commit `2836b7d6` passed formatting,
lint and 89 tests. The remaining test stopped during Tox configuration, before
executing its four-shard comparison. Offline settings prevented its attempted
Tox upgrade. This is partial validation, not a successful focused suite.

No Tox 4.67.16 wheel or installation was found in the inspected local environments,
pip/uv caches or wheelhouse. The smallest proposed setup is that wheel alone
(estimated 0.25 MB from the cached 4.67.4 wheel; allow 1 MB pending actual metadata).
Downloading it requires owner authorization. These commands are preparation only:

```bash
# Only after authorization; downloads Tox alone, without dependency resolution.
(
set -eu
CI_TOOL_ROOT=/home/pompote/oldata/victor/ci-tools/tox-4.67.16
CI_PYTHON=/home/pompote/oldata/victor/python314-chipiron-20261028/venv/bin/python
mkdir -p "$CI_TOOL_ROOT/wheels"
trap 'status=$?; printf "%s\n" "$status" > "$CI_TOOL_ROOT/download.exit-code.txt"' EXIT
"$CI_PYTHON" -m pip --isolated download --no-deps --only-binary=:all: \
  --index-url https://pypi.org/simple --retries 0 --disable-pip-version-check \
  --dest "$CI_TOOL_ROOT/wheels" 'tox==4.67.16' > "$CI_TOOL_ROOT/download.log" 2>&1
sha256sum "$CI_TOOL_ROOT/wheels/tox-4.67.16-py3-none-any.whl" > "$CI_TOOL_ROOT/wheel.sha256"
)
```

Once that exact wheel is available, this separate offline step adds only Tox to
a new tool directory. It reuses dependencies from the existing Python environment;
the validation preflight checks Tox's declared requirements and records its path.
Stop if additional dependencies are missing; do not resolve/download them implicitly.

```bash
# Run only after the download above succeeds; preserve any existing tool directory.
(
set -eu
CI_TOOL_ROOT=/home/pompote/oldata/victor/ci-tools/tox-4.67.16
CI_PYTHON=/home/pompote/oldata/victor/python314-chipiron-20261028/venv/bin/python
test ! -e "$CI_TOOL_ROOT/site-packages"
trap 'status=$?; printf "%s\n" "$status" > "$CI_TOOL_ROOT/setup-and-validation.exit-code.txt"' EXIT
sha256sum --check "$CI_TOOL_ROOT/wheel.sha256"
"$CI_PYTHON" -m pip --isolated install --no-index --no-deps --no-compile \
  --target "$CI_TOOL_ROOT/site-packages" \
  "$CI_TOOL_ROOT/wheels/tox-4.67.16-py3-none-any.whl" \
  > "$CI_TOOL_ROOT/install.log" 2>&1
PYTHONPATH="$CI_TOOL_ROOT/site-packages" CI_PYTHON="$CI_PYTHON" \
CI_REPORT_ROOT=/home/pompote/oldata/victor/ci-evidence/latency-20261208 \
  bash /home/pompote/oldata/victor/chipiron-ci-latency-20261208/scripts/validate_ci_latency.sh
)
```

One existing application-level capture regression is excluded from this focused
dependency-only command and remains mandatory in installed NORMAL/FULL.

After the owner authorizes publishing the branch, use one normal PR qualification
on the final integrated candidate. Do not launch an additional workflow merely to
repeat the same tree. Require all current jobs, exact declared-profile union/phase agreement,
aggregated raw coverage, installed wheel/dependency provenance and final `test`.
Inspect the first-failure artifact if it fails; send completed evidence rather than
polling or streaming the run. Check the duration plan and dashboard job are bound
in qualification evidence and preserved by same-tree post-merge reuse.

After that run completes, capture its times once (these metadata requests are small):

```bash
CI_RUN_ID=REPLACE_WITH_COMPLETED_RUN_ID
CI_RESULT_DIR=$(mktemp -d /home/pompote/oldata/victor/ci-evidence/latency-20261208/github.XXXXXX)
gh api "repos/victorgabillon/chipiron/actions/runs/$CI_RUN_ID" > "$CI_RESULT_DIR/run.json"
gh api "repos/victorgabillon/chipiron/actions/runs/$CI_RUN_ID/jobs?per_page=100" > "$CI_RESULT_DIR/jobs.json"
gh run download "$CI_RUN_ID" --repo victorgabillon/chipiron \
  --pattern 'ci-qualification-*' --dir "$CI_RESULT_DIR/qualification"
```

The aggregate artifact was about 3.4 MB in the baseline runs. Before calling the
result a same-application comparison, compare its `source.git_objects` entries for
`src/chipiron`, dependency contracts, constraints and `pyproject.toml` to the chosen
baseline. If integration changes those inputs, report that limitation or obtain
an authorized baseline on the same inputs; do not silently compare different
scientific candidates. Review measured first feedback, verdict and runner minutes
against the initial five-minute and 20–25-minute targets before deciding on shared
G100 preparation or a broader affected-test selector.

### Subsequent toolchain maintenance boundary

The preparation records above retain their historical versions and receipts.
The subsequent toolchain candidate requires Ruff 0.17.8 and Tox 4.71.1 for new
focused checks; it does not reuse the older Tox overlay as equivalent evidence.
Hosted pins, project constraints, Tox requirements and focused preflight must
remain aligned. Preserve frozen scientific environments and the exact identities
of completed qualifications; only new candidates use the new declared toolchain.
Use existing compatible local caches when available, otherwise prefer authorized
hosted validation; no automatic local download or environment recreation.
