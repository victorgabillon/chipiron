# Scientific validation without repeating the full suite during development

Use Python 3.14 and the published foundational releases pinned in `pyproject.toml`.
Validate installed wheel origins and exact package bytes; a version string alone
does not establish a scientific implementation identity.

The current dependency pins in `pyproject.toml` govern new builds, including
`algorhino-anemone==0.9.0`. Preserve historical scientific environments and their
recorded identities; updating a dependency pin does not authorize checkpoint migration.

Historical Anemone 0.4.1 release evidence: its official wheel has
SHA-256 `2d8b3e984a2ba3a5f663ee5ce91f9dc9c240d5cb86011b169c63405311482185`;
the sdist has SHA-256
`9ecedfcaa8313e7d8f98e6778bdd2560a5aa89ba985e939d2898d187a9f34f3a`.
The release source is `96bf212444caed10aa2b025605786197c6089064`.
Candidate CI verifies the exact installed package membership and file hashes.
Scientific publication records the new dependency identity and retains the
existing exact producer, evaluator, configuration and API identity checks.
Old or mixed producers remain rejected; this is not a checkpoint migration.
Keep historical 0.4.0 experiments with their original software environments.
The propagation correction does not automatically repair stale checkpoints, and
corrected priorities can change future trajectories. It changes neither target
mathematics nor checkpoint schemas and does not enable progressive activation.

```bash
make test-fast                 # representative science and real recovery, no coverage
make test-pr                   # broader regression set, no coverage
make test-normal               # ordinary cases, excluding pedantic, with coverage
make test-pedantic             # complete FULL selection, with coverage
```

Set `PYTHON=/path/to/venv/bin/python` when needed. These commands use the existing
test-identity reporter and `--dist=loadfile`. `CHIPIRON_TEST_WORKERS` configures the
explicit local process count in both Make and Tox. Its portable compatibility
default remains two; select the measured local recommendation explicitly. Hosted NORMAL
uses one serial isolation shard and five shards with three workers each; hosted
pedantic keeps two workers per shard.
Local worker counts are independent.
Bare `make` now selects FAST. Use `make requirements` or `make init` explicitly
for environment setup; those existing targets are unchanged.
The hosted ordinary PR lane uses 37 reviewed uncovered witnesses; this local
FAST command and the nightly uncovered selection remain complete for their
profile. All covered NORMAL tests remain required. See
[CI selection](ci_validation.md#six-validation-shards-and-early-feedback).

They do not start production pipeline workers. `TEST_COMMON` can override pytest
concurrency; use `TEST_COMMON='-n 0 --strict-markers'` for serial experiments.
`TEST_ARGS` passes ordinary pytest arguments, including explicit files and node IDs.

## Everyday focused development

Start with the caller and one regression that distinguishes the intended behavior.
Use an existing compatible environment; these commands do not install packages:

```bash
make test-focused TEST_ARGS=tests/path/test_component.py::test_regression
# Equivalent explicit invocation:
/path/to/existing/env/bin/python -m pytest \
  tests/path/test_component.py::test_regression -q -x --no-cov
```

This uses the normal development dependencies, including pytest-cov, and runs
serially. Unlike the named Make profiles, plain pytest adds no marker exclusion
to the explicit node; check the case's resource requirements before running it.
`test-focused` also runs serially without a marker filter and refuses empty
`TEST_ARGS`, preventing an accidental complete run. It is local feedback, not
installed qualification or automatic impact selection.
Run affected-path pinned Ruff lint/format, then
broaden to the affected component when its risk warrants it. FAST remains a
representative integration selection, not a promise of sub-30-second feedback.
No separate plan, audit packet or owner relay is required for a routine fix.
Scientific execution, installed qualification and publication retain their own
scope and source requirements.

Before pushing documentation, diagram, navigation or Sphinx configuration changes,
build the complete documentation locally using an existing compatible environment.
Record its tool versions against the pins in `docs/requirements.txt`:

```bash
/path/to/existing/docs-env/bin/python -m sphinx \
  -E -W --keep-going -b html -c docs . /path/to/task-output/docs-html
```

This is the hosted strict HTML check with a fresh document environment (`-E`);
warnings remain errors. Inspect the affected rendered page and diagram as well.
Use the existing static SVG convention for diagrams: the configured extensions do
not render Mermaid fences. Do not suppress an unknown-lexer warning. If local
tools differ from the pins, report that gap; local feedback does not replace
the exact pinned hosted check. Reuse an unchanged successful build;
this documentation check does not require rerunning scientific tests.

Use pytest's existing controls within the same explicit file or node scope:

- `--collect-only -q --no-cov` checks which cases would run without executing them.
- `--lf --lfnf=none` reruns cached failures; an empty selection means no recorded
  failures, not a passing regression check. Keep pytest's local cache enabled.
- `--ff -x` runs cached failures first, then the rest of the selected cases.
- `--durations=10` identifies expensive setup, call and teardown phases in the
  focused run before changing fixtures or adding workers.

Failure caches only prioritize local feedback. They do not prove that changed
code passed, and never replace the exact regression selection or CI evidence.
Keep small contracts beside their component; use shared preparation only when
its inputs are identical and every mutable trial remains independent. Retain the
real end-to-end witness for behavior that crosses processes or package boundaries.

Before pushing changes to a consumer discovered by `scripts/capability_inventory.py`
or to `specs/capabilities.json`, also run the inexpensive
`make test-capabilities PYTHON=/path/to/existing/env/bin/python` selection in the
compatible existing environment. Review the affected Python/Rust support decision
and success/refusal evidence before changing a fingerprint; never regenerate it
merely to make the gate pass. Existing paired and installed checks remain required.

For a material optimization, retain output and refusal checks plus a deterministic
bound through its production consumer. A small operation-count fixture should catch
repeated parsing, replay, validation or traversal even if the scientific output is
unchanged. Demonstrate detection using a test-only bypass or previous implementation;
never merge the deliberate production regression. Use events/barriers for concurrency,
not machine-dependent speed thresholds. The runtime map's
[computational contracts](architecture/morpion_bootstrap_runtime_map.md#computational-contracts-and-their-consumers)
link the existing guards. They run in existing selections; measurements of cold cost,
amortization, peak resources and useful throughput remain separate qualification.

Activation crash tests share only earned, immutable preparation within one worker;
every crash uses a private copy and its original real child/recovery sequence.
Changing a preparation helper requires its isolation test and representative crash
boundaries. EMA numerical tests authenticate an unchanged committed origin map
once per generation; every arithmetic and recovery assertion remains.
EMA refusal cases similarly copy one real accepted model and pending packet,
then restore a fresh runner for each mutation. Their undamaged control must still
save successfully. The receipt fsync matrix copies one pristine synthetic baseline
before each transaction, retaining every fault position and cold recovery; this
tests fsync exceptions, not power-loss durability of the copied preparation.

Prediction-origin membership and refusal cases reuse real closed non-continuous
preparation within each worker. Every mutation receives separate bytes and inodes;
production-reader controls verify the copied state and isolation after corruption.
Fresh genesis/checkpoint-format, native writes, commit and cold-reader witnesses
remain. This preparation is not suitable for managed parents with absolute-root
enrollment. Run the affected refusal or write case for a short local loop; the
whole repeated-fixture matrix belongs in the relevant integration selection.

Managed transition/fork parents are different: enrollment authenticates their
absolute workspace roots. Those tests share only closed parents at their original
paths and give each mutation, descendant and interrupted destination its own
workspace. Corruption and parent-resume cases still prepare private parents.
Keep the installed-origin guards and the real fork, continuation, lock, death and
reaping assertions when changing this preparation. Source-only runs cannot qualify
these installed witnesses.
Hosted NORMAL keeps each transition parent mode and its two descendants on one
shard. Only refusal/race cases that already earn completely private parents or
activation runs are split independently. This changes placement without copying
managed enrollments or repeating shared preparation; pedantic placement is retained.
Pending-patch, activation and staging fork refusals exercise the existing settlement
validator on independent copies of one earned parent. An undamaged copy must pass
first; exact refusal messages and byte/inode isolation remain checked. These copies
are never treated as relocated managed enrollments. The claim refusal retains the
full planner and witnesses its delegation to the same settlement validator.

The managed queued-default lifecycle uses one deterministic materialized rollout
per opening, keeping real terminal evidence, all nine candidates, promotion, EMA,
queue acceptance and independent cold reads before and after resume. Full-width
default/full/EMA qualification variants remain. Cold observations build the complete
payload from their already restored native runner; observations that only compare
origins and terminals omit unused payload serialization. The tiny observer contract
compares the complete payload with an independent native restore.

The four-role live fixture retains startup/service failures as the primary error.
It stops and boundedly reaps every owned role even if an earlier cleanup fails,
then closes the graph owner, worker status and logs. Failure notes include bounded
stderr tails and requested child stacks, distinguishing import/enrollment failures
from scientific assertions. A cleanup failure never qualifies the test; absent
diagnostics or a final process snapshot cannot prove the original delay's cause.

Nine-candidate transition fixtures retain both accepted descendant rounds, every
independent Adam history and both fork-patch orders. Dataset/Training admission tests
use one-second local ownership allowances and retain real dispatcher timeout/retry
boundaries. Training
acceptance observes an actual failed flock before holding beyond that allowance;
its authenticated original job deadline and immutable result bytes remain checked.

## Local validation parallelism

Use the fastest safe worker count supported by retained timings for the actual
machine and workload. Share CPU, memory and disk resources with scientific work;
inspect affinity and ancestor cgroup limits rather than using logical CPU count
alone. Tiny focused tests may be faster serially. Run independent read-only checks
concurrently on stable source, within the shared quick-check budget.

On the measured 12-physical-core / 24-logical-CPU machine, use eight workers with
`loadfile` when the resource window permits. An identical covered 117-case sample
measured 179.269 seconds at two workers and 93.547 seconds at eight (1.916×), with
about 5.435 GiB sampled process-tree RSS at eight. The subsequent installed actor
NORMAL completed 5,705 passes and four declared skips in 26m51s using all eight
workers; its complete NORMAL + five targets + Coral acceptance attempt took 41m45s.
These are distinct measurements, not a matched full-suite before/after speedup.

Use the existing compatible environment:

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
  make test-normal PYTHON=/path/to/existing/env/bin/python \
  CHIPIRON_TEST_WORKERS=8 TEST_ARGS='--ci-torch-threads=1'
```

Scope numerical thread settings to the test command; never change a scientific
runtime's settings. `--ci-torch-threads=1` uses the existing native Torch helper
to cap intra/inter-op pools before test model work. It is opt-in and does not change
hosted or scientific defaults. Tests that explicitly exercise other thread settings
retain their own scope. Test subprocesses still require their existing explicit
runtime controls. Tox's count override is `CHIPIRON_TEST_WORKERS=8 python -m tox
-e py314`; its setup/build/install stages remain owner-run and require the existing
offline environment policy. A worker override alone is not a resource plan or a
qualification. Use the established installed driver to retain all thread, source,
dependency, packaging and coverage checks; do not rebuild merely to tune workers.

The existing metrics plugin records an `execution_plan` containing the resolved
explicit worker count and scheduler, optional test Torch cap, and each phase's
worker ID. It refuses auto/negative worker counts and incomplete worker evidence.
Local qualification drivers must declare their count once in their approved run
manifest, pass it to pytest `-n`, and verify with the **same declared value**:

```python
from scripts.ci_validation import check_local_execution

check_local_execution(
    metrics,
    independent_reference,
    workers_expected=plan["workers"],
    distribution="loadfile",
)
```

The reference collects the identical exact selection/profile with the same thread
plan. The verifier retains independent collection, complete phases, per-worker
agreement, explicit counts and phase worker identities. Never derive the expected
count from observed worker collections. Existing legacy receipts remain reviewable;
the new local check requires the explicit plan in new evidence. Existing installed
identity, expected-skip, JUnit and raw line/branch/subprocess coverage acceptance
remain required by the qualification driver.

Do not repeat a completed comparison solely for integration. On another machine
or materially different workload, compare identical covered NORMAL node IDs at 2/4/6/8
workers using `loadfile`, unchanged dependencies and scoped numerical threads.
Require enough independent files for eight workers. Capture wall/CPU time,
process-tree peak memory, I/O pressure, outcomes, actual distribution and raw
coverage. A fixed sample is not NORMAL qualification; its speedup cannot establish
an end-to-end 2x improvement. Preserve all tests and classification during this
comparison. Treat timeouts and unexplained coverage loss as inconclusive.

Investigate per-case `--dist=load` separately for independent native D/EMA targets;
do not apply it to the whole suite without fixture/isolation evidence. Keep real
restoration, recovery, authentication and exactly-once assertions. Never modify
an active qualification or sealed source to adopt a faster configuration.

## Selection contract

| Level | Marker expression (plus normal exclusions) | Purpose |
| --- | --- | --- |
| FAST | `fast`, normal profile | Explicit representative tests; includes real subprocess deaths before and after commit. |
| PR | `not exhaustive`, normal profile | FAST plus the ordinary regression suite, representative fault boundaries and concurrency tests. |
| Normal | Existing exclusions plus removal of `pedantic` | All ordinary regression cases, including shorter exhaustive cases. |
| FULL / pedantic | No pedantic filtering | All existing cases, including complete scale, process-death and fsync matrices. |

The normal exclusions remain `not integration and not external_data`. Markers
change selection only; they do not skip or alter assertions. Unclassified new tests
enter normal and FULL automatically. Reviewed cases over 60 seconds receive the
`pedantic` marker and leave normal CI. Add `fast` deliberately when a test strengthens
the small scientific suite. Do not combine `fast` and `exhaustive` on one case.
Large matrices use parameter-level markers so their representative cases can stay
in PR or FAST. No automatic dependency inference or result cache is involved.

FAST checks actual direct/tree/effective certainty, the move-34 FORCED(35) /
ESTIMATE(42) state, all nine legacy Dataset policies on small inputs, five admitted
confidence-v2 policies and four gates, canonical references, DAG model scoring,
both committed checkpoint loaders, selector/search/rollout RNG continuation,
Growth commit/retry, Dataset and Training acceptance, exact patch deduplication,
and real deaths on both sides of current acceptance boundaries.

## Routine installed qualification

NORMAL is the routine installed qualification: the complete standard selection
minus the exact reviewed pedantic manifest, plus explicitly selected expensive
cases relevant to the change. Keep all static, packaging, installed-source,
dependency, provenance, smoke and preservation checks. Keep ordinary integration
and recovery acceptance, line/branch/subprocess coverage and its existing source
and union verification. Do not silently lower coverage requirements. Report the
actual NORMAL coverage; it is not complete FULL coverage.

The Make targets above execute only the test stage. Local qualification must use
the same metrics plugin and reviewed manifest as GitHub, with an independent
complete reference collection and `scripts/ci_validation.py::pedantic_reference_ids`.
Run targeted pedantic node IDs through that plugin with `--ci-profile=pedantic`;
record their separate evidence as **NORMAL + targeted**, with
`full_qualification=false`. New unclassified tests remain in NORMAL, even when
their first observed duration exceeds one minute.

Do not repeat ordinary tests in a second local integration invocation when a
completed receipt proves equivalent source, installed dependencies, runtime
configuration, exact node IDs and passing complete phases. Record the credited
IDs and receipt identity. Execute any distinct acceptance cases, including
dependency compatibility and any explicitly required different-runtime or
uninstrumented check. Skipped or incomplete evidence cannot provide credit.
This local deduplication does not remove independent hosted CI lanes.

Reserve exhaustive FULL for releases and justified integration boundaries, such
as changed shared recovery/publication protocols or unresolved cross-component
scientific risk. State the reason before scheduling it. Selection-only CI changes
need focused maintenance validation and required CI, not an additional local
scientific FULL. Reuse valid completed stages and continue failed qualifications
without restarting passed stages. Never change a qualification already running.

## Affected-component validation is additional to PR

PR is a broad development selection, not permission to omit a changed component's
expensive cases. Run that component's tests **without** `not exhaustive`:

```bash
# Dataset readers, confidence, exact JSONL and publication/recovery
make test-full TEST_ARGS='tests/environments/test_morpion_streaming_dataset.py tests/environments/test_morpion_dataset_target_confidence.py tests/environments/test_morpion_scientific_training_reader.py tests/environments/test_morpion_fenced_dataset*.py'

# Atomic proposals, receipts, score identity and real producer/consumer deaths
make test-full TEST_ARGS='tests/environments/test_morpion_atomic_reevaluation*.py tests/environments/test_morpion_checkpoint_patch_receipts.py tests/environments/test_morpion_numeric_policy.py'

# Committed evaluator, checkpoints, continuation and certainty
make test-full TEST_ARGS='tests/environments/test_morpion_committed_evaluator_restore.py tests/environments/test_morpion_anemone_runner.py tests/environments/test_morpion_value_certainty.py tests/environments/test_morpion_derived_continuation.py'

# Model acceptance and recovery
make test-full TEST_ARGS='tests/environments/test_morpion_durable_training*.py'
```

Those are component runs, not whole-repository FULL passes. Changes spanning
boundaries require the union of their groups. For shared publication, checkpoint,
recovery, dependency or CI infrastructure
changes, explicitly choose complete pedantic qualification when full validation is
required; normal CI no longer supplies it automatically. Keep real process
termination; never
replace it with mocked exceptions to make a selected suite pass faster.

During iteration run the affected regression tests and relevant static and installed
scientific checks. FAST is optional broader local feedback; ordinary changes do
not require a local whole-repository FULL or PR run. Keep affected exhaustive
matrices when they validate the changed behavior. Normal GitHub feedback validates
its declared reduced selection, including quality,
static and installed scientific gates. Complete qualification requires the explicit
pedantic profile on the intended candidate.

GitHub runs six mostly file-preserving test shards, independent FAST and dashboard lanes,
and integration. Each shard uses the original base tox exclusions and coverage
configuration with the declared covered-worker plan, filtered by the declared profile. An independent unsharded collection
and the aggregate evidence gate require exactly the same selected identities,
each executed once with complete phases. The final required check remains `test`;
failed, cancelled, missing or unexpectedly skipped work cannot pass it. Matrix
fail-fast remains disabled.

The narrow documentation policy and authenticated post-merge reuse policy are
specified in [CI validation](ci_validation.md). Scoped/reused runs explicitly say
that they did not execute runtime tests. Scheduled and default manual runs execute
the normal profile. Manual runs with
`pedantic=true` execute complete validation. Releases retain their existing full gate,
ancestry checks and publication permissions. No branch protection is changed.

## Strict source checks

New builds verify their installed sources against an explicit immutable commit:

```bash
.tox/py314/bin/python .github/scripts/scientific_ci.py verify-candidate FULL_COMMIT_SHA
.tox/static/bin/python .github/scripts/scientific_ci.py verify-static-candidate FULL_COMMIT_SHA
```

The commit must be the full SHA of the build checkout's HEAD (the merge candidate
for pull requests). Installed package membership and bytes must match that commit,
including Python/typing sources and package data declared by the immutable
`pyproject.toml` and `MANIFEST.in`. Unexpected native implementations or data files
also fail. The checkout must contain exactly those declared payload members and
no extra executable sources; unpackaged documentation may remain in the checkout.
Candidate verification also checks the bytes and presence/absence of the build
inputs (`pyproject.toml`, `MANIFEST.in`, `setup.py`, `setup.cfg`) and scientific
dependency contract. Unsupported package declaration syntax fails explicitly.
Import origins and the frozen dependency versions, complete membership and hashes
remain mandatory. Commit source changes before building and verifying a candidate.
The identity report records the exact reference and verification mode.

The existing `verify` and `verify-static` commands retain frozen replay semantics
against `chipiron_reference` in `.github/ci-source-contracts.json` (`a6987792...`).
Use them with an isolated historical installation and matching source checkout;
they intentionally reject forward source changes. Do not update that historical
reference to make a new candidate pass. The identity regression tests exercise
both modes and reject changed, missing and unexpected members on either side,
including package data and altered build declarations.

`tox -e static` requires zero diagnostics from strict mypy, Pyright and Pylint.
`tox -e ruff` requires clean formatting and lint. CI and releases use these gates;
the historical Python 3.13 static baseline remains archival evidence and does not
permit inherited diagnostics in the Python 3.14 gate.

## Isolation, measurements and evidence

Use a short `TMPDIR` on the intended scratch disk for Unix sockets. Set
`CHIPIRON_OUTPUT_DIR` there too; xdist adds invocation and worker identifiers before
creating application outputs and tracking databases. Each test retains its own
mutable outputs, model paths and SQLite indexes. The Dataset parity fixture shares
only read-only input files within one module/worker, checks their final hashes, and
restores permissions for temporary-directory cleanup. Corruption tests still create
private sources. Scheduling order must not affect assertions.

Run resource/timing experiments one at a time, using serial pytest where a single
test's resources are the subject of measurement. The FULL suite's allocation
regressions use process-local `tracemalloc`, not cross-process RSS thresholds.
FAST and PR deliberately omit coverage instrumentation; NORMAL and FULL retain the existing
line, branch and subprocess coverage configuration. Partial runs must never be
presented as complete coverage. `/usr/bin/time -v` reports CPU and maximum process
RSS; that maximum is not the simultaneous sum of every pytest process.

The existing `.ci-reports/tests.json` records exact selected/deselected identities,
all execution phases and outcomes. A nominally successful run now fails if setup,
call or teardown evidence is missing or duplicated. Setup skips are accounted for
explicitly; collection-only evidence is labeled and is not an execution pass.
Archive this file before another invocation overwrites it. Do not hardcode a test
count: compare identities against the chosen base and account for added cases.

Each runtime runner builds its own installed environment and verifies package and
scientific dependency bytes against `GITHUB_SHA` before and after testing. For PRs,
this is the immutable merge candidate, not the PR branch tip. FULL keeps coverage
and strict wheel/sdist checks; all runtime jobs check installed origins and run
`pip check`. Frozen historical replay remains unchanged.

Runtime artifacts are named `ci-validation-LANE-SHA-RUN-ATTEMPT`; static artifacts
also include SHA, run and attempt. Each runtime artifact contains `candidate.json`
(including Git identities for source, tests and configuration), before/after
installed identities, dependency versions, JUnit and execution evidence. FULL
retains `full-tests.json`, `full.xml` and `full-coverage.json`; FAST/PR retains
`fast-tests.json`, `pr-tests.json` and their JUnit files. Integration retains
`scientific-integration.xml` and `integration-tests.json`: a passive pytest plugin
records the same selections and phases without replacing its pytest command.
Separate runner filesystems isolate `.tox`, `.ci-reports`, pytest temporary files
and application outputs; existing invocation/worker output isolation still applies.
Only downloaded dependency packages are cached. Post-merge reuse consumes authenticated
complete PR evidence; it is not a test-result cache during PR validation.

For timing comparisons, use Actions job/step timestamps, keeping raw downloads
outside Git. Report elapsed run creation to aggregate completion (including queue
delays), summed job start-to-completion seconds (runner usage, not rounded billing
minutes), setup through the pre-test verification, and initial scheduling delays.
Compare every baseline selected identity and `(nodeid, phase, outcome)` tuple with
the new lane; permit only explicitly reviewed added tests. Compare integration
JUnit identities/outcomes because historical integration has no phase report.
Check source/configuration Git identities as well as counts: unchanged scientific
test bytes preserve the real subprocess deaths and complete fsync/crash matrices.

The H1 reference run [40895034430](https://github.com/victorgabillon/chipiron/actions/runs/40895034430)
took 52m00s through aggregate completion and 54m53s summed runner time. Its runtime
setup steps took 148s, FULL 1486s, FAST/PR 1078s and integration 315s; initial job
scheduling took 70–71s. The more recent successful main run
[40904254267](https://github.com/victorgabillon/chipiron/actions/runs/40904254267),
at `f6ff2fba53e307f7e56738fde9c276bb28f3ceed`, took 36m26s and 42m29s summed runner
time, with 122s runtime setup and 4s initial scheduling. Both selected FULL 3226,
FAST 301 and PR 3061 tests. Use both baselines when assessing the remote parallel
run: runner variability is substantial. Actual after-run measurements and exact
identity/outcome comparisons belong in the H1 PR evidence before integration.

Do not repeat FULL for a documentation-only descendant when verified unchanged
executable, test and configuration content has already passed. Record the actual
tested commit and the documentation-only relationship. Any relevant behavior
change after FULL requires an appropriately justified new final validation.

## Pedantic cases over one minute

Normal push/PR/scheduled CI excludes `pedantic` cases in every runtime lane,
including FAST and integration. Run the existing **ci** workflow manually with the
**pedantic** checkbox enabled to include them. It runs the complete suite; it is
not a second automatic PR requirement. Local commands use an existing compatible
environment and install nothing:

```bash
make test-normal PYTHON=/absolute/path/to/existing/env/bin/python
make test-pedantic PYTHON=/absolute/path/to/existing/env/bin/python
# Only the pedantic cases, when intentionally requested:
make test-pedantic PYTHON=/absolute/path/to/existing/env/bin/python TEST_ARGS='-m "pedantic and not integration and not external_data"'
```

`.github/ci-pedantic-tests.json` is the authoritative reviewed classification.
Its initial 21 exact parameterized IDs exceed 60 seconds in the maximum recorded
sum of setup/call/teardown from the retained covered bee248a3 FULL and G100
follow-up run. The latter completed tests but failed qualification because of an
unrelated Git-history launcher error; it is timing evidence only. Evidence hashes
and commits are retained in the plan. Sub-minute siblings stay in normal CI.
Profile-specific duration costs affect placement only; they never add pedantic exclusions.

This is historical classification, not a 60-second timeout or a guarantee about
future host speed. Metrics retain `over_minute_cases` for newly slow cases, whose
classification must then be reviewed and committed. Nothing is killed or silently
marked passed at 60 seconds. Use the same isolated coverage/thread configuration
for comparable timing reviews; shared fixture setup is charged where pytest
reports it. Tests not yet measured may exceed the budget on their first run.

The independent reference always collects the complete unsharded selection without
executing it. Every reviewed manifest ID must resolve in that reference, and its
marked IDs must equal the manifest exactly, without duplicates. Unreviewed manual
pedantic markers are rejected during collection, including focused runs; focused
runs need not collect unrelated manifest entries. Normal shards must execute
exactly the complete reference minus the reviewed IDs; pedantic shards must execute
the complete reference. Artifacts record the
profile and `full_qualification`; normal coverage does not claim complete FULL
qualification. Direct unprofiled FULL/tox and release validation remain complete.
