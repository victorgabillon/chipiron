# Incremental validation: prototype and implementation proposal

This is the investigation baseline retained at `2c816294`. The subsequent local
implementation of same-candidate retries is described in
[CI scope and evidence](ci_validation.md#evidence-and-operational-limits).
Reduced authoritative selection remains a proposal; the historical projections
below are not measurements of that implementation.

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
