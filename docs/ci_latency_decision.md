# CI latency decision and measurement baseline

**Recommendation: separate immediate development feedback from a reviewed,
explicit PR integration profile; retain broad scientific integration and complete
nightly/release qualification. Use existing pytest/xdist and evidence machinery,
not a distributed CI scheduler.** This is a proposal, not activated policy.

Current retained NORMAL baseline after PR199 (`c5abce05`): run **52190647544**,
**6,323 covered IDs**, first-job to final-job **20m52**, **107.75 runner-minutes**.
The critical full-5 test step took **14m56**; its complete job took **18m18**.
PR198 run 52159094214 took **21m27** and **108.62 runner-minutes**. Both are
measurements, not projections. The implementation retains all required selection;
it does not activate the proposed core.

Hosted trials now establish that uv builds installed environments in **24–60s**
versus **87–127s** for pip, with the same CPU constraints and installed-source
verification. These ranges span different runners, not a paired causal estimate.
Four workers improved five of six covered steps in an unchanged-source comparison,
but repeated trials failed the real four-role lifecycle's 60s progress boundary.
Keep **two workers by default** and four as an explicit trial; do not extend that
scientific witness's deadline to manufacture acceptance. The successful four-worker
pip comparison (52257576271) took **18m31 / 94.37 runner-minutes**, including complete
uncovered FAST. Failed runs are not qualification or successful timing samples.
Coverage reconstruction uses four processes independently of pytest concurrency.

The remaining tables and profile counts below describe the historical PR197
study and its original uncertainty. They are not current suite inventories.

Baseline: merged PR197 `1203435e`, tested tree `fb4bb6b9`. Its unchanged-source
merge and authenticated post-merge reuse passed in 45s; no FULL was launched.
Counts below describe that baseline, not future collection.

## Evidence and projected latency

The retained PR196/197 metrics reproduce the independent slowest-100 comparison.
Among unchanged phases common to both reports, full-2 slowed in 86/88, full-3 in
87/90, full-5 in 87/87; full-4 accelerated in 87/87. Across all matching phases
lasting at least 100ms, median PR197/196 ratios are 1.30, 1.22, 1.38 and 0.75.
This is correlated runner-level variation, not evidence that each family regressed.
Recorded dependencies, environment labels and worker plans match across both runs.
Identical test files do not establish identical transitive fixture inputs.
CPU model/quota, steal time, aggregate memory and I/O pressure were not recorded;
the data cannot distinguish hardware, contention, I/O or another shared cause.
Add these passive observations to existing receipts before attributing a cause.

| Strategy | Latency | Runner-minutes | Evidence/limit |
| --- | ---: | ---: | --- |
| Existing NORMAL | median 17m56; max 19m43 | median 101.05 | Five retained successful runs after the first training run; changing sources/profiles |
| Historical recalibration, 6×2 | median 17m09; max 19m34 | median 101.04 | Offline fixed-cost replay |
| Ideal cross-runner queue, 6×2 | median 16m13; max 18m22 | median 101.04 | Optimistic ceiling; no such queue implemented |
| Broad 6×4, PR197 | 12m10–13m42 | 69.84–77.67 | Projection at unchanged or 25% slower per-worker costs |
| Broad 8×4, PR197 | 11m53–13m24 | 82.14–91.22 | Projection; two more setups, little latency gain |
| Proposed PR core, 4×2 | 9m15 | 42.94 | One-sample projection, including a 9s observed-setup reserve |

The core's additional runner-variation stress scenarios have median 9m47 and max
10m23, **not an estimated production p95**. Four workers project 7m51–8m21 but
need memory/CPU acceptance. Missing cold-fixture costs remain unknown. No candidate
strategy has been executed on hosted CI. Earlier runs retain their then-current
FAST/coverage overhead; projections do not pretend those inputs were identical.

## Scheduling and environments

`loadfile` already distributes whole files dynamically inside each runner. The
six-way boundary is static. `worksteal` moves pending individual tests within one
pytest invocation; it does not supply cross-Actions-job stealing or file affinity.
`loadgroup` can preserve smaller reviewed fixture groups. Splitting indiscriminately
duplicates preparation: session fixtures are per worker. Use rolling historical
medians and preserve parent/mode affinity, rather than chasing the last slow shard.
See [xdist distribution](https://pytest-xdist.readthedocs.io/en/stable/distribution.html)
and [fixture lifetime](https://pytest-xdist.readthedocs.io/en/stable/how-to.html#making-session-scoped-fixtures-execute-only-once).

This public repository's standard runners have four vCPUs/16GB, but currently run
two pytest workers. Evaluate **6×4 before adding runners**, retaining existing
numerical contracts and recording the explicit Torch pool settings. Real tests
also launch monitors and up to four candidate children; memory safety and linear
scaling are unproved. Preserve deadlines and shutdown assertions. Eight runners
add approximately 5.4–5.6 non-test runner-minutes, including 3.2 minutes of environment
construction. A global queue needs a new trusted coordinator/network arrangement;
remote xdist, persistent self-hosted workers and larger paid runners are unnecessary
first steps. [GitHub runner specifications](https://docs.github.com/en/actions/reference/runners/github-hosted-runners)

Preparation currently costs 73–115s per NORMAL environment; cache restoration,
system packages and tool installation are additional. A pip download cache is not
a prepared environment. Compare a pinned uv/tox-uv builder with the same CPU-wheel
closure and candidate-wheel installation first. uv changes index/configuration and
default bytecode behavior; preserve explicit indexes, hashes and equivalent compile
behavior. Existing local uv reports 0.11.29; no installation trial occurred.
[uv compatibility](https://docs.astral.sh/uv/pip/compatibility/)

A digest-pinned dependency container/prepared input is a later option: measure
pull/unpack against setup saved, then qualify UID, `/proc`, filesystem/SQLite and
child-process behavior. Always install/authenticate the candidate separately; never
cache a mutable scientific environment or trust package versions alone.
[GitHub job containers](https://docs.github.com/en/actions/how-tos/write-workflows/choose-where-workflows-run/run-jobs-in-a-container)

## Proposed profiles and explicit risk

| Profile | Scope and claim |
| --- | --- |
| Development | Explicit affected IDs, nearest refusal/recovery, Ruff; seconds in an existing environment. Preserve local FAST. No qualification claim. |
| PR integration | Initially reviewed isolated changes only: proposed **1,463 covered core IDs**, 37 uncovered witnesses, affected tests and existing quality/build/static/dashboard/integration gates. Scientific/shared/helper/dependency/build/unknown changes require all **6,112 NORMAL** IDs. |
| Nightly | Propose existing complete pedantic selection: **6,133 covered** plus complete uncovered FAST. This expands today's scheduled NORMAL; approval required. |
| Release | Existing exhaustive installed qualification and final source/dependency/provenance requirements, retained unchanged. |

The core reuses all 1,392 existing FAST IDs, maintenance cases, origin-refusal
controls and literal real witnesses for nine-candidate transition, EMA arithmetic
and death/retry, queued lifecycle, publication and Dataset/Training contention.
It omits **4,649 NORMAL IDs**. Other transition/format/mode/race combinations can
escape until broader execution. Initial eligibility should use the existing narrow
SVG boundary; expanding scientific eligibility requires an explicit policy decision,
not a claim that static imports prove independence. A smaller bespoke 456-case core
was rejected: it needs another literal list and includes unmeasured pedantic costs.

Historical inclusion replay: core alone selects 40/72 unsuccessful PR188 IDs
(58 failed assertions and 14 setup errors overall); broad fallback selects all72.
PR195's four retained failed IDs are in core. PR191 build/import and PR194 upload/
distribution failures need infrastructure gates, not test selection. The known
pedantic native resume/fork failure is absent from both core and NORMAL; proposed
complete nightly and existing release include it. These are retrospective inclusion
checks, not execution on failing revisions or held-out recall. Green broad histories
do not establish reduced-suite safety.

Keep same-candidate retries and equivalent-tree reuse. For cross-commit reuse,
diff from each unit's last authenticated baseline across all intervening PR/main
changes. Require unchanged bytes throughout a reviewed unit's dependency closure,
exact dependencies/tools/environment/selection, and verification of those bytes in
the new candidate wheel. Always execute new build/origin checks; uncertainty broadens
validation. Partial success never advances a global verified baseline. Selected coverage gets its own profile;
never union old changed-source coverage into claimed complete candidate coverage.

## Smallest implementation sequence

1. Retain the current gate. Review the literal core/profile and eligibility tradeoff;
   expose source-only orchestration/affected contract results within 2–3 minutes,
   independently of the broad tail. Existing quality feedback already takes ~40s.
2. With separate workflow approval, perform one unchanged-input 6×4 NORMAL comparison:
   membership, installed bytes, coverage, actual thread pools, aggregate memory/CPU,
   child counts and shutdown outcomes. Extend existing expected-worker verification.
3. Keep cheap fork planning/refusal, EMA evidence/configuration and scheduling
   contracts separate from runtime construction; retain real nine-candidate/Adam,
   publication-death, numerical EMA and cold recovery witnesses. Then group by shared
   immutable parent/mode. Existing arithmetic contracts need no duplicate replacement.
4. Compare the pinned installer separately. Adopt only measured setup savings and
   qualify exact dependencies. Core plus modest setup savings offers the clearest
   sub-ten-minute ordinary route; broad scientific slow-tail latency remains unproved.

The local prototype extends `scripts.ci_latency.runner_queue_projection`; it cannot
route CI or issue qualification. Six focused synthetic regressions pass. Retained
inputs, assumptions, exact proposed core IDs and reproducible offline drivers are in
`morpion-scratch/g-dev-speed-20261226/{structural-ci-replay,core-profile-proposal}.json`
and adjacent `*-replay.py` files. No workflow, selection, infrastructure, production,
dependency or scientific setting was changed.
