# CI scheduling decision after PR200

**Recommend six covered runners with three workers, capacity-aware placement,
fixture affinity and early mandatory contracts.** Keep two workers for exhaustive
qualification and local defaults. Retain four-worker/heterogeneous plans as explicit
comparisons. The result is useful earlier feedback, not sub-ten-minute broad CI.

## Measured results

Elapsed is first-job start to final completion. All three authorized NORMAL trials
passed; none was FULL qualification. Production, dependencies and scientific
selection remained identical to accepted PR200.

| Candidate / run | Covered workers | Elapsed | Runner-minutes¹ | Critical covered test step |
| --- | --- | ---: | ---: | ---: |
| PR200 `3da09b12` / 52274416881 | 6×2 | 18m10 | 90.23 | 13m40 |
| Control `a176abc8` / 52291970561 | 6×3, original placement | 17m45 | 85.92 | 10m15 |
| `27641398` / 52295177392 | 1 + 5×4, new placement | 25m36 | 99.82 | 11m54 |
| **`947508a4` / 52300345290** | **6×3, new placement** | **16m12** | **93.55** | **12m14** |

¹ Sum of GitHub job durations. Dispatches include complete uncovered FAST; PR200
used the 37-case PR lane. Substituting its observed 210-second FAST job for the
final dispatch's 659 seconds projects **86.07 runner-minutes**, not a measurement.
FAST was not critical, so this substitution does not shorten elapsed time.

The final run took **16m15 from creation**, preserved all **6,394 original covered
IDs**, and added five scheduling checks: **6,399 selected, 6,395 passed and four
skipped**. The skips are two CUDA-only cases and two historical/scientific opt-in
cases; they are not passing executions. Its first useful contract completed at
**2m07**. All trials passed: time to an actual failing regression was not measured.
The existing regression still proves immediate failure detail while other work runs.

The heterogeneous trial took **29m36 from creation**, including four minutes before
any job started. Covered jobs started 269–571 seconds after creation. Its final
required gate also spent **282 seconds acquiring a reporting action**, including
two 100-second download timeouts and backoff. That was action acquisition, not test
work or queueing. A separate local patch removes this display-only download; it
retains the original uploaded route, exact report and every acceptance check.
It is locally tested, **not included in the hosted `947508a4` evidence**. Removing
this failure opportunity does not promise a 282-second saving on healthy runs.

## Resource and fixture findings

Three-worker CPU use was 2.45–3.02 CPU-seconds per elapsed second. Four-worker lanes
used 3.49–3.72, with 120–265 seconds of CPU-pressure stalls versus 6–70 seconds at
three workers. Sampled descendant RSS peaked at 6.42 / 7.78 GB; available host memory
remained above 10.64 / 9.54 GB. RSS includes shared pages; missing cgroup limits stay
unknown. Memory and filesystem pressure did not explain the dominant elapsed cost.

Host variability remains material. Final full-1/4/5 used AMD EPYC 7763 runners;
matching unchanged scientific phases were 24–33% slower than the three-worker
control, while the other lanes' median ratios were 0.96–1.03. These unpaired samples
cannot separate hardware, host contention and changed placement causally. The final
run is 1m58 shorter than PR200, but that is not an isolated scheduler speedup claim.

Activation crashes now retain two encoding-specific immutable preparations and
private mutable copies on separate runners. The longest family chain fell from
314 seconds in the control to **176 seconds**, while total family work rose from
314 to 371 seconds. This demonstrates shorter serialized work, not reduced total
fixture cost. Every death position remains real. Transition mode groups stay intact;
EMA, prediction-origin and payload-retirement histories already share preparation.
Unnecessary splitting would rebuild earned histories. Persistent lifecycle keeps
real children, recovery, deadlines and resource assertions.

## Evidence and limits

Declared capacities determine placement; same-file groups colocated on a runner
are charged to one `loadfile` worker. The verifier independently reconstructs exact
membership, order and worker counts. Original producer authentication, partial-retry
refusals, installed source checks, coverage unions, branches, exclusions, subprocess
coverage and corruption refusal remain. Final coverage differs from PR200 at one
waiting branch/line and gains two other lines; the actual sets are retained honestly.
All six exhaustive assignments/orders were unchanged on the 6,415-ID baseline.
No new partial rerun or post-merge claim was manufactured for these manual trials.

Final phase work totaled **9,669 seconds**: even ideal balancing at those fixed
costs needs 537 seconds across 18 workers, before setup, collection and aggregation.
Outside the critical test step, the final path consumed another **238 seconds**.
Thus ten minutes requires that step to fall from 734 to at most 362 seconds.
Eight three-worker producers replay at roughly **12m49 overall**, holding current
startup and aggregation overhead fixed; this is a projection, not acceptance.

The smallest subsequent proposal is to reuse the compatible installed dashboard
and integration jobs as additional covered producers, preserving their current
checks. It avoids extra environment builds but needs explicit producer-membership
and coverage verification. It alone does not demonstrate ten minutes; further
reductions in repeated interpreter/fixture work or qualification overhead are needed.
Do not add a distributed scheduler or weaken selection to conceal this limit.
Meanwhile, retain two-minute contract feedback and complete broad validation.

Local feedback remains `make test-focused TEST_ARGS=path::test_name`: a targeted
scheduler regression took 0.04 seconds, two workflow/evidence controls 0.10 seconds,
and the broader maintenance batch 36 seconds. These are source-feedback checks.

## Integration recommendation

Review the scheduling package and the separately committed reporting fix together.
Reconcile them with C's current main, then qualify that actual integrated candidate;
these controlled trials deliberately retained PR200 production source. All three
hosted experiment allowances are consumed. No additional dispatch, PR, merge,
installation, scientific execution or cleanup is part of this delivery.
The previous [profile proposal](https://github.com/victorgabillon/chipiron/blob/bd463c67b263367b8e873eaf586a3cbcfa44a166/docs/ci_latency_decision.md)
remains advisory. Complete nightly/local FAST and exhaustive release selection stay.
