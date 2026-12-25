# T2: native closed-loop A/D supervision candidate

Status: implementation prepared; external qualification and all T2 scientific runs are pending. D is the default in this new recipe. The installed historical configuration remains unchanged when `value_supervision_policy` is omitted. No T2 outcome is claimed.

## Source-pinned findings

The isolated branch `research/t2-closed-loop-20261217` starts at main `b86dbc9a97e9a00ef06813c88157fb201ff8e700`, tree `eb981bef8c8690bf2a7bdcd78505f8eef74ef8ac`. Main was checked through the GitHub connector. Open PRs #168, #152, #151, #149 and #148 were dependency updates; none supplies the needed bootstrap loss integration. No dependency change is included here. The ordinary checkout and Agent C's checkout were not edited.

Read-only scientific sources:

- [T1 review](/home/pompote/oldata/victor/audits/chipiron-t1-scientific-review-20261217/REVIEW.md): historical source `b86f257f1945cd41c63a584b221445dd74668f35`, tree `0fe170e37931b9b27c5b3d542058788db0414050`. D/MLP10 exact MAE 3.25269 versus A 3.22681 and C 20.01135; max8 concordance D .57309 versus A .56977. D/Transformer's estimated-output SD .01354 and within-depth RMS .00759 show why aggregate ranking alone is inadequate. The soft ceiling undershot an independently achieved continuation at 310/389 estimated validation positions. These are frozen-cohort findings, not closed-loop results.
- [T0 report](/home/pompote/oldata/victor/audits/chipiron-recursive-supervision-t0-20261217/REPORT.md): 93,345-node G34 graph, 3,884 exact positions; recursive statistical upper endpoint equalled exported E throughout, and the statistical lower endpoint did not strengthen certified B. T0's arm letters differ from the T1/T2 loss names. Anemone candidate `6107740c73f90fd97f266ab2b07f0a372f66619a`, tree `e6e0c9d34b8afec490f985c7c5d79920ed50b548`, adds a generic statistical reducer. T2 originally used the certified reducer in Anemone 0.5.0 and `reachable_training_evidence`. The integrated candidate now pins public Anemone 0.6.0, including the independent statistical L/U API; D continues to use B and E only.
- Agent C is frozen at `c145240fd79714c53f91149ac339722d03fd911a`, tree `c684aa30085aa1e7d40927e5e65924dc4a1eadfb`; Victor reports its integration handoff complete. This revision continues standalone A1/D1 with replacement reevaluation. No EMA source is integrated or edited. Later integration must qualify the exact combined source and include the exact-effective / estimated-direct provenance case below.

The native loop already owns growth, closed scientific publications, Dataset admission, shared input preparation, candidate-specific Adam continuation, same-round held-out candidate/incumbent evaluation, selection, model-only activation, reevaluation, native backup and cold restoration. T2 composes with those interfaces. It does not import the T1 trainer or introduce another optimizer, search loop, neural estimator, regularizer or auxiliary objective.

## Revision of 5baa1682

The previous candidate remains commit `5baa16825856d9a8c6e4a2e960661990b735dbe2`, tree `c8867d14f18688853860559f3c938fb1b206546c`. Its common-MSE selector and prefix Dataset recipe are superseded here. The paired search budgets, fresh normal MLP10 initialization, paired seeds, Adam ownership, model-only activation, restoration requirements and D preference are unchanged. No old experimental recipe has been launched.

## Representative Dataset composition

The default for these new experiments is `terminal_fraction=.20`, `nonterminal_sampling=uniform_over_depths`, `terminal_sampling=uniform_over_distinct_terminals`, with a paired sampling seed. The 2,048-position budget includes both train and validation. Canonical D4 membership is assigned by the unchanged 20% validation hash rule **before** sampling; each population independently targets 20% authoritative TERMINAL positions. FORCED nonterminals remain in the nonterminal depth pool and retain exact targets.

Omitting `dataset_sampling_policy` preserves historical prefix behavior and its serialized config. Explicit `uniform_over_distinct_positions` supports uniform position sampling; a null terminal fraction removes the enrichment layer and samples all categories together. A non-null fraction composes a terminal quota with either uniform-position or uniform-depth nonterminal selection. Quotas use nearest-integer rounding, capped populations and redistribution. Depths receive equal quotas, with seeded priority deciding remainder slots and unused capacity redistributed. No position is duplicated, even for validation or a zero-terminal early graph. Nonterminal shortages may increase the realized terminal fraction; terminal shortages fill with nonterminals.

The authenticated indexed producer supplies compact references. The sampler uses the recovered E20 native D4 move-set identity, a compact scalar inventory and deterministic generation/seed/identity priorities. It does not instantiate game states or copy a full graph of Dataset rows to choose a sample. The indexed source is inventoried once for selection, then only selected node IDs are loaded from its authenticated index. The full-snapshot reference fallback uses a second row pass and retains only selected rows. Existing family and evidence summaries still scan the graph. Full-graph certified evidence is built first. The scalar inventory is O(distinct positions); per-depth sorting is O(N log N). There is no new durable cache, optimizer, index scheduler or inheritance framework. The reference full-snapshot extraction delegates to the same selection logic. Equal-state source representatives prefer TERMINAL, then FORCED, then estimated authority, with node ID as a deterministic tie breaker.

`canonical_sampling` records requested/realized counts and terminal proportions, train/validation depth and certainty histograms, eligible coverage, canonical IDs, source creation generation and age. Offline `observe.py` folds accepted generations to report turnover, cumulative distinct identities, first-sampled age and split separation. These are observations, never feedback into the learning recipe. All candidates in a round share the same authenticated Dataset/split. Loss identity, fixed statistical weight, sampling policy and row evidence enter provenance and the validation population digest. Stable membership still depends only on canonical identity and validation seed. Existing split-cache semantic fingerprints include the changed source files, preventing stale population-digest reuse.

The config compatibility check now rejects changes in supervision or sampling policy, and changes of split seed/fraction once representative sampling is active. Training-time prefix truncation is rejected for representative sampling. Header/row sampling policy agreement and admission options are checked at publication; model metadata preserves the selected policy.

Recovered references: G34 `audits/chipiron-b86f257f-dataset-signal-20261210/select_abc.py` constructs uniform canonical cohorts using SHA256 priorities; unmerged E20 commits `87d60082ccbc644d1491838a4250f92a109a7d61` and `69282ad7391247e06648b19ec8daf6d6c8272b10` provide authenticated compact identity, split-first bounded reservoirs and shortage handling. Their quota combined TERMINAL/FORCED and only enriched training, so that composition is not reused. The E20 report records R1's 191/1,638 exact positions and later 328/round, with 2,052 distinct exact identities; it explicitly does not establish a causal benefit of the quota. `EpochRowSampler` and cached index scheduling already own within-epoch ordering and resume offsets, so they remain unchanged.

Victor supplied the archive reference `morpion_g34/target_probe.py:126`, `enrich(rows, train, uniform, validation, quota=164)`, plus tests and README. His description says it deterministically supplements a uniform training cohort toward separate 164 TERMINAL and 164 FORCED quotas. The Library ZIP link was inaccessible (login page); its bytes have not been inspected. This description is supporting context, not a claimed source verification. The implemented quota follows Victor's explicit new 20% TERMINAL rule.

## Evidence to optimizer

`bootstrap/value_supervision.py` builds compact scalar/edge evidence from the **entire authenticated graph**, before row filters or `max_rows`. It calls the existing reachable evidence reducer; a descendant excluded from the Dataset can still certify its ancestor's B. Indexed anchors supply authenticated absolute played-move counts without replaying every state; the reference path decodes one state at a time. Memory grows with graph nodes/edges and scalar evidence, not a population of live game states. The reducer's topology sort and diagnostic summaries are not constant-memory operations; measure this overhead during smoke.

Rows retain raw E, B, exact value, terminality, direct and backup values, selected effective source/certainty, bound witness node, reachable terminal value and a hash of the exact state reference. The native source-provenance and extraction identities bind the Dataset. Policy is a separate declared contract, `morpion_reachable_absolute_v1` with A or D. Published Dataset admission and saved model continuation check the declared policy; an attempted policy switch on resume or through a parent bundle is rejected.

Generic `learning/supervised/value_supervision.py` accepts four optional endpoints: certified lower/upper and statistical lower/upper. Missing sides use NaN in the packed tensor, certified sides become unbounded, and missing statistical sides inherit H. Projection is performed before checking S, intentionally allowing E<B to collapse S to B.

For estimated Morpion rows, H=[B,+infinity), S=[B,max(B,E)], w=.25. Thus the generic loss is

`(.75 + .25) relu(B-v)^2 + .25 relu(v-max(B,E))^2`.

Exact H=[Y,Y] uses singleton squared error directly, including its floating-point gradient. The batch mean includes inactive rows. A carries the same evidence for diagnostics and uses the existing MSE criterion unchanged. Evidence tensors are detached.

The existing tensor batch gains one optional field. Flat, entity and relational cache batches select that field with the **same index tensor** as inputs and point targets; eager collation does likewise. Existing durable input-cache formats remain unchanged. After the native cache reader verifies the source, a scalar JSONL pass builds the small supervision tensor, checks target order/count, state-reference binding and source digest, and avoids canonical-state replay. The shared `train_regression_batch` chooses the numerical loss and executes the original backward/Adam path. Stable D4 train/validation membership is unchanged; its population digest now binds declared policy/evidence as well as targets.

Training, validation, candidate ranking and incumbent comparison now share the configured objective: MSE for A; asymmetric D for D. `validation_loss` and `loss_name` describe that objective. The shared numerical implementation is `supervised_objective`; evaluation aggregates target-weighted sums across uneven batches, including inactive penalties. Conventional MSE/MAE against E, exact-only MAE and signed bias, certified-floor violations, and lower/upper estimated penalties are separately named diagnostics. Both native promotion paths reevaluate incumbent weights on the current rows and evidence; historical incumbent scores and learning policy do not select the evaluation objective. A and D losses are not numerically comparable across arms.

## Initial conditions and ownership

Native fresh preparation constructs a separate linear seed bundle with one `moves` input and all seed parameters zero. The normal neural evaluator uses its raw output as an **absolute final played-move score**, with no added search depth. Consequently its nonterminal prediction is zero absolute moves, not zero additional moves. Obvious terminals retain their exact played-move value. The seed bundle is marked `candidate_lineage=False` and never supplies candidate Adam history.

MLP10 uses the canonical 10 inputs and hidden sizes (10,10,10), normal PyTorch initialization, Adam .001, batch 64, one epoch, native shuffle and stable 20% validation. Target normalization is disabled by this native recipe; public predictions and the loss use original absolute coordinates. Only the separate search seed is zeroed.

Explicit A/D recipes derive the first MLP seed using generation zero, preventing asynchronous first-publication timing from changing paired initial parameters. Omitted historical policies keep the old generation-derived seed. Subsequent native continuation rules are unchanged. Each arm has separate mutable work, inputs, weights, optimizer files, outputs and leaderboard; only immutable dependency installations are shared. The comparison gate verifies equal first weight digests, empty initial Adam counters and equal first canonical training population/targets/B. A mismatch invalidates a claimed paired start and needs investigation, not silent relabeling.

Native asynchronous scheduling can still change learning opportunities and wall costs. Report actual rounds, optimizer work, activations and coverage alongside search effort; do not pretend equal wall caps guarantee equal trajectories or sample counts.

## Prespecified experiment and resource budget

| Stage | Arms/seeds | Native budget per arm | Purpose |
| --- | --- | --- | --- |
| Smoke | A1/D1, 1729 | 300 s, 12,000 nodes, 2 growth steps/cycle, rollout cap 8, 512 rows; then separate cold resume with +180 s | Two accepted training rounds, continuation, activation, reevaluation and restoration |
| First paired | A1/D1, 1729 | 14,400 s or 200,000 nodes; 8 steps/cycle, rollout cap 64, 2,048 rows | Primary diagnostic MLP10 comparison |
| Confirmation | A1/D1, 2718 and 31415 | Same first-paired budget | Three seeds total, including the first paired run |
| EMA factorial | A1/D1/A2/D2, all three seeds | Same budget, on one final integrated qualified source | Alpha=1 versus alpha=.1; D2 prospective preference |
| Native family | A1/D1, 1729 first | Same budget and normal canonical candidate family | Check competition effects only after MLP10 review |

Use the explicit order A1 then D1 for seed 1729, D1 then A1 for 2718, A1 then D1 for 31415. Run arms serially to avoid resource interference. No learning rate, epochs, sampling, growth, rollout or stopping adjustments after interim outcomes. A smoke extension is a predefined restoration check, not a scientific endpoint. Do not combine smoke with the main trajectories.

The historical two-hour native run at `/home/pompote/oldata/victor/morpion-progressive-7200s-200k-pr165-20261210/run-progressive-01/after/work` reached G40/109,205 nodes in 7,207.93 s; G34 had 93,345 nodes. It had 19 ordinary cycles, the nine-candidate family, eight steps/cycle, rollout cap 64, 2,048 rows and one epoch. Final growth RSS was about 1.34 GiB, the checkpoint 25.85 MB/16.6 s, and retained work occupies about 1.25 GiB now. That source used Anemone 0.4.1 and different lineage behavior; these are planning observations, not performance predictions for T2. Generation count includes activations, so G34 alone is not a maturity criterion.

Allow approximately 16 minutes of native active time for the paired smoke including resumes, plus preparation/shutdown/analysis. The first pair has an eight-hour active cap; the two additional paired seeds add sixteen hours; the full four-arm three-seed stage caps at 48 hours before overhead. The native controller owns stopping; small drain/serialization overruns must be recorded. Anticipate 4–8 GiB combined worker RSS and reserve 12–16 GiB physical RAM. Recipe guards are 8 GiB group RSS, 4 GiB minimum available RAM, 32 GiB workspace, 4 GiB scratch and 20 GiB minimum free disk. Reserve at least 64 GiB free disk before a pair, and inspect retained sizes between stages. EMA history may exceed these estimates. Offline diagnostics and FULL tests have additional costs; measure smoke, never extrapolate MLP arithmetic timing into total bootstrap throughput.

A mature first comparison requires **both** trajectories to reach at least 90,000 opened action edges and 12 accepted training rounds. Report generation, nodes and native growth steps too. If either misses this floor under the fixed cap, the pilot is inconclusive; any increased budget requires a newly recorded prospective decision for both arms.

## Outcomes and diagnostic interpretation

Primary outcomes are best actual legal played moves versus native active wall time, native growth-step calls and opened action edges. A growth step is one native search iteration, opened edges include rollout and transposition edges, and fully expanded nodes count completed expansions; these units are reported separately. Every position at depth k from this fresh zero-move Greek cross proves k legal moves. Scores exclude the initial 36 points; total points = 36 + played moves. Neural effective values are never used as discovered records.

`observe.py` reads accepted cycle history and matched native growth observations. Observations and milestones (50,60,70,75,80,85,90 moves) are at cycle boundaries, so times/expansions to discovery are interval-censored, not exact event timestamps. Retained native leaderboard entries provide solution witnesses, fingerprints and event times; they are a selected archive, not all discovered terminals. Complete-graph terminal score count/median/p90 and retained unique solution fingerprints provide less-extreme quality and diversity measures. Inspect late progress and the length of the final score plateau, not only the best-ever extremum.

At each accepted Dataset, graph-wide summaries contain D/E/B values, exact/terminal/estimated counts, E<B/=/> and direct versus child selection. Streaming training observes at most 1,024 rows chosen deterministically by reference hash, before/after optimization: prediction distribution, train/validation and estimated-only dispersion, within-depth RMS, upward/downward/inactive counts, certified deficits and within-round drift. Other entry points still consume D but do not claim these streaming diagnostics. Native performance observations retain costs; native atomic reevaluation/continuous receipts retain coverage and activation evidence.

`FROZEN_INPUTS.json` pins the previously reviewed 411-position historical validation cohort and eight independent legal continuation witnesses per position. The owner-run `cohort` phase replays each best witness with the current engine, checks terminal score, point count and terminal identity, and freezes the result. It does no new rollout generation. Offline observations evaluate direct neural output even at terminals, reporting exact errors by TERMINAL/FORCED authority, estimated dispersion, equal-depth achieved-score ranking, certified equal-depth pairs, achieved shortfall and cross-generation prediction drift. Continuation values never become labels or influence search. This is a retrospective reference cohort, **not an unseen T2 test population**; overlap with each arm's Dataset is reported using native D4 identity. Primary decisions use fresh search outcomes. Pair counts are dependent and do not justify binomial significance claims.

Prespecified decision rules:

1. Reject a run for changed source/dependencies, policy mismatch, unequal paired initialization, cross-arm parent/Adam reuse, unauthenticated evidence, nonfinite numerical outputs, broken legal witness replay, failed restoration or insufficient required smoke stages. Preserve every failed artifact and exit record.
2. Retain D as the preferred policy unless mature paired search shows a material disadvantage. A **pilot concern** is D trailing A by at least five legal moves at the common 90,000-edge landmark, or requiring at least 25% more active wall time/native growth calls for at least two common reached milestones. Right-censored milestones remain censored; do not divide a missing time by another arm's time.
3. A material disadvantage requires the same direction in at least two of three prespecified seeds and a median disadvantage meeting the above threshold, corroborated by terminal-quality distribution or persistent stagnation. One noisy maximum or lower MSE is insufficient. Report per-seed observations and seed-level uncertainty; three seeds support a cautious decision, not a universal loss ranking.
4. Persistent stagnation means no new legal score during the final 25% of observed expansion budget despite at least three new accepted training rounds. Estimated-cohort within-depth RMS below .1 move across three successive observations is a discrimination warning, especially with stalled search. More than 50% certified-bound violations across three observations, or growing exact optimism, triggers feedback investigation; early zero-evaluator underestimation alone is not a failure.
5. Relate optimistic direct values, maximization/child selections, exact bias, activation and subsequent targets. For pessimism, examine E<B, certified-bound growth, continued coverage and stalled legal discovery. These diagnostics identify mechanisms to investigate; they do not prove causal mediation. Do not tune penalties, select a new endpoint or alter sampling from interim diagnostics.

## External commands and validation gates

These commands are for Victor's terminal. They do not download packages. Setup archives the committed candidate, builds **only Chipiron** without build isolation, installs that small wheel and the hash-verified public Anemone 0.6.0 wheel with `--no-index --no-deps` into a new overlay, and exposes the other frozen dependencies through a `.pth`. CPU Torch 2.14.1+cpu is reused, not copied/reinstalled. Existing scientific environments remain untouched. Exact installed Python sources, versions, wheel hash, source commit/tree, commands, logs and exit codes are recorded. The cached PyYAML stub wheel is hash-checked. Missing dependencies stop setup; do not remove offline flags or silently substitute versions.

```bash
T2_SOURCE=/home/pompote/oldata/victor/chipiron-t2-20261217
T2_RUNTIME=/home/pompote/oldata/victor/experiments/t2-20261217/runtime-representative-09
if bash "$T2_SOURCE/docs/research/t2/focused.sh" "$T2_RUNTIME" &&
   python3 "$T2_SOURCE/docs/research/t2/external.py" checks --runtime "$T2_RUNTIME"; then
  printf 'Focused validation and checks completed. Review the saved receipts.\n'
else
  printf 'Validation stopped. The terminal stays open; inspect the log path above.\n'
fi
```

The launcher runs setup and focused validation in a child Bash process; the next guarded command runs the strict static checks. Detailed check logs remain inside its printed evidence directory. Invoke it with `bash`, never `source`; it saves its console log beside the runtime, prints phase log/evidence locations on failure and records the exit code. The surrounding `if` also protects a caller that previously enabled `set -e`. Do not paste `set -euo pipefail` into your interactive shell: a failing command can then terminate that shell and close its terminal window. The previous `runtime-representative-01` is preserved, including successful setup and its completed focused result (35 passed, 6 failed). The new source corrects five inconsistent controlled FORCED fixtures and a test spy that counted diagnostic gradient evaluations. The completed `runtime-representative-02/focused-yf0vkc34` run passed all 41 focused tests, with identical installed source/dependency identities before and after. Its later `checks-8p1_sght` run passed formatting and Ruff, then stopped at six strict-mypy type/export errors. This source fixes those errors without changing the objective, sampling, provenance values or scientific recipe. The completed `runtime-representative-03/focused-aw9ed9_5` result passed all 41 focused tests again. Its `checks-bwnvore8` run passed formatting, Ruff and strict mypy (556 source files), then Pyright reported one unnecessary comparison: streaming validation stats are always present. That redundant streaming-only `None` check is now removed; the eager path retains its required optional-value guard. The completed `runtime-representative-04/focused-zw382ztz` run again passed all 41 focused tests; `checks-shaf6xyz` passed formatting, Ruff, strict mypy and Pyright, with unchanged installed identities before/after. Pylint alone failed on five style findings. This revision splits long validation conditions into named predicates, uses a literal for each position receipt and corrects import order. The exact native-int seed restriction is preserved with a narrowly documented Pylint style exception, matching existing strict scientific-wire conventions; bool and numeric subclasses remain rejected. No numerical objective, quotas, certainty rules, provenance values or scientific budgets change. Use fresh runtime-representative-05 for this exact source and preserve earlier runtimes. Full static qualification on this new source remains pending.

The static runner now collects every independent format/Ruff/mypy/Pyright/Pylint result and saves all logs and exit codes before reporting aggregate failure. Any failed check still causes `success: false` and `pipeline.exit=1`. Pinned-tool and installed-source identity checks remain mandatory; setup, behavioral tests and other dependent commands still stop immediately on failure. After collected static failures the runner also completes the installed-identity after-check. This avoids hiding later tool diagnostics behind an earlier tool error; it does not relax a qualification gate.

### Native recipe CLI correction

Owner-run runtime-representative-05 qualified source `ae12838f`: 41 focused tests passed, all static checks passed, and regressions passed 574 tests with one CUDA-unavailable skip. Its frozen diagnostic cohort contains 411 distinct canonical positions with native witness replay; dependency identities remained unchanged. Native smoke `smoke-representative-01` then stopped in A1 preparation: the recipe supplied unsupported launcher option `--validation-seed`. Argument parsing exited 2 before workspace initialization, search or training. Preserve that failed result.

The corrected recipe sets the existing native `MorpionBootstrapArgs.validation_seed` through `dataclasses.replace` after parsing supported launcher flags. Learning, validation, sampling and rollout retain the declared paired seed. Preparation also checks the persisted validation seed. No launcher API, objective, sampling quota, activation policy or search budget changes. A focused recipe check now exercises the actual native parser for every arm/budget combination, verifies paired seeds, sampling policy and search budgets, and stops before scientific initialization. This check is included in both focused and regression gates.

Runtime-representative-06 completed setup, then its focused gate passed the original 41 tests and failed all 16 new recipe cases before invoking preparation: their monkeypatch targeted `launcher.launcher_execution`, while the recipe correctly imports `execution_profile.launcher_execution`. This test setup is corrected to intercept the actual execution-profile entry point. Production code and the validation-seed recipe fix are unchanged. Preserve the failed runtime and receipt.

Use fresh runtime-representative-09 for this committed source, then fresh smoke-representative-03. Repeat focused/static/regression/cohort gates for this exact source identity; previous receipts are retained as evidence for their original source, not relabeled. Setup reuses the same frozen donors without downloading or reinstalling dependencies. New external checks, native smoke and FULL qualification remain pending.

After reviewing these receipts, run each later phase separately in the terminal, with an explicit failure guard (use the same form to rerun checks only when a new failure or change justifies it):

```bash
if python3 "$T2_SOURCE/docs/research/t2/external.py" checks --runtime "$T2_RUNTIME"; then
  printf 'Checks completed.\n'
else
  printf 'Checks failed. Inspect the printed evidence directory.\n'
fi
```

Use the same guarded command with `regressions` when ready, then follow the existing smoke/FULL gates below. The regression/FULL preflight requires 48 GiB free disk: native fixture reservations can exceed 37 GiB despite small actual outputs. Free capacity through your own storage policy; these scripts never delete historical data. Stop here on any failure and return that phase's `RECEIPT.json`, `pipeline.exit` and relevant log. Setup is single-use; a failed setup is retained for review, not automatically recreated. Focused tests cover formula/gradients, denominator, graph-before-sampling, all cache types, no replay/rebuild, shuffled alignment, actual eager/streaming optimizer consumption, weight/Adam continuation, policy refusal, legacy A numerical parity and resume config. Regressions include chess's shared batch protocol, reachable evidence, scientific extraction, config, caches, continual training and recovery. Static checks use the existing pinned Ruff/mypy/Pyright/Pylint tool environment.

After successful focused receipts, prepare the independent cohort and run native smoke. Separate static/regression phases are optional development diagnostics; FULL includes them and remains mandatory before scientific budgets:

```bash
python3 "$T2_SOURCE/docs/research/t2/external.py" cohort --runtime "$T2_RUNTIME"
T2_PYTHON="$T2_RUNTIME/env/bin/python"
T2_RECIPE="$T2_RUNTIME/source/docs/research/t2/experiment.py"
T2_SMOKE=/home/pompote/oldata/victor/experiments/t2-20261217/smoke-representative-03
for arm in A1 D1; do
  "$T2_PYTHON" -I -B "$T2_RECIPE" prepare --root "$T2_SMOKE" --arm "$arm" --seed 1729 --budget smoke
  "$T2_PYTHON" -I -B "$T2_RECIPE" run --root "$T2_SMOKE" --arm "$arm" --seed 1729 --budget smoke
  "$T2_PYTHON" -I -B "$T2_RECIPE" resume-smoke --root "$T2_SMOKE" --arm "$arm" --seed 1729 --budget smoke
  "$T2_PYTHON" -I -B "$T2_RECIPE" observe-smoke --root "$T2_SMOKE" --arm "$arm" --seed 1729 --budget smoke
 done
"$T2_PYTHON" -I -B "$T2_RUNTIME/source/docs/research/t2/observe.py" compare \
  --reports "$T2_SMOKE"/seed-1729/{A1,D1}/observe-smoke-*/report.json \
  --output "$T2_SMOKE/paired-smoke.json" > "$T2_SMOKE/paired-smoke.log" 2>&1
```

Each native action retains `command.log`, `command.exit` and `RECEIPT.json` under its arm. `observe-smoke` requires two accepted training rounds, at least two completed native sessions, Adam/weight continuity, activation and an accepted reevaluation cursor. Insufficient smoke coverage is a failed gate, not evidence against D. No process polling is needed. Native foreground shutdown settles workers before offline observation. Do not delete work or checkpoints to retry.

Before the meaningful trajectories, run one rigorous qualification of this final integrated candidate:

```bash
python3 "$T2_SOURCE/docs/research/t2/external.py" full --runtime "$T2_RUNTIME"
```

FULL runs the repository's complete standard non-network test selection (`not integration and not external_data`), including exhaustive tests, followed by strict static checks. It records actual selected/deselected test IDs and phase results using the existing CI metrics plugin. It does not use a fast marker, sample tests, replace scientific checks or create a new dependency environment. The separate native smoke exercises the real multi-process lifecycle. Standard integration/external-data tests remain outside this local qualification, as in the repository's regular Tox test selection; a release/CI qualification must additionally follow its own required jobs. No such jobs were launched here.

After reviewing the completed smoke and successful FULL receipt:

```bash
T2_PAIR=/home/pompote/oldata/victor/experiments/t2-20261217/paired-representative-01
for arm in A1 D1; do
  "$T2_PYTHON" -I -B "$T2_RECIPE" prepare --root "$T2_PAIR" --arm "$arm" --seed 1729 --budget paired
  "$T2_PYTHON" -I -B "$T2_RECIPE" run --root "$T2_PAIR" --arm "$arm" --seed 1729 --budget paired
  "$T2_PYTHON" -I -B "$T2_RECIPE" observe --root "$T2_PAIR" --arm "$arm" --seed 1729 --budget paired
 done
"$T2_PYTHON" -I -B "$T2_RUNTIME/source/docs/research/t2/observe.py" compare \
  --reports "$T2_PAIR"/seed-1729/{A1,D1}/observe-*/report.json \
  --output "$T2_PAIR/paired-report.json" > "$T2_PAIR/paired-report.log" 2>&1
```

Use fresh root `confirmation-01`, `--budget confirmation`, seeds 2718/31415 and the prespecified order above for confirmation; use fresh root `family-01` and `--budget family` for the normal candidate family. All non-smoke recipes require a successful FULL receipt for the exact installed commit/tree. Do not rerun or resume a scientific arm merely to improve its result.

## EMA integration gate and remaining limits

A1/D1 do not depend on Agent C's remaining work. A2/D2 are enumerated but fail before preparation unless supplied `--ema-qualification /absolute/path/EMA_QUALIFICATION.json`. That owner-reviewed receipt must contain the **final T2+EMA integrated** `commit`, `tree`, `success: true`, `alpha1_compatibility: true`, `qualification: "FULL"`; it must match the installed runtime. This is an explicit gate, not proof inferred from a filename or an old partial receipt.

Once Agent C is qualified, integrate its final source into a new reviewed candidate, resolve overlap at Dataset/source-provenance boundaries, retain `owned_cold_model_only_v1`, rerun the full numerical/cache/continuation/restart checks plus Agent C's tracked-evidence suite, and demonstrate alpha=1 equivalence for values, authority, checkpoints and retained provenance. Run all four arms on that one integrated revision, including fresh A1/D1 controls; do not mix earlier-base A1/D1 with later-source EMA arms. Use the same `prepare/run/observe` commands with A2/D2 and the qualification option. No merge or cherry-pick is performed here.

Remaining risks are unexecuted qualification, new full-graph evidence cost, asynchronous selection timing, new canonical inventory/canonicalization cost, limited seed count, retrospective cohort overlap, and EMA's retained-history cost. Research scripts are source-reviewed and formatted but have not been executed. Keep this worktree and any created runtime intact through review; nothing is pushed, merged, published or activated into an existing run.

## Focused evidence handoff

Run the guarded `focused.sh` command above for this new commit in a fresh runtime. It retains `native-evidence/sampling-terminal-{0,2,24}.json` with separate train/validation histograms, requested/realized terminal counts, a position deeper than the old prefix, FORCED nonterminals, canonical uniqueness/separation, rotation and cold-retry byte identity. Fixture Values are controlled native contracts over legal board geometry; their TERMINAL labels are not claims of independently solved game optima. These tests are prepared, not executed by Codex.

`native-evidence/promotion-{A,D}.json` records the E=40/B=60 constant-model regression: A expects candidate 400 versus incumbent 0 and retention; D expects candidate 0 versus incumbent 400 and promotion. Coverage is native saved-model evaluation, `training_publication._compare_incumbent` plus its receipt verifier, and `promotion._evaluate` plus native Comparison/Reserve/Start/Verify transitions with authenticated receipt IO and tampering rejection. It does not substitute for the existing external full worker/admission/recovery suites and actual native smoke.

Sampling assertions preserve `target_source`, complete `target_confidence` and `value_supervision_evidence` including the bound witness byte-for-byte. The controlled graph includes an exact effective tree value 60 and estimated direct value 40. Later C integration must also run its own exact-effective/estimated-direct case after tracked blend activation, full native backup, checkpoint serialization and cold restore: selecting the effective source must retain its exact authority, while direct evaluation must retain estimated certainty and its blend witness. No selection policy may relabel the direct slot as exact because effective is exact.


### Flat-only native preparation and development gates

Runtime-representative-07 (`eb7eaadd`) passed 57 focused tests, all static checks, 590 regression tests (one CUDA-unavailable skip) and cohort freezing. Smoke-representative-02 then failed A1 native preparation: shared preparation required both a flat candidate and a relational transformer. This excluded the explicitly requested standalone MLP10. No learning trajectory was started; retain the failed preparation and its receipt.

Shared preparation eligibility now accepts a nonempty serial flat-only cohort as well as the existing mixed flat/relational cohort. It continues to require at least one flat candidate, supported model kinds, JSONL input, stable matching split/source/chunk settings and the existing relational representation. Disabled/parallel and relational-only cohorts retain their fallback. The existing bundle producer, leases, caches, split ownership, exact targets and optimizer continuation are reused. The bundle still contains both existing tensor representations even for a flat-only consumer; this may do unnecessary relational preparation, but no new storage format or materializer is introduced.

The focused gate now includes shared-preparation and prepared-Dataset tests. The operational gate test checks flat-only leasing; worker handoff/retirement and two-round private-reference weights/Adam parity also run with a normal MLP10 alone. Recipe checks additionally invoke the native eligibility resolver, so they cover the constraint missed by interception before execution.

Smoke is development validation and requires the exact-source focused receipt. Scientific paired/confirmation/family budgets require the exact-source FULL receipt, whose complete standard test selection and strict statics subsume focused/static/regression checks. These requirements replace repeated independent broad gates during small fixes; no scientific qualification is waived. Use fresh runtime-representative-09 and smoke-representative-03. Focused, native smoke and final FULL for this source remain pending. D remains preferred; the existing paired budgets are unchanged.


Runtime-representative-08 (`bb45dbb7`) completed setup and passed 132 of 133 focused tests, including the new MLP10 native worker handoff and two-round weights/Adam parity cases. Its sole failure was a new test assertion reading `.row_count` from the tuple returned by `prepare_split`. The test now unpacks `(training_args, metadata)`, checks `metadata["row_count"]` and checks the bound validation indices against the leased split. Production and recipe code are unchanged. Preserve runtime-representative-08; use fresh runtime-representative-09 for focused checks/cohort/native smoke. Broad regressions are not repeated; final FULL remains mandatory before scientific budgets.


### Retry-aware offline observation

Runtime-representative-09 (`55906302`) passed its focused gate and cohort preparation. Smoke-representative-03 A1 completed preparation, a 300-second native run and a 180-second cold resume with exit 0. Offline observation then rejected two genuine worker attempts for generation 6/cycle 4 with identical resulting node/branch counts. The retained history contains 21 accepted cycles and 22 measured growth attempts; incumbent epoch reached 9 and the session is settled. Preserve both measurements and all native artifacts.

The observer now joins by generation, cycle and endpoint, accepts multiple distinct completed attempts, and counts all completed measured expansion calls before each committed boundary, including retries. It does not infer a count from the requested budget or silently discard retry work. Copied physical measurements and missing/invalid counts remain errors. Growth evidence paths/hashes and observer source hash are included in reports. Interrupted work without a retained measurement remains unavailable.

`observe.py --runtime /absolute/runtime` supports read-only reanalysis with a separately versioned observer while retaining the original installed native candidate identity. The runtime interpreter must match; both plan commit and tree must match INSTALL.json. This correction changes reporting only. A1 is reobserved without rerunning its search/training, and D1 uses the same original runtime-representative-09 interpreter and native recipe/commit. Both reports use the corrected observer hash. Do not patch the frozen runtime source, relabel its receipts or rerun A1 to improve its result. Six small observer cases cover retry costs, future/wrong-generation records, missing counts and duplicate measurements. Final FULL for the eventual candidate remains pending.


The first retry-aware reanalysis passed all six observer cases, then the native bundle loader correctly refused the unscoped observer: setting thread counts alone does not establish strict-math provenance. Observation now resolves the persisted workspace policy through native `args_with_policy` and enters `bootstrap_execution(process_start=True)` around all model lifetimes. Manual thread setters are removed; the observer asserts the effective 1/1 threads. Native checkpoint/backend/version/profile validation remains mandatory. This is a reporting entry-point correction only; A1 is still reused without running additional search/training.
