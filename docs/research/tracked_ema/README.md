# Tracked progressive EMA — review and external validation

The post-review storage/membership revision and its external toolchain/validation
plan are described in [REVIEW_REVISION.md](REVIEW_REVISION.md).

This candidate changes direct estimates before native max backup. It does not
change search, training loss, selection, resource budgets or defaults. **No
scientific benefit is claimed. External execution results are pending.**

## Audited baseline

Chipiron `b86dbc9a97e9a00ef06813c88157fb201ff8e700` (tree
`eb981bef8c8690bf2a7bdcd78505f8eef74ef8ac`) and Anemone main
`0bc570898f67aece6a916d7b9c038f4bb0615fe1` were inspected. The local Anemone
0.5.0 release has identical production code; the difference is documentation.
Chipiron pins Anemone 0.5.0, Atomheart 0.3.2, Valanga 0.3.0 and Coral 0.2.0.
Open PRs were inspected; no EMA implementation overlaps this work. The dirty
normal Chipiron checkout was left intact. An already existing clean C checkout
was reused on a new branch; no clone or worktree was created.

| Question | Source-verified answer on the baseline |
| --- | --- |
| Where are direct values written? | Native `NodeDirectEvaluator._store_direct_value` at birth/full refresh, and `TreeExploration._apply_node_value_update` for patches. The Growth runner owns both. |
| Which writes blend? | `runtime/reevaluation_patching.py` blends standalone patch direct slots when alpha is below one. Births and explicit refreshes replace. |
| Which writes bypass blending? | First estimates, authoritative patch rows, existing direct certificates and, incorrectly for the requested semantics, estimated direct slots in solved trees. The latter is corrected while preserving their exact tree values. |
| Where is single-model attribution assumed? | `prediction_lineage.PredictionOrigin`, `PatchDisposition.validate_receipt`, tracker preflight and scientific genesis. The three explicit blend refusals prevented dishonest origins. |
| Restore assumptions? | `runner.load_or_create` restores values without reevaluation, finds origins only from a committed capsule, binds the actual model and verifies every estimated direct slot. Loose historical checkpoints cannot acquire scientific tracking. |
| Dataset/Training assumptions? | `learning/mixed_source.py` authenticates the committed map; `target_confidence.py` distinguishes selected direct/tree/certified targets. Dataset admission rechecks values and origins. Training consumes accepted rows; candidate-specific weights and Adam continuation are independent of this change. |
| Can the same model revisit? | Yes. Schema-3 cursor traversal is finite per pass but can start a later pass with unchanged weights. Receipt deduplication alone does not prevent overweighting. |
| Can Growth overwrite an average? | Existing tracking rejects unobserved rewrites at native store boundaries. New births get full predictions. Model-only activation uses `set_evaluator`; full activation calls `refresh_model_estimates`. Cold restore does not refresh. |
| Did blended propagation exactly share the replacement path? | No. It duplicated the private update, ancestor propagation, index refresh and cache invalidation sequence. The candidate delegates to the same public native method as replacement. |
| Does Anemone need changing? | No missing capability was found. Its public update method handles backup, transpositions, certificates and selector invalidation. Anemone is unchanged. |

Additional paths inspected: configuration/control/launcher, Reevaluation producer
and consumer, transaction envelopes, rolling cursor and stale-model fences,
checkpoint receipts, activation/drain/cutover, payload retirement, fork genesis,
scientific parsing, mixed Dataset admission, Training continuation and crash tests.

## Numerical and identity contract

* `alpha` is the new observation's weight. Existing estimated direct slots use
  `(1-alpha)*old + alpha*prediction`; an empty slot uses the full prediction.
* `alpha=1` remains replacement, including historical receipt/origin byte shapes.
  The existing defaults remain 1. No EMA evidence field is added to old receipts.
* Standalone `alpha=0` leaves an existing estimate unchanged and still initializes
  an empty slot fully. New scientific runs reject zero before workspace writes.
* Scientific EMA fixes `0<alpha<1` at genesis. A changed control coefficient or an
  attempt to turn an existing tracked replacement run into EMA fails before
  mutation. No automatic migration or policy switching is introduced.
* Existing direct `TERMINAL`/`FORCED` values are protected. A fully expanded
  node's **tree** proof does not certify its estimated **direct** slot: that slot
  may be averaged while the exact tree/effective value remains intact. Partially
  expanded protected tree proofs retain the existing protection rule.
* Reevaluation already produces Growth-scaled predictions. Its numeric-policy
  identity and actual node depth are checked; blending applies no second depth
  transformation. No cold state is materialized to perform averaging.

The observation key is the numerical inference SHA-256 plus the numeric recipe.
The full artifact SHA-256 still authenticates admission, activation, pins, the
original patch and its receipt. Numerical identity reuses Training's existing
`weights_digest` on the **already loaded regressor**, together with resolved model
args (including input representation and output scaling, excluding the feature
subset's descriptive label) and the validated Torch execution profile. It is
computed at EMA model binding, never per position. No extra model loading,
inference, RNG consumption or retained network is needed; replacement runs do
not compute it. This is a conservative identity of tensors and inference
configuration, not a proof of functional equivalence of arbitrary networks.
Same-weight consecutive observations are skipped, including a position's birth
under that model and a subsequent rolling pass. The original complete packet,
its receipt and cursor still commit: skipped observations are explicitly
partitioned as `repeated`. A different inference identity producing the same scalar is a
new observation. A packet retry is separately handled by the existing receipt
ledger. Old accepted-model generations remain fenced by the transaction envelope.

This is not a permanent per-node set of every model ever seen. If the owner
later deliberately reactivates A after B, an admitted A observation can count
again; an obsolete A packet cannot. Renaming or advancing the generation of
unchanged consecutive weights does not itself justify more weight. There is no
new cursor reset or requirement to finish a pass before switching models.

### Metadata reserialization audit

The first candidate `7b539256` used the whole artifact hash as observation key.
`save_morpion_model_bundle` writes weights, readable weights, model args and a
manifest. Training adds dataset/output paths, timings, metrics and continuation
metadata; accepted bundles also contain Adam state. Therefore a metadata-only
resave, or a different Torch serialization of identical tensor values, can change
`artifact_digest` without changing inference. The old EMA key would add weight
if such an artifact reached an eligible node as the accepted evaluator.

In the actual continuous pipeline, `promotion.service` evaluates candidate and
incumbent on the same Ready population and promotes only on a strictly lower
loss. A numerically identical clone of the **current incumbent** ties and should
be retained. Training acceptance verifies positive optimizer steps, lineage and
actual final tensor hashes; it does not require final tensors to differ from
starting tensors. Activation itself binds accepted artifacts, not tensor
inequality. Non-continuous explicit activation also compares artifact identities.
Consequently strict promotion reduces this risk; it is not an EMA invariant.
No historical run is claimed to have suffered metadata-induced overweighting.

The correction records an inference hash in each EMA-run write event and a small
artifact-to-inference table in each blend proof. Artifact origin attribution is
unchanged. Restoring current origins uses sealed evidence, without loading old
networks or rebuilding historical averages. As with predecessor arithmetic, the
identity attests what the qualified owning writer observed; a cold reader checks
its sealed bindings, not a second tensor hash of every retained historical model.
`test_repacked_weights_repeat_after_cold_restore` uses real bundle loading, a
different Torch container, different metadata and cold-restored EMA state. It
checks no extra observation/count/value, while the old artifact envelope still
refuses. It tests a disposable private runner, not promotion of the clone. The
separate inference-configuration tests change weights, input features and output
scaling; the thirty-observation test still counts distinct equal-score models.

### External focused receipt, first candidate only

The retained `focused-20261217T051901Z-535867` receipt/JUnit shows **140 passed,
1 failed, 0 skipped**, 668.609 s. The wheel is
`b356e9aa2a5eecca89ee1836121db5d72353f7fe8dd38425f54d60748d3bc874`, source
`7b5392569ce4f2c32a6a49eb4c43c019faee0b74`, tree
`e3d2e47cef1d647c4b590796836dfe1044111363`. All command log hashes match the
receipt; both original and installed-candidate identities are unchanged. The
single failure imported `make_estimate_value` from `valanga.evaluations`; the
test now uses the existing Anemone `canonical_value` factory. Both layouts,
replacement/EMA arithmetic, crash/retry and the three installed CLI modes passed
on that earlier tree. The corrected tree requires its own external validation;
these results are not transferred to it.

## Sealed evidence and ownership

`ema_patch_v1` is an explicit origin kind. It describes an accumulated estimate,
not a raw prediction from its last evaluator. Its evidence embeds the versioned
`morpion-direct-ema-1` payload in the existing receipt/event:

* original accepted patch and actual applied/protected/missing/certified/repeated
  partition;
* immutable alpha, current model and numeric recipe;
* previous checkpoint commitment and an interned previous-origin table;
* per affected node: predecessor commitment, previous direct score, incoming
  prediction, resulting score and cumulative observation count;
* repeated nodes: the unchanged committed value, origin, observation and count.

Growth captures the predecessor from its authenticated current map and the
actual immutable native Value object **before** mutation. It verifies the native
result, seals the observation revision with the checkpoint digest, and compares
EMA results to the serialized scientific direct slots. A changed plan or
unobserved write invalidates publication. The existing sole run-state replacement
commits checkpoint, receipt, cursor and lineage together. No second journal or
new locking protocol is introduced.

A cold reader verifies capsule inventories, producer/model/patch bindings,
partitions, predecessor commitments, arithmetic and current checkpoint values.
It can recompute the last arithmetic step. A predecessor commitment authenticates
what the qualified Growth writer observed; it is **not** an independent Merkle
proof of every old estimate. Replaying all historical arithmetic requires the
historical snapshots/receipts. Current restore and averaging do not recursively
load them, nor load former networks to reconstruct the average.

The evidence keeps the current step and compact predecessor records, not a
per-node history. Existing origin interning and patch retention remain in use.
An event shared by many nodes stays while any current node refers to it; this
existing cost is measured separately from new operands/counts. Old checkpoint
payload retirement is supported through the existing retained descriptors.
The baseline still retains model pins and historical metadata. This change
neither promises bounded total experiment storage nor adds a new chain of old
payload/model dependencies. Further metadata garbage collection is out of scope.

At count `n`, the initial estimate's remaining weight since birth or explicit
refresh is `(1-alpha)**(n-1)`. A count of 31 therefore represents 30 subsequent
observations. The latest event generation also gives observation age. Alpha is
fixed precisely so this interpretation cannot silently change.

## Activation, Dataset and compatibility

Model-only activation preserves all estimates/origins. Progressive accepted
patches average eligible observations. Explicit full refresh replaces estimates,
records `full_refresh`, and resets their accumulated count to one; subsequent
same-model reevaluation skips them. Restore changes neither values nor counts.
A blended graph cannot claim homogeneous raw predictions by the current model.

All three Dataset target sources (`effective`, `tree`, `direct`) retain their
existing numerical and certainty rules. Selecting a blended direct slot records
`blended_prediction` with its authenticated origin index; propagated targets
remain `derived_search_value`, not neural certificates. Training's loss, weights,
Adam lineage and continuation code are unchanged. Existing supported untracked
historical workspaces remain untracked. Tracked/EMA forks remain explicitly
unsupported and refuse before destination creation.

## External validation gates

No test, static-analysis suite, package build, benchmark or scientific run has
been executed in Codex for this candidate. Syntax/whitespace inspection and
formatting are not functional qualification.

`validate.py` binds the exact commit/tree, archives the source, builds only
Chipiron offline, and installs it into a small candidate-only environment. The
already available CPU runtime supplies frozen dependencies read-only; package
bytes/import locations are inventoried before/after. It does not modify the
qualified source environments, download packages, push, dispatch CI or launch
a long experiment. Tests run on the installed wheel with one pytest worker.

Phases:

1. `focused`: arithmetic and evidence corruption; three real model generations
   with independent node-level recurrence checks at .1 and 1; cold restore in
   sharded/compressed formats; repeated observations and packets; explicit reset;
   actual process-death/retry, stale/concurrent proposals and retirement; all
   three mixed Dataset readers/admission; actual installed `chipiron-bootstrap
   start` including EMA, resume and terminal certificates; existing native
   partial/full/proven/transposition/selector regressions.
2. `regressions`: affected runner, lineage, activation, publication, rolling,
   scientific initialization and source suites, without FULL.
3. `checks`: pinned Ruff 0.17.6, mypy 2.4.1, Pyright 1.1.414, Pylint 4.1.4.
   The owner has provisioned these exact versions in the isolated static venv.
   Pyright uses its official Node entrypoint and bundled typeshed; the candidate
   overlay also receives the exact cached PyYAML typing stubs. The failed static
   receipt and correction are described in `REVIEW_REVISION.md`. Supply another
   exact offline tool environment with `--tool-env PATH` if needed. No package
   download is authorized by the validator.
4. `benchmark`: separate processes measure wall/CPU/peak process RSS,
   checkpoint/lineage/evidence/patch bytes at 32, 512 and 8,192 requested nodes.
   G34's exact retained 93,345-node checkpoint is copied to disposable storage
   for the native hot path; it is **not** adopted as a new scientific run.
   The G34-cardinality lineage-plan diagnostic has synthetic predecessors and
   is explicitly not authenticated publication performance. If the exact source
   is unavailable, the measurement reports that rather than substituting a tree.

Each invocation creates a new evidence directory, retains exit codes/JUnit/logs,
checks identities, and does not retry failures. The same candidate environment
is reused by later phases. The test-command timeout is not a production budget.
The tiny test fixtures use linear models for transaction coverage; they do not
establish Transformer benefit. Broader FULL qualification and a remote PR still
require separate authorization.

## Subsequent Transformer comparison — prepared, not launched

`comparison.json` fixes the requested common recipe and the only arm difference,
alpha. It is a proposal, not a launch approval or qualification receipt. Bind the
same initial Transformer bundle, exact seed/RNG, canonical held-out panel,
resource envelope and source/wheel before preparation. The proposed 43,000-second
ceiling is a planning limit requiring a separate owner decision after cost review,
not an execution authorization. Use new G1 workspaces,
not converted historical graphs. For the ordinary entrypoint, append
`--reevaluation-blend-alpha 1.0` or `0.1` to the **same** reviewed recipe.

Observe at least 30 actual subsequent distinct observations of a fixed cohort,
not merely 30 activations. Freeze the cohort before seeing outcomes; report
coverage, excluded/dead/proven positions and age. If the bounded experiment does
not reach that exposure, report the shortfall rather than extending it silently.
An indefinitely retiring old position cannot be used to claim 30 observations.

Compare raw direct and effective values separately: MAE/signed bias against
held-out exact terminal and FORCED nonterminal values, nonterminal equal-depth
ranking/dispersion, prediction stability, best certified score, Growth and
Reevaluation throughput, CPU/RSS and serialized storage. Inspect saved evidence
and replay terminal certificates; compare at equal accepted work and elapsed
budget. On replacement, derive distinct observation counts from retained accepted
events rather than claiming its single current origin is a cumulative counter.
Neither smoother curves nor lower optimistic backups alone prove better search.
