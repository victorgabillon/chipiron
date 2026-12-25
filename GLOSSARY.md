# Chipiron scientific glossary — Morpion

Use this page to interpret a run, a training report or a Record preview.
The linked contracts describe the exact behavior of the checked-out revision.
For an older run, read its recorded recipe and producer identities first.

## What has actually advanced?

| Term | What to look for |
| --- | --- |
| Position, node, edge | A game position is represented in the search graph by a node. An edge records an action leading to another node. Multiple paths can reach the same position. Keep node, edge and move counts separate. |
| Growth attempt | Search work prepared against a source state. It may wait for publication ownership and still fail revalidation. Count accepted work from committed evidence. |
| Generation | A run-local committed scientific publication version. Activation can advance it without a new Growth cycle. Read it with the run, publication and checkpoint identity; model/Dataset generations are separate bindings. |
| Cycle and training round | A pipeline cycle identifies a Growth iteration; a training round identifies a learner cohort, distinct from each candidate's accepted lineage. Check acceptance receipts, not just the round counter. Neither is an epoch, optimizer update or generation counter. |
| Dataset snapshot | The selected rows and their train/validation membership for a training input. Check identities and selection before comparing losses across rounds. |
| Checkpoint | Persisted state used to restore execution together with its bound artifacts and recipe. A model file alone cannot restore the search. |

See the [runtime map](docs/architecture/morpion_bootstrap_runtime_map.md),
[Growth stages](src/chipiron/environments/morpion/bootstrap/pipeline/stages.py)
and [generation publication](src/chipiron/environments/morpion/bootstrap/generation_publication.py).

## Which number is being learned?

- **Direct prediction** is the evaluator's estimate for a position. A stored
  direct value may include earlier predictions through smoothing.
- **EMA** is an exponential moving average of direct estimates, not of actor
  returns. With no previous value, use the first prediction. Later, with previous value 80, prediction 90 and
  weight 0.1, the blended value is 81. A prediction origin records where
  the evidence came from. Its identity matters even when numbers coincide.
- **Backed-up value** uses descendants through the search backup rule.
  **Effective value** is Anemone's exported selected value with its own source
  (`direct_self`, `tree_child` or `none`). The **training target** is the slot
  declared by the Dataset recipe: `effective`, `tree` or `direct`, without silent
  fallback. An **effective target** uses the exported effective slot, not an
  independently recomputed backup. It is not necessarily a terminal result.
- **Certified lower bound** is backed by feasible search evidence; a neural
  estimate alone is not a certificate. An **exact value** is proven under the
  value contract and need not be a terminal node. Read the selected target's
  certainty and bound evidence, not just a node-level exactness flag.
- **Achieved return** is the terminal move count actually reached by a
  continuation. Actor comparisons use these observed returns. The total is
  measured from the game start, even when comparing actions deep in the tree.
  Evaluator values obey their recorded target transform/numeric policy; do not
  equate a transformed estimate with a raw achieved return.

See [EMA](src/chipiron/environments/morpion/bootstrap/prediction_ema.py),
[origin evidence](src/chipiron/environments/morpion/bootstrap/prediction_origin_publication.py),
[target selection](src/chipiron/environments/morpion/learning/target_policy.py)
and [value supervision](src/chipiron/environments/morpion/learning/value_supervision.py).

## Which model is in use?

A **candidate** has its own learned weights and optimizer history.
**Training acceptance** durably admits a verified result into its lineage;
writing candidate files alone does not. A **selected candidate** can be proposed
for **promotion** against the **incumbent**, the current model being challenged.
The continuous comparison uses the same validation population and retains the
incumbent on equal loss. **Activation** is the separate Growth-owned committed
switch of the search evaluator. Model-only activation does not rewrite every
existing prediction; full activation performs the declared refresh. To identify
the model that actually produced a prediction, follow the recorded origin.
A single validation loss or the latest candidate file cannot answer that question.

A **batch** supplies examples (evaluator rows or actor pairs). An
**optimizer update** is an actual optimizer step, advancing weights and optimizer
state. An **epoch** traverses the training data. With 4,096 examples, no accumulation and one update per full
batch, batch size 8 gives 512 updates per epoch and batch size 64 gives 64.
Compare updates, examples and validation populations alongside epochs.
An actor batch containing only tied returns performs no Adam update. A teacher
model epoch/version in coordination is also distinct from a training-data epoch.

**Reevaluation** proposes refreshed values for existing positions. A queued
patch is a proposal. A checkpoint-bound receipt establishes acceptance.
Growth can fold a contiguous queue prefix into one checkpoint-bound application;
receipt, accepted cursor and checkpoint commit together. Queue publication and
file acknowledgement alone do not prove application. A proposed cursor is not
the accepted cursor. A rolling sweep covers a frozen source inventory; new Growth
nodes wait for a later sweep. Completed coverage cannot certify that every node
uses the newest model. Reevaluation may blend a prediction by EMA, then invoke
native backup; it does not change achieved actor returns.

See [training publication](src/chipiron/environments/morpion/bootstrap/training_publication.py),
[promotion](src/chipiron/environments/morpion/bootstrap/promotion.py),
[queue](src/chipiron/environments/morpion/bootstrap/reevaluation_queue.py)
and [receipts](src/chipiron/environments/morpion/bootstrap/checkpoint_patch_receipts.py).

## What counts as an actor example?

1. **Legal actions** are the full choices at the parent. The actor requires
   complete MOVE-token coverage even if only two actions were sampled.
2. **Allocation** selects initial edges. **Continuation** chooses subsequent
   moves. The 128-extra-decision recipe caps each selected edge separately.
   Native shared limits can interrupt opening or a later path.
3. **Complete event** requires at least two selected actions, a corresponding
   outcome for each, every outcome complete and no initial-budget interruption.
   Completion checks include
   zero raw legal actions at the endpoint, a terminal endpoint and the native
   terminal stop reason. Keep initial budget interruptions separate from
   path stops. Two requested actions alone give no pair.
4. **Pair** compares distinct selected actions from the same complete event.
   Repeated measurements can be valid. Reusing an observation ID across
   committed ancestry is rejected.
5. **Canonical parent** groups equivalent roots, including the supported
   rooted rotations and reflections, not arbitrary translations. Assign those
   groups across the entire authenticated history before sampling train and
   validation data. **Corpus sampling** orders or limits eligible pairs within
   those partitions; it is separate from rollout allocation.

| Observations in one two-action event | Interpretation |
| --- | --- |
| Terminal 89 and terminal 86, all checks pass | One pair, observed gap 3. This comparison alone cannot establish the optimal move. |
| Terminal 89 and terminal 89, all checks pass | A completed tie. A batch containing only ties skips the Adam step. |
| Terminal 89 and an interrupted path | Incomplete event. Keep diagnostics and exclude it from pair labels. |

Report completed pairs, non-tied pairs, distinct canonical parents and
elapsed time separately. Give the time denominator when reporting rates.
A high event count can come from repeated measurements of very few parents.
Returns belong to the recorded continuation policy, not every possible policy.

The **offline actor** scores actions. The **evaluator** estimates position
value. The tensor-copy regression copies an evaluator encoder into independent
actor storage, keeping a fresh MOVE head and Adam. This is not an implemented
evaluator warm-start option in the trainer or CLI. Offline actor training and
frozen scoring exist; live rollout activation/refresh remain future work. A
scoring interface alone cannot establish which policy generated a rollout.

See [selective evidence](docs/research/selective_action_comparisons.md),
[corpus](docs/learning/morpion_actor_data.md),
[training](docs/learning/morpion_actor_training.md)
and [live rollout requirements](docs/learning/morpion_actor_live_rollouts.md).

## What can be resumed or verified?

- **Fresh start** creates a new run. **Resume** uses the stored recipe and
  recovery checks. A **fork** creates a descendant from an eligible parent.
  Changing batch size or enabling selective collection requires an explicit
  supported transition; a fork is not a compatibility bypass. Check dependency
  source fingerprints separately, not just version strings.
- **Scientific provenance** binds source/dependency bytes, configuration, parent
  checkpoint/publication, model and inference policy to the evidence. Keep
  weights, Adam state, RNG states, receipts and accepted cursors needed for
  **recovery**. Recovery follows committed authority (`run_state.json` for search,
  `HEAD.json` for offline actor training), not the newest loose file. A successful
  test, merge, package publication and scientific activation are separate facts.
- A **saved Record preview** replays a compact witness. The Morpion score
  counts moves after the initial 36-point Greek cross: 89 moves means 125 points.
  **Verify current source**
  checks the authoritative source and its selection rules. A quick preview
  cannot establish the current ranking or membership of the witness.

See the [lifecycle](docs/morpion_run_lifecycle.md),
[fork contract](docs/research/morpion_quiescent_fork.md),
[recipe transition](src/chipiron/environments/morpion/bootstrap/recipe_transition.py)
and [dashboard](docs/learning/morpion_dashboard.md).
