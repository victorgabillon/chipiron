# Remaining path from the offline actor to live rollouts

Status: design/handoff only. No live actor is registered, no scientific run is
authorized, and no scientific dependency or configuration is changed. The offline
actor, training/recovery, policy scoring and synthetic learnability are implemented.
The production gaps below remain after their installed qualification.

## First useful increment: actor-ranked initial allocation

Use the actor first to rank the initial actions receiving rollouts. Keep the
existing continuation selector fixed for this first comparison. The actor was
trained to rank initial actions by achieved returns under recorded continuation
policies; changing continuation simultaneously changes that learning target's
distribution. Allocation and continuation must remain separate policy choices.

The existing Anemone 0.7.0 `ZipfRolloutAllocator` takes a callback returning one
finite score for every `RolloutAllocationContext.candidate_actions` entry. Its
sampling without replacement, randomized equal-score ordering, allocation limit
and randomized execution order already exist. A small Chipiron callback can call
`ActorPolicy(parent_state, candidate_actions)` and return the exact action/logit
mapping. Anemone continues to own opening, admissibility, budgets and execution.
No new search or Transformer implementation is needed.

`AnemoneMorpionSearchRunnerArgs` already accepts `rollout_allocator` and
`allocation_policy_identity`; fresh and restored runtime construction pass them
to Anemone. Custom allocator injection requires a nondefault immutable identity.
`runtime/rollout_logging._opening_expansion_config_from_rollout` and saved configuration
currently describe uniform selective allocation; they do not load an actor.
The remaining binding is an explicit persisted actor artifact/inference recipe
plus factory wiring at startup and restore. Verify the complete binding before
owning or publishing scientific work. Load one frozen policy per worker runtime.

## Inference and exploration

`ActorPolicy.from_checkpoint` already validates the actor checkpoint, including
weights, Adam, corpus, plan, model arguments and execution identity, without
restoring its training RNG into the search process. It copies independent CPU
float32 weights, freezes them and uses inference mode. Its current loader needs
the original corpus/recipe; a compact deployment loader is not implemented. Reuse
this validator initially, retaining its input closure rather than bypassing it.

The policy reconstructs the native canonical orientation, includes every legal
MOVE in context, maps results back to exact caller action tuples and normalizes
only a requested legal subset. An adapter must obtain the borrowed node's state
through existing runtime rematerialization, never retain a graph node or mutate
it. Capacity truncation, incomplete action coverage, illegal keys and nonfinite
scores remain errors. No silent evaluator or uniform fallback is appropriate.

For the first allocator, use the existing Zipf rank weights `1/rank`. Its RNG is
the executor's separately checkpointed allocation/order stream. Do not invent a
private RNG. Temperature and uniform mixing in `ActorPolicy` affect its returned
softmax probabilities, but Zipf consumes logits/ranks: those probability controls
do not tune Zipf exploration. Record the actual sampling law, tie handling,
allocation count, model artifact and policy identity explicitly. Retaining at
least two allocated actions where possible supports comparisons; no new count or
scientific allocation setting is selected by this document.

A later continuation adapter can implement the existing
`RolloutActionSelector.choose_action(context)` protocol. Select the declared
eligible subset, for example openable actions with opened actions as the explicit
fallback, then sample the policy's returned probabilities with the native
continuation RNG. The policy's available probability law is
`(1-uniform_mix)*softmax(logits/temperature) + uniform_mix/N`. Temperature,
exploration mixture, subset semantics and stop behavior are separate experimental
choices. The adapter exposes its `random_generator` so Anemone's existing RNG
checkpoint/restore support finds it. It returns an action or a justified stop;
budget/deadline/terminal enforcement stays in the executor. This adapter is not
needed for the initial allocation-only increment.

## Model selection, activation and provenance

Offline best-checkpoint selection minimizes completed validation loss. That
decision identifies a candidate artifact; it does not authorize live promotion
or establish improved search performance. Start with one explicitly selected,
immutable actor per scientific continuation. Bind its exact checkpoint SHA,
model identity, inference-policy identity, sampling recipe and source/execution
identity. Never follow a moving trainer HEAD or a mutable weights path mid-run.

The smallest initial activation is a separately approved clean continuation
boundary with a fixed actor binding. Existing `recipe_transition` does not yet
allow actor policy changes, and the selective checkpoint envelope currently
requires exact policy equality. Any extension must explicitly bind old/new policy
and immutable artifacts in the existing fork proof. Ordinary resume continues to
reject substitution. The retained Coral 0.2.0 scientific parent also needs a
separately qualified dependency transition before a Coral 0.2.1 actor can run
there; numerical compatibility alone does not permit that transition.

Hot activation is additional work. Reuse existing publication ownership, retained
pins, source revalidation and activation fencing, with an explicit actor binding
accepted alongside checkpoint authority. `model_activation` currently promotes
evaluators and their value/EMA state; it cannot activate an actor unchanged.
An actor-only switch changes future sampling, so existing graph values, evaluator
weights and Adam must remain exact. Fence and drain an in-flight Growth attempt
before changing its actor identity. Never mix actor generations inside one
unlabelled comparison or retry an uncertain accepted publication. A separate
supervisor, optimizer service or generalized activation framework is unnecessary
for the first fixed-actor boundary.

`runtime/selective_rollouts.policy_identity` and `ActionComparisonCollector` already
persist allocation/continuation identities and their configuration snapshots.
They do not automatically include `ActorPolicy.provenance()`. Extend that binding
narrowly to retain the model, checkpoint and inference identities plus actual
sampling policy for each observation. Different allocation and continuation actors
must be distinguishable if both are eventually used. Preserve historical identities
verbatim; missing historical actor provenance cannot be inferred. Retain the actor
artifact closure under accepted publication/checkpoint lifetime rules; current
evaluator bundle pins must not be assumed to recognize actor checkpoint formats.

## Recovery and subsequent retraining

Search recovery and actor training recovery are independent. The former restores
the graph, its authoritative actor binding and the existing search, allocation
and continuation RNG streams. Instantiate the identical frozen policy before
restoring those streams. Anemone's `checkpoints/rng_state.py` already discovers the
allocation RNG on the executor and the continuation RNG on the actual injected
selector. `save_checkpoint_policy`/`validate_checkpoint_policy` bind the exact
selective policy to checkpoint bytes. Keep those checks; missing or changed actor
artifacts must refuse restoration before search progresses.

Actor training recovery uses its own immutable weights, Adam, RNGs, sampler cursor
and accepted HEAD. The scalar evaluator value head remains excluded from actor
optimization. Live inference never changes training Adam or training RNG state.
Cold recovery must reproduce the next sampled action/allocation, not merely the
same logits. Required future fixtures cover interruption, missing/tampered actor
bindings, unsupported policy changes and exactly-once activation acceptance.

Collect only accepted native comparisons with complete terminal returns for labels;
retain incomplete/truncated observations for diagnostics. Freeze a corpus cut
through `iter_action_history`, retaining legitimate repeats and rejecting duplicate
observation identities. Keep the same canonical-parent split rule/seeds across
all actor generations to prevent a parent moving between train and validation.
Record collection-policy generations and coverage so policy-dependent selection
bias is visible; unobserved actions have no invented returns or propensities.

New comparisons create a new corpus identity. The current trainer deliberately
refuses resume with a changed corpus/recipe. The minimal retraining workflow is a
separately authorized bounded offline CLI run in a new runtime output directory,
using the fixed enlarged corpus and current fresh-initialization path, followed
by validation and explicit checkpoint selection. Reusing an earlier actor or
evaluator encoder on that new corpus needs a declared warm-start mode and donor
provenance; it is not exact resume. Carrying Adam across a changed corpus is a
separate decision and is not supported by the current recovery contract.

Keep the deployed actor fixed while its successor trains. Review the successor,
retain both artifacts, then use the same explicit boundary for deployment.
Existing evaluator Training workers do not train actors; the initial iteration
needs no new worker or automatic retraining scheduler. Scientific collection,
training and deployment each require their own owner-approved execution budget.

## Implementation order and source anchors

1. Finish the agreed combined installed qualification and settle the scientific
   Coral dependency boundary independently of this design.
2. Add persisted fixed-actor binding and the small Zipf score callback; qualify
   full legal coverage, independent ownership, sampling RNG parity and durable
   provenance with synthetic fixtures.
3. Qualify explicit boundary activation/restore, then obtain authorization for
   bounded scientific allocation-only comparison. Measure inference cost before
   any long continuation; current per-call identity checks may be material.
4. Iterate offline collection/training/selection. Add continuation scoring or hot
   activation only when a specific experiment requires it.

Authoritative implementations: `learning/actor_policy.py`, `actor_checkpoint.py`,
`actor_training.py`, `actor_data.py`; `bootstrap/runtime/{runner,rollout_logging,
selective_rollouts}.py`; `bootstrap/{action_comparison_publication,action_comparisons,
recipe_transition,model_activation,generation_publication}.py`; public Anemone
0.7.0 `rollouts/{allocation,action_selector,executor}.py` and
`checkpoints/rng_state.py`. These are reuse points, not already completed live
integration. No production implementation is added by this document.
