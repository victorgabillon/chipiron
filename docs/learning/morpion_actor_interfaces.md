# Offline actor command and future policy interface

P3 provides an offline consumer and scorer. It does not register an actor with
Growth, change collection policies or launch scientific training. The three
historical comparisons remain integration fixtures only.

## Authenticated corpus entry point

Use the module command in an already qualified environment containing Coral 0.2.1
and Chipiron's merged PR174 history reader:

```text
python -m chipiron.environments.morpion.learning.actor_cli inspect \
  --work-dir SOURCE --state-sha256 EXACT_RUN_STATE_SHA256
```

`inspect` reads `SOURCE/run_state.json`, requires its exact SHA256 before and after
admission, and calls `load_actor_dataset` through `iter_action_history`. It prints
the corpus manifest, identity, native diagnostics and partition readiness as JSON.
It does not create an output directory, load an actor or train. Use
`--state-file PINNED_STATE_COPY` for an explicitly retained older state cut; native
publication and ancestor authentication still resolves against `SOURCE`.

The split is by canonical parent across the complete continuation history before
sampling. Optional `--validation-fraction`, `--split-seed`, `--sample-seed`,
`--train-limit` and `--validation-limit` enter the corpus identity. Empty partitions
remain empty; no automatic split repair or training/validation leakage is permitted.

For a future separately authorized offline training run, the same source arguments
must be supplied to `train`, together with `--output`, `--epochs`, `--max-batches`
and `--max-seconds`. Optional recipe arguments are `--seed`, `--batch-size`,
`--learning-rate`, `--weighting {gap,unit}`, `--checkpoint-batches` and `--max-tokens`.
The initial architecture is the approved relational v1 default; only token capacity
is exposed here. Every legal MOVE must fit. Default objective weighting is the
achieved terminal-return gap. Native ties still skip Adam updates.

The output must be separate from the source and pinned state. Symlinked output
paths and paths inside any bootstrap workspace identified by `run_state.json` or
`bootstrap_config.json` are rejected, including retained ancestor workspaces.
Use a dedicated runtime directory outside development checkouts and experiments.
The existing trainer owns creation, its exclusive lock and durable HEAD authority.
No installed package, source corpus or scientific configuration is written.

The command configures one CPU thread and `strict_math`. Admission time counts
toward `--max-seconds`; the trainer checks the remainder between batches. During
training, SIGINT/SIGTERM request a clean resumable checkpoint, and signal handlers
are restored on exit. One in-flight batch and a recovery write may finish; an
external owner wrapper remains responsible for hard time, memory and disk bounds.

Exit 0 means inspection or the requested epoch target completed. Exit 3 means a
valid resumable cut stopped before the epoch target. Exit 2 means refusal/failure;
inspect retained evidence and never automatically retry an uncertain publication.
`--resume` uses the existing actor HEAD and requires the same corpus, recipe,
implementation and epoch target. Invocation batch/time caps may change. It never
discovers checkpoints by scanning orphan directories.

## Future actor scoring API

`ActorPolicy(actor, ActorInferenceConfig(temperature=1.0, uniform_mix=0.0))` owns an
independent, frozen CPU float32 copy. The source actor's parameters, training mode
and RNGs are preserved. No evaluator is attached or modified.

`policy(state, candidate_actions=None)` returns an immutable `ActorDecision` with
aligned tuples of exact full action keys, logits and probabilities. Inference reuses
the evidence writer's canonical parent orientation, matching training, and maps
scores back to the caller's original full keys. A bijection check covers the entire
legal inventory. All canonical legal MOVE tokens form the encoder context.
A requested subset must contain unique legal keys;
keys are sorted using the existing full-action ordering. Probabilities normalize
over that subset as `(1-uniform_mix)*softmax(logits/temperature) + uniform_mix/N`.
Empty subsets and terminal inventories return empty tuples. Illegal keys, duplicates,
capacity truncation and nonfinite scores fail closed. No sampled action is returned.

The result carries a model identity and an inference-policy identity. The model
identity binds named tensor values, architecture, representation and action order.
The policy identity additionally binds temperature, uniform exploration, subset
normalization, complete context, exact policy source and execution profile. Changing
an actor generation or inference recipe cannot silently reuse the old identity.
Private owned weights, mode, configuration and execution are checked around scoring.

`policy.provenance()` returns a detached manifest suitable for a later adapter's
evidence. Policies made directly from memory have no authenticated checkpoint claim.
`ActorPolicy.from_checkpoint(reference, dataset, plan, model_args, config=None)`
reuses the complete checkpoint validator with RNG restoration disabled and binds
the exact artifact SHA256. The initial loader requires the matching corpus/recipe
and validates Adam too; no second weights-only recovery path is introduced.

A future Anemone adapter must retain these identities alongside allocation and
continuation identities and own its sampling RNG/recovery. This module has no live
registration, rollout sampling or publication side effects. Optional evaluator
encoder initialization and actor activation require separate scientific decisions.

## Validation scope

`test_morpion_actor_interfaces.py` covers CLI admission, explicit limits, source
protection, cancellation, recovery dispatch, independent policy storage, exact
action keys, subset probabilities, empty inventories, invalid inputs, provenance
drift and authenticated checkpoint loading. Eight rooted symmetry fixtures check
the canonical-to-caller mapping after one deterministic native move. Fixtures
perform zero optimizer steps.
Historical-corpus integration, synthetic overfit and final complete-source FULL
qualification remain separate owner-run gates.
