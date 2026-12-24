# Offline actor batches, metrics and training

This API consumes an `ActorDataset` admitted through `load_actor_dataset` and
`iter_action_history`. It never collects new comparisons, opens live search trees,
changes the canonical-parent split or uses predictions as return labels.
Scientific execution still requires the owner's explicit launch authorization.

`actor_metrics.prepare_actor_examples(examples, max_tokens=...)` replays each
compact canonical parent and reuses the full legal-action converter. It returns
the padded actor batch, selected action indices and integer achieved returns.
Token-capacity loss is an error. Parent reconstruction is limited to the compact
anchor; no historical graph reconstruction or new representation cache is added.

`actor_metrics(predictions, weighting="gap", temperature=1)` consumes an iterable
of `(ActorExample, full_legal_logits)` and reports:

- Native pairwise loss and observed-pair regret, averaged over all completed pairs,
  including tied returns. Regret concerns only the two observed outcomes.
- Non-tied pair accuracy and gap-weighted accuracy. Equal predicted scores receive
  half credit and expected regret equal to half the achieved-return gap. When all
  returns tie, accuracies are `None`, with zero loss and regret.
- Accuracy/loss/regret by absolute return gap and parent depth, legal-action entropy
  at the declared temperature, and legal-logit spread.
- Distinct canonical parents, distinct observations, repeated parent observations,
  and compared-action coverage against each parent's complete legal inventory.

Unobserved legal actions participate in entropy/spread but have no fabricated
target. Duplicate pair identities and conflicting legal inventories fail. Legitimate
repeated measurements remain separate. Raw incomplete/allocation counts and stop
reasons remain in `ActorDataset.diagnostics()`, before split/sampling.
`uniform_actor_baseline` gives the expected uniform ranking with fair prediction
ties. Optional heuristic/evaluator predictions can use the same reporting function
when supplied by an identified scorer; the initial trainer records them unavailable.

`evaluate_actor` evaluates in bounded CPU batches under inference mode and restores
the caller's model mode even on failure. Validation disables dropout. It does not
reset process RNGs. An interrupted validation raises `ActorEvaluationInterruptedError`
and supplies no partial report for selection.

`actor_training.train_actor_offline(output, dataset, plan, model_args, epochs=...,
max_batches=..., max_seconds=..., checkpoint_batches=32, resume=False)` is an explicit
CPU training API. The caller activates `strict_math`, owns its process RNGs and
provides a separate output directory. New runs require a new directory. The CLI
is documented in `morpion_actor_interfaces.md`; there is no bootstrap registration
or automatic launch. Fresh initialization and future evaluator tensor copying are
described in `morpion_actor_initialization.md`.

The actor owns fresh independent parameters and Adam; the unused scalar value head
remains frozen and excluded. An epoch shuffle is computed once per epoch. Tie
batches advance the cursor and skip Adam updates. Validation uses the same native
mean loss as training. Best selection starts after the first complete epoch and
requires strict improvement; a tie preserves the earlier best checkpoint.

The run fixes its corpus, recipe, architecture, epoch target, checkpoint cadence,
source hashes and execution profile. Checkpoints use the qualified immutable
weights/Adam/RNG/cursor API. `HEAD.json`, published through the existing durable
atomic-JSON helper, is the sole acceptance authority for latest and best references.
Validation reports bind their checkpoint and corpus; raw diagnostics and the uniform
baseline are retained in `corpus_report.json`. A stable nonblocking POSIX lease
protects only this output directory. Existing experiment leases are never acquired.

Checkpointing occurs at the configured batch cadence, complete validation epochs
and a clean stop, without duplicating unchanged boundaries. A hard crash may replay
work since the last accepted checkpoint. Failed writes propagate without retry;
staging and unaccepted artifacts remain retained and are never discovered as
authority by scanning directories. Resume authenticates the explicit HEAD, latest
checkpoint, best checkpoint, reports and unchanged run manifest.

Batch/time bounds apply per invocation; the epoch target stays fixed across resume.
Deadline/cancellation checks occur between training and validation batches. One
in-flight batch and its recovery write may finish; an external owner wrapper is
responsible for a hard process/time/disk cap. An interrupted validation leaves its
epoch awaiting validation on resume. This is not permission to train on scientific
comparisons, and the historical three-pair fixture remains integration-only.
