# Actor initialization and experimental boundary

## Implemented architecture and training

The actor sees a canonical parent position with every legal action represented
by a MOVE entity. The existing Morpion converter produces 25-feature entities
and typed relations. Coral 0.2.1 contextualizes them with the same Transformer
encoder used by the evaluator: by default width 64, four heads, two layers,
feedforward width 256, dropout zero and 16 additive relation-bias types.
The internal learned value token participates in attention; `encode_entities`
returns only the original entity indices. A shared bias-free linear projection
maps each contextual MOVE to one unrestricted scalar logit. All legal actions
remain in context, including actions without observed returns. The scalar
evaluator value head is retained for state-dict compatibility, frozen and excluded
from Adam. See `actor_model.MorpionTransformerActor`.

For two selected actions with logits za, zb and achieved terminal returns Ra, Rb,
the default per-pair loss is

```text
abs(Ra - Rb) * softplus(-sign(Ra - Rb) * (za - zb)).
```

The batch loss is the arithmetic mean over all completed pairs, including ties.
Ties contribute exactly zero; an all-tie batch skips Adam entirely, including
its moments and step counter. Optional unit weighting replaces a nonzero gap
with one. Evaluator predictions and backed-up search scores are never labels.
See `actor_objective.actor_pairwise_loss` and `train_actor_pair_batch`.

`ActorTrainingPlan` defaults to seed 0, batches of eight pairs and fresh Adam at
learning rate 0.001. The CLI uses one CPU thread and `strict_math`; epochs,
maximum batches and wall-clock allowance must be supplied explicitly. New runs
seed Python, NumPy and Torch, then construct a fresh actor. No training has been
authorized on scientific comparisons.

`load_actor_dataset` reads the authenticated complete continuation ancestry via
`iter_action_history`. Duplicate observation identities fail; legitimate repeated
measurements remain separate. Only completed terminal comparisons train the actor.
The canonical-parent hash split is global across the corpus before sampling
(default validation fraction 0.2, split/sample seeds zero). Optional deterministic
pair limits are explicit. A private RNG shuffles selected training pairs once per
epoch; there is no class balancing, prioritized replay or online collection.
Repeated measurements therefore retain their natural weight in the objective.

Validation evaluates the same mean loss with dropout disabled. The best checkpoint
is selected after complete epochs by strictly lower validation loss; ties retain
the earlier best. The latest checkpoint separately preserves weights, actor Adam,
RNGs and cursor for recovery, at batch cadence 32 and clean boundaries. Durable
`HEAD.json` is the sole authority; uncertain publications are never retried or
accepted by scanning directories. See `actor_training.train_actor_offline`.

## Evaluator initialization as a future comparison

Current training supports fresh initialization and exact actor resume. It does
not expose an evaluator warm-start option in the trainer or CLI. Fresh training
and evaluation-seeded training would be different experimental recipes.

The existing architecture already permits the latter without shared parameters:
construct a new actor with compatible evaluator architecture/representation,
then copy the evaluator's `net` state dict into `actor.encoder` using
`load_state_dict(..., strict=True, assign=False)`. This copies tensors into the
actor's existing storage. It includes learned relation biases and the learned
value token. Copying the unused value-head tensors is harmless: the destination
head remains frozen and is never read for actor scoring. The independently
initialized MOVE projection is outside the encoder and remains unchanged.
Create a new actor Adam afterwards; never copy evaluator Adam, attach an evaluator
module, or use assignment that aliases its parameter storage.

`test_morpion_actor_initialization.py` exercises this existing tensor-copy API
with a synthetic evaluator, verifies exact initial encoder equality, disjoint
storage, an unchanged fresh MOVE head and empty actor Adam, then checks that an
actor update leaves evaluator weights untouched. This is not a scientific
warm-start run or an authenticated new initialization mode.

Before exposing this experimental option, use the existing evaluator bundle
loader (`bundle.load_morpion_model_bundle`) and validate exact representation,
relation schema and architecture semantics, not just tensor shapes. Reject
incompatible target transforms or feature variants. Bind the immutable donor's
bundle/weights hashes, producer identity, exact copy scope, actor head seed and
initialization mode in the actor run/checkpoint contract. Keep a new output and
new Adam; subsequent recovery must use the actor checkpoint alone, without
requiring the donor again. No new framework or duplicated encoder is needed.

The deterministic reversal regression in the same file starts with a deliberately
wrong signed margin of -1, then requires positive margin and reduced loss after
32 native synthetic updates, separately for both winner directions. This adds
the missing check beyond the earlier readiness diagnostic, whose accuracy was
already 100% before training. Passing status requires its owner-run receipt.

## Scientific continuation and live rollout boundary

Coral numerical/checkpoint compatibility does not grant scientific continuation
compatibility. `bootstrap.lifecycle_metadata.source_identity` verifies exact
package source fingerprints by default. `fork_upgrade.compatible_producer`
allows only the declared Anemone version difference among the recorded package
versions. Coral's version is not recorded there; its source fingerprint is bound
in the producer identity. `fork_upgrade.transition` permits source changes only
for Chipiron and Anemone, so different Coral bytes fail. `recipe_transition.transition` delegates
to that same check even when `upgrade_code=True`. A Coral 0.2.0 scientific
continuation therefore cannot silently resume or use this upgrade route under
0.2.1. Historical producer and decoder contracts remain unchanged.

Any future dependency transition must be explicitly supported and qualified.
Offline actor consumption of authenticated old comparison evidence is distinct
from restoring its search runtime. The current project pins Coral 0.2.1.
Earlier actor qualification used a verified 0.2.1 override against a then-0.2.0
dependency contract; those receipts retain their original identities. No
scientific environment or producer-identity guard is altered by the actor tests
or these documents.

`ActorPolicy` already supplies independently owned, frozen scores/probabilities
on exact full action keys, canonical-to-original mapping, optional subset
normalization and model/checkpoint/policy identities. Default probabilities are
softmax(logits), with configurable temperature and uniform mixing. It samples no
actions. Live use still needs an explicitly reviewed Anemone adapter, recovered
sampling RNG, allocation/continuation choice, activation fencing and durable actor
provenance in comparison evidence, followed by authorized scientific validation.
No live rollout is connected or activated here.
