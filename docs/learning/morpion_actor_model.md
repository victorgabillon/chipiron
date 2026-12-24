# Offline Morpion actor core

The actor uses `algorhino-coral==0.2.1` and its public `encode_entities` API.
It is independent of every evaluator and has no live bootstrap registration.
This increment supplies representation, scoring, loss and one-batch Adam updates.
Corpus authentication is owned by `actor_data.load_actor_dataset` and native
`iter_action_history`, including complete continuation ancestry.

## Representation and scoring

`prepare_actor_position(state, expected_actions=..., max_tokens=...)` reuses the
Transformer-v1 token/relation converter. For training, use an authenticated
`ActorExample.parent_state()` and `ActorExample.legal_actions`. The result orders
all full legal action tuples lexicographically. Missing actions, duplicate
evidence actions and capacity truncation are errors. Increasing token capacity
is an explicit representation setting; legacy evaluator conversion is unchanged.

`collate_actor_positions` pads entity features with zero, relation triples with
type zero and action indices with -1. Its `ActorBatch.action_mask` identifies
real actions. Exact action tuples remain available in `batch.actions`. Move the
batch tensors together with `batch.to(device)`.

`MorpionTransformerActor` constructs a fresh encoder using the existing Morpion
model factory, defaulting to Transformer-v1 (25 features, d_model 64, four heads,
two layers, feedforward 256, dropout zero, 16 relation types, bias scale 0.25).
Explicit architecture dimensions and token capacity are supported; alternative
representation features and value-target transforms are rejected in this version.

Its shared `Linear(d_model, 1, bias=False)` scores contextual MOVE entities.
`forward(tokens, relations, move_indices)` accepts unbatched or batched inputs
and returns unconstrained `[A]` or `[B,A]` logits. Indices refer to original input
entities: Coral excludes its internal learned value token from this public API.
Padding receives -inf. Only valid MOVE entities may be indexed, and duplicate
indices are rejected. The learned value token remains part of contextual encoding;
the unused scalar `value_head` is frozen and excluded from optimization.

`actor_probabilities(logits, mask, temperature=...)` is optional and separate
from training loss. Temperature must be finite and positive. Terminal rows
produce all-zero/empty distributions. Padding is never selected or normalized.
The separately documented `ActorPolicy` supplies inference identities; no live
rollout integration is registered.

## Achieved-return objective and optimizer

`actor_pairwise_loss(pair_logits, returns, weighting="gap", reduction="mean")`
uses only the two selected achieved terminal returns. It computes
`abs(Ra-Rb) * softplus(-sign(Ra-Rb) * (za-zb))` in float64. Integer subtraction
precedes floating conversion so both int64 overflow and adjacent large-integer
precision loss are avoided. Nonfinite inputs, margins and losses are rejected.

Mean divides by all completed pairs, including ties. Ties have exactly zero loss
and gradient. `none` and `sum` reductions and `unit` weighting are explicit
alternatives. A mean over zero pairs is an error. Unobserved actions have no
direct target penalty; shared encoder parameters can still couple their logits.

`make_actor_optimizer` creates fresh Adam state from exactly the actor's trainable
parameters. `train_actor_pair_batch` validates two distinct legal action indices
per parent, gathers those logits, and reuses the shared backward/step helper.
All-tie batches clear stale gradients but skip backward and Adam.step entirely,
preserving parameters, optimizer moments and step counts even with weight decay.
The caller owns model mode, RNG, scheduling and checkpoint persistence. Forward
still runs for ties, so a nonzero dropout configuration may consume RNG.

The focused fixtures use synthetic preferences only. They cover complete legal
mapping under all D4 symmetries, shared-dot actions, padding/permutation, public
entity alignment, nonzero relation biases, gradients, extreme returns/logits,
optimizer ownership, ties after populated Adam moments and independent serialized
weight/Adam restoration. Durable bundles, sampler/RNG recovery, best-validation
selection, metrics, policy provenance and the offline command are described in
the companion checkpoint, training and interface documents. See also
[initialization and experimental boundaries](morpion_actor_initialization.md).
No scientific training or policy activation is performed.
