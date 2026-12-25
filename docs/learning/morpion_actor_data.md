# Offline Morpion actor corpus

`chipiron.environments.morpion.learning.actor_data.load_actor_dataset(work_dir,
state, selection=...)` consumes the authenticated
[`iter_action_history` reader](../../src/chipiron/environments/morpion/bootstrap/action_comparison_publication.py)
introduced by PR #174. This is the single ancestry reader for the adapter.
See the [Morpion glossary](../../GLOSSARY.md) for event and pair terminology.

The reader composes sealed ancestor evidence and local committed increments.
Imported observation IDs and run/source/policy provenance are preserved. Distinct
native observation IDs may legitimately repeat the same canonical parent,
actions, policies and achieved returns. Duplicate observation identities are
rejected across the complete history, including incomplete events and when
sampling limits are zero. Authentication failures propagate; an invalid suffix
cannot produce a usable prefix dataset.

The existing canonical-parent membership rule and native pair sampler run over
the complete history. Membership is decided before per-partition sampling, so
parents cannot leak across training and validation through ancestry, generation,
policy changes or rooted D4 equivalents. Empty partitions remain inspectable;
`dataset.require_training_ready()` rejects them without moving parent groups.

Only native admissible completed same-event pairs supply labels. Returns remain
the achieved terminal move counts, without value predictions or backed-up scores.
Ties remain completed pairs. Raw incomplete, interrupted and tied observations
remain available in `dataset.chunks` and native diagnostic reports. No pair is
formed between independently measured events.

Each `ActorExample` retains its pair, immutable chunk digest, original run and
source identity. Its `legal_actions` contains the complete full-action inventory
in the canonical parent frame, including unobserved legal actions. The selected
indices use full four-integer actions, preserving missing-slot geometry and
distinct actions that share a new point. `parent_state()` replays the compact
anchor on demand, without reconstructing a search graph.

The dataset manifest binds the descendant publication head, every ancestor/local
chunk digest, native observation IDs, split/sampling settings and selected pair
IDs. Recorded allocation, continuation, model-artifact and inference-policy
identities remain in the native observations and are covered by chunk hashes.
Absent historical provenance is never invented.

The offline scoring head, objective, optimizer, checkpoints and frozen inference
interface are implemented; see [training](morpion_actor_training.md). Their
implementation does not establish a trained scientific policy.
[Live rollout integration](morpion_actor_live_rollouts.md) remains future work;
loading this corpus neither activates collection nor trains or activates an actor.
