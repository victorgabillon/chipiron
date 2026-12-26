# Independent fork of a quiescent managed run

`chipiron-bootstrap fork` prepares a new folder from one positively closed,
fully settled, compatible managed parent. It does not start workers.

```sh
chipiron-bootstrap fork --from runs/parent --to runs/child \
  --max-elapsed-seconds 1800 --max-tree-nodes 5000 --dry-run
chipiron-bootstrap fork --from runs/parent --to runs/child \
  --max-elapsed-seconds 1800 --max-tree-nodes 5000 --expect-plan DIGEST
```

The preview reads bounded metadata and file identities. It loads no checkpoint or
tensors, writes no parent files and reserves no future cut. Execution recaptures
the cut under existing monitor/Growth owners and lifetime pins. The parent must
use this same fork-capable build, dependency identities and saved execution profile,
publication-v3/evaluator-contract, atomic Reevaluation, fenced Dataset and durable
Training, with continue-weights/continue-Adam. There is no historical migration or
cross-boot recovery. Active, failed, uncertain, unlaunched and unsettled parents
refuse. New v3 publications durably prepare their stable lifetime pins before
visibility, including terminal heads without a first reader. Fork still requires
existing pins and never repairs missing ones in a stopped source. Even an expired claim, unresolved publication stage, reserved learning
window, pending patch or activation request requires ordinary recovery first.

The child retains the entire committed search state, search/rollout RNG and
certificates, the separately committed incumbent, and each name's latest accepted
weights and Adam. If the parent is a fork, an otherwise unresolved name uses its
verified local imported seed. Never-trained names remain explicit `None`. Ancestor
paths survive only as opaque origin evidence; operational paths resolve locally.
All copies use independent inodes. No Dataset row archive or old input cache is
imported: ordinary destination Dataset work regenerates current local data.

Generation numbering, workspace/producer/epoch, learning windows, patch receipts
and native authority start afresh. The explicit finite time budget starts with zero
consumption; the absolute node goal must exceed the retained node count. Other
scientific settings and resource caps inherit. The parent stays unchanged, including
its terminal node cap. A native node stop can mean either `maximum_unique_nodes`
(the cap is reached) or `next_complete_expansion_exceeds_unique_node_budget`
(the next whole expansion would cross it). Both require bound committed counts and
an explicitly larger destination goal; their original reasons remain distinct. New local generation seeds use the existing rule; an identical
future suffix to parent resume is not promised.

Training admissions use schema3 to bind `fork_origin_v1`; schemas1/2 remain unchanged
for existing runs. The normal continuation primitive loads imported weights/Adam.
A real local acceptance supersedes an imported parent per name, including losing
candidates. The resolver preserves other names if resolving a subset; this feature
does not enable restricted continual rounds, which remain forbidden by the existing
configuration contract. All origin evidence and seed bundles are permanent retention
roots in this first slice, even after supersession. The rolling report and offline
continual audit validate and label the origin separately from local acceptances.

Preparation uses a private sibling stage bound to the intended final canonical root.
The stage cannot execute as a normal managed workspace. A fresh owned process uses
the existing cold loader, checkpoint writer and genesis publisher; it performs no
growth or training. Its inherited destination lease and parent-death signal protect
against an orphan writer. The coordinator kills/reaps its private group before
releasing source owners/pins. A positive verified inventory marker precedes fsync and
atomic no-replace publication. Normal `start --work-dir runs/child ...` is a separate
operator action after publication.

Preparation has file/metadata limits and finite read/output estimates, with inherited
wall/RSS/scratch/workspace/free-space/RAM limits checked during copying and helper
execution. Live owned-output size sampling tolerates disappearing temporary names
during atomic export renames. Links, special files, missing roots, IO errors and
file-count overflow still fail; final closure verification stays strict after the
helper is reaped. Estimates are admission reservations, not a proof every size will fit.
Unsupported oversized closures refuse. A hard failure preserves bounded labeled
stage evidence and never repairs the parent or replaces a foreign target. One exact
retry may quarantine an owned incomplete attempt; its original monotonic deadline
and conservative previous read reservation carry forward. A second incomplete retry
refuses. A validated stage can be reverified and published without repeating genesis, within
the original deadline and remaining one-retry read reservation.
An exact expected plan can acknowledge a published fork and finish directory durability
even after child progress or parent removal. Directory existence alone is insufficient.

CPU `strict_math` with Torch1/1 is the numerical acceptance fixture. AMD installation
identity checks do not establish AMD numerical replay. Broader validation and independent
review remain required before integration.

## Explicit compatible code upgrade

`fork --upgrade-code` prepares a continuation on a compatible newer installed
Chipiron/Anemone build. It uses the same bounded copy, source ownership, private
helper, atomic publication and expected-plan mechanism described above:

```sh
chipiron-bootstrap fork --from runs/parent --to runs/continued \
  --upgrade-code --max-elapsed-seconds 36000 --max-tree-nodes 500000 --dry-run
# Review the plan, then repeat without --dry-run, adding --expect-plan DIGEST.
```

The current decoder contract admits Anemone 0.6.0, 0.7.0, 0.8.0 or 0.9.0 source
identities against the exact 0.9.0 producer, only with identical state codec/value
serialization API identities. The earlier 0.6-to-0.7 acceptance remains historical
evidence; it does not qualify a transition across Torch or Coral releases.
Python, Torch, numerical profile, atomheart, Coral, Valanga and Parsley identities
must still match. Unknown formats
or decoder changes need a separately implemented migration. Ordinary resume/fork
still require exact source identities; this option is not a force flag.

The existing tree, native search/rollout RNG, values, certificates, incumbent and
each candidate's own accepted weights/Adam are retained. The scientific recipe,
including model architectures and EMA coefficient, is inherited. New defaults do
not silently reinterpret an already trained model. The explicit new time/node
allowances belong to the child; the parent's consumed budget is never rewritten.

Prediction-tracked/model-only and EMA runs retain their complete current origin
map and original write events. The copied source head, preceding sealed
descriptors, model pins and accepted patch evidence authenticate these assignments.
Local creation coordinates restart at one, while imported prediction events keep
their original generations, producer/config identities and observation counts.
No reevaluation or training runs during the transition. Future births/patches are
attributed to the new producer. A changed imported node value or origin refuses.
Imports are bound to `genesis/fork/origin.json` and may have up to eight ancestry
levels. Their evidence remains a permanent retention root.

A positively finalized stop can be used after reboot on the same host/PID
namespace. A crash without verified shutdown remains blocked. With this explicit
upgrade, unaccepted work need not be settled: pending jobs, deadlines, temporary
weights and caches stay in the unchanged parent and are regenerated locally from
committed state. They are never presented as accepted training. This original
exact-recipe code-upgrade contract still refuses selective sources; the explicit
recipe transition below supplies their comparison-history import contract.

## Explicit training and collection changes

The existing fork accepts two independent, composable options:

```sh
chipiron-bootstrap fork --from runs/parent --to runs/descendant \
  --upgrade-code --training-batch-size 8 \
  --selective-rollouts --allocation-seed-material 41 \
  --max-elapsed-seconds 1800 --max-tree-nodes 10000 --dry-run
# Review the resolved candidate changes and allocation seed; then repeat with
# --expect-plan DIGEST instead of --dry-run. Starting a run is a separate action.
```

Omit either recipe option to inherit that part of the persisted configuration.
Without either option, the previous exact-recipe fork behavior is unchanged.
`--upgrade-code` remains independently necessary when installed Chipiron/Anemone
sources differ. Coral, Python, Torch and other protected dependencies still must
match. Coral 0.2.1 requires a future explicitly qualified code transition; this
feature does not authorize that dependency upgrade or relax ordinary resume.

`--training-batch-size` patches every saved evaluator specification by its exact
name. It preserves architectures, features, learning rates, epochs, weights and
each candidate's own Adam history. It never rebuilds a family from current
presets. The preview lists every before/after batch size, including unchanged
values. Learning-rate and epoch controls are not implemented.

`--selective-rollouts` admits only an ordinary rollout source with both native
search and continuation RNG states. It keeps Linoo/ALL_CHILDREN and enables the
qualified uniform allocator without replacement, up to two distinct initials,
random legal prefer-openable continuation, at most 128 extra decisions and
continuation through existing nodes. Native shared budgets and stopping remain
authoritative. The allocation seed is derived deterministically from the sealed
parent cut, collection recipe and explicit integer seed material. Training
options, destination, timestamps and process IDs do not affect it.

The new `scientific_recipe_transition_v1` contract preserves the authenticated
original checkpoint and proves the precise permitted delta before importing
prediction origins. Only the private input's allocation RNG, metadata shard
reference and selective policy envelope change. All graph/value/selector shards,
existing RNG streams, incumbent, EMA and original prediction events remain
unchanged. A small retained proof binds the original and derived checkpoint and
before/after RNG identities; later origin reads independently verify it against
the retained sealed source. Normal restoration uses the saved allocation state,
never the transition initializer. A training-only fork of an already selective
source preserves its advanced allocation stream exactly. Replacing an existing
selective policy or transitioning back to ordinary is not supported.

Accepted checkpoint values are preserved even when parent queue acknowledgement
was interrupted. Unaccepted queue packets and operational jobs remain in the
parent; the descendant starts fresh native authority and regenerates local work.
No old queue packet is imported or relabelled as local acceptance.

`action_comparison_publication.iter_action_history(work_dir, state)` composes
authenticated ancestor chunks and local committed chunks. It retains original
observation/run/policy identities, including evidence whose tree payload was
retired. The new selective genesis has an empty local chunk with a fresh stable
run identity and no local predecessor. Repeated canonical parent/actions are
legitimate new measurements; duplicate observation IDs are rejected. The existing
`iter_committed_action_chunks` continues to read the local publication chain.
Allocation and continuation policy identities remain distinct; evaluator artifact
identity in the source is not an actor allocation-model identity. Actor learning
and refresh remain separate work.

The cross-release acceptance test uses `MORPION_UPGRADE_BASELINE_PYTHON` to create
a small real 0.6 parent with trained candidates and EMA, then checks exact tree/RNG,
origin and bundle continuity, subsequent training, a second upgrade and corruption
refusal. It must run against the installed candidate before a long continuation.
