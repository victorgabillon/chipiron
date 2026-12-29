# Bootstrap through a complete second game

For the current configurable application, start with the [Bootstrap tutorials](../bootstrap/index.md).
The original objective/backend fixtures and H6 result below remain the detailed
integration reference. The historical H8 proposal is now implemented by the shared
compact engine and adversarial Nim; it no longer describes pending work.

```{toctree}
:maxdepth: 1

../bootstrap/index
```


Bootstrap coordinates a repeated interaction: search produces evidence, learning
produces candidate evaluators, comparison decides whether to activate one, and
search continues with that evaluator. Recovery must preserve the whole accepted
interaction, including candidates that lost the comparison.

Anemone owns search and propagation. Coral supplies neural architectures.
`chipiron.learning` owns numerical training mechanics; `chipiron.bootstrap` owns
shared attempts, the named bounded learning policy, immutable publication and
recovery checks. Game adapters supply rules, features, reward interpretation and
evidence codecs. There is no separate Bootstrap repository or backend registry.

![Ownership and a complete learning interaction](bootstrap_integer_flow.svg)

## Run the small example

From a checkout, use an existing Python 3.14 environment with the dependencies in
`pyproject.toml`. This command performs a bounded development witness on CPU, with
explicit Torch threads 1/1 and float32 models:

```bash
PYTHONPATH=src python -m chipiron.environments.integer_reduction.bootstrap \
  --work-dir /tmp/integer-bootstrap-demo
```

The destination must be new or empty. The example runs two learning rounds,
compares uninterrupted execution with **two fresh Python processes**, and writes
`observed.json`. It checks equality of the complete accepted recovery roots and
the next native operation/recommendation. It retains all artifacts, including the
two comparison workspaces. It neither launches Morpion workers nor imports Morpion
implementation modules.

The two child processes deliberately use different Python hash seeds. At value
two, `dec1` and `half` share the same child. Anemone 0.9.0's cached equal-key order
can inherit set iteration order, although its actual decision comparator already
uses the lexical branch name as the final tie-break. The Integer search adapter
settles that cache to the same lexical order after mutations, preserving values,
PVs and decisions while making complete checkpoints reproducible.

To inspect the boundaries yourself, use three separate commands in another empty
destination:

```bash
PYTHONPATH=src python -m chipiron.environments.integer_reduction.bootstrap \
  --work-dir /tmp/integer-steps --action first
PYTHONPATH=src python -m chipiron.environments.integer_reduction.bootstrap \
  --work-dir /tmp/integer-steps --action second
PYTHONPATH=src python -m chipiron.environments.integer_reduction.bootstrap \
  --work-dir /tmp/integer-steps --action next
```

`first` saves round one. `second` restores it, learns again and saves with a real
queued reevaluation batch. `next` cold-restores that batch, accepts it once, grows
the graph and samples the actual Anemone recommendation. The default demonstration
adds the uninterrupted control; the three manual commands do not claim that
comparison by themselves.

For the H6 comparison control, select the policy explicitly:

```bash
PYTHONPATH=src python -m chipiron.environments.integer_reduction.bootstrap \
  --backend python --profile deterministic-best-v1 \
  --work-dir /tmp/integer-python-comparison
```

The optional native consumer uses the same command, model code and application
recovery. Select an already-built extension explicitly:

```bash
# ANEMONE_SOURCE is the reviewed Anemone source checkout; use its existing build.
export ANEMONE_INTEGER_NATIVE_EXTENSION="$ANEMONE_SOURCE/bindings/python/target/release/libanemone_native_consumer.so"
PYTHONPATH=src python -m chipiron.environments.integer_reduction.bootstrap \
  --backend rust --profile deterministic-best-v1 \
  --work-dir /tmp/integer-rust-comparison
```

Missing code or an unsupported profile refuses before creating a workspace.
There is no emulation or fallback. Ordinary Python use requires no extension.
The recipe binds the actual binary SHA256 and application objective/codec contract.
Keep the same backend/profile options on each manual `first`, `second`, `next` command.
Native support is currently limited to `deterministic-best-v1`; Python retains its
ordinary sampled default. The named comparison profile consumes no recommendation
RNG draws, while each candidate continues its own training RNG.

The comparison command reads completed receipts without repeating training:

```bash
PYTHONPATH=src python -m chipiron.environments.integer_reduction.bootstrap.comparison \
  /tmp/integer-python-comparison/observed.json \
  /tmp/integer-rust-comparison/observed.json
```

The local H6 witness produces both receipts. Regression tests deliberately change
arithmetic, row order, edge order and the losing candidate's Adam identity to prove
these differences are reported separately. See the [H6 result](#h6-native-comparison-result).

### Recommendation profiles and comparison claims

The default `almost_equal_logistic` retains Anemone's actual policy: uniform
sampling among its near-equivalent best branches, with the application's saved
`Random` stream. Despite its name, its compatibility temperature field does not
implement a softmax. It consumes a draw even with one eligible branch.

The opt-in **`deterministic-best-v1`** calls Python Anemone's child-backed
`best_branch()` and consumes no recommendation draw. It retains semantic value
comparison, native stable child-ID ordering and lexical branch ties. This is a
separately named comparison policy, not a claim that deterministic native
recommendation implements AlmostEqualLogistic. Growth remains the same seeded
Uniform/all-children recipe. R's consumer must match its expansion/action order
before complete learning trajectories can be compared. Legal action enumeration
is `dec1, half`; Python's opening stack actually inserts `half, dec1`. Do not sort
rows or alias edges to conceal that difference.

The profile belongs to the accepted factory identity and search fingerprint;
changing it on restore refuses. Candidate Python/Torch RNGs, search RNG and the
application recommendation RNG remain distinct owners. Both candidates report
their before/after RNG identities alongside weights and complete Adam state.

| Claim | Evidence and limits |
| --- | --- |
| Semantic/order equivalence | `(value, steps)`, ordered observations/actions/parallel edges, slot certainty, proof status, generations and recommendations; replace only backend IDs by game identities |
| Numerical equivalence | Report exact scalar equality separately from `rtol=atol=1e-12`; tolerance does not waive target, membership or row-order differences |
| Exact learning continuation | Identical ordered training/validation rows, shared CPU float32 Coral computation, both candidates' weights/Adam/RNG and comparison results |
| Exact same-backend recovery | Each demonstration independently compares complete accepted roots after two cold processes and the next pending-update/growth/recommendation interaction |
| Checkpoint encoding | Backend-specific files and hashes; no cross-language byte equality or migration claim |

`test_integer_backend_contract.py` contains independent small expected populations,
not labels supplied to training. At offset seven, root four distinguishes returns
−9/−10 and parallel edges. Root twelve supplies the exact first Dataset order and
the frozen holdout. After five expansions, `(2,5)` has distinct parents `(3,4)`
and `(4,4)`; lowering it from 40 to −6 changes both parents and all affected
ancestors, with the root dropping from 40 to −4. Exact nodes remain unchanged,
a mixed valid/exact batch refuses atomically, and later growth uses the replacement
predictor. These assertions currently execute against Python only.

The existing detached `TrainingNodeSnapshot.metadata["search_observation_v1"]`
adds ordered `(action, child_id)` edges, legal-action completion (terminal states
are vacuously complete), direct/tree/effective certainty and direct generation.
This closes a diagnostic gap without introducing another graph or transport type.
The consumer can mutate the detached metadata without mutating native state.

## Follow one round

Integer Reduction permits decrementing a positive integer and halving an even
integer. Reaching one ends the game. Chipiron's state is **`(value, steps)`**:
steps affect the reward and therefore belong in identity and checkpoints.
The objective maximizes negative total steps. Terminals have value `-steps`.
Nonterminal direct predictions retain Anemone's existing multiplication by
`(1 / 0.99999999) ** tree_depth`.

The [search adapter](../../src/chipiron/environments/integer_reduction/bootstrap/search.py)
starts at `(12, 0)` and performs four native growth steps. This leaves 15 nodes,
including terminal, proved nonterminal and unresolved states. Native search
observations retain direct, tree and effective values and their distinct evidence.
The [row adapter](../../src/chipiron/environments/integer_reduction/bootstrap/learning.py)
selects only **proved effective values**; it never substitutes an oracle label.

The [round composition](../../src/chipiron/environments/integer_reduction/bootstrap/cycle.py)
then performs these operations:

1. Publish the immutable search source, admit Dataset work, bind its accepted
   rows and publish prepared readiness through the shared bounded transitions.
2. Freeze the proved state `(2, 3)` as the validation population. Exclude its
   identity from training in every round. The first training population has two
   other search-derived rows; the second has four. All candidates and the
   incumbent use exactly the same held-out population.
3. Admit Training with the **current individual parent references**. Train two
   Coral MLPs with linear outputs: `small` is 2–4–1, Adam rate .03, seed 72;
   `wide` is 2–6–1, Adam rate .01, seed 93. Each performs 32 updates using the
   existing shared regression batch kernel.
4. Publish and validate the **whole cohort**. Both candidates become the next
   accepted parents. Rank finite validation losses by loss then candidate name;
   reserve comparison against the current incumbent. Strict improvement promotes;
   equality retains the incumbent. The initial incumbent deliberately predicts
   +20, so an actual measured promotion is easy to inspect.
5. Switch Anemone's evaluator for future evaluations. Check that the switch alone
   leaves existing observations unchanged. Produce ordered predictions for
   unresolved frontier nodes, validate the model/source binding, and apply a
   nonempty accepted batch through Anemone's all-parent propagation. Exact values
   remain protected. The Python adapter records the applied evaluator generation;
   the application retains the model-bound batch receipt.
6. Grow the **same graph**, release consumed reader slots and save the complete
   accepted round. A historical Dataset remains evidence without remaining an
   active preparation slot.

`run_attempt` still separates admission, computation, immutable publication and
acceptance. The Integer adapter has a real exclusive ordinary owner. Its fixed
development work proof is not Morpion's managed-process resource journal. A whole
round is this recipe's durable unit; private intermediate publications do not
authorize recovery. Morpion retains its existing stage/live authorities and
accounting contracts.

## Continue and recover

The [recovery adapter](../../src/chipiron/environments/integer_reduction/bootstrap/recovery.py)
uses `accepted.json` as its sole root. Before replacing it, it synchronizes the
native checkpoint and verifies the closure of accepted artifacts. Recovery binds:

- Game, codec, objective, backend, source bytes, dependencies and numerical recipe.
- Native graph, child/parent ordering, selector state and search RNG streams.
- Incumbent, both candidates' weights, Adam moments/counters and independent
  Python/Torch RNG states; immutable rows, split and candidate parent references.
- Continuous records, comparison evidence, queued/applied update identities and
  the separate recommendation RNG.

Round two verifies each candidate's **pre-update** weights, all Adam slots and
step count against its own accepted parent. Both continue from step 32 to step
64, including `wide`, which lost both observed comparisons. Morpion's existing
round-seed-reset policy remains unchanged; Integer explicitly continues its own
candidate RNG streams.

Foreign recipes, changed rows, stale parents/incumbents, missing Adam, duplicate
updates and incomplete closures refuse. An interrupted publication leaves the
previous complete root authoritative. Any failed or uncertain save fences the
in-memory owner; cold recovery verifies whichever complete root is present.
Published but unaccepted objects are never discovered as substitute parents.

The second cut deliberately contains a pending batch. After restoring, the witness
applies that batch, grows to 28 nodes and recommends `half`, exactly matching the
uninterrupted control. This is native graph continuation, not a fresh search after
loading a network.

## Observe scientific correctness

The independent [diagnostic oracle](../../src/chipiron/environments/integer_reduction/bootstrap/evaluation.py)
uses `d(1)=0`, `d(n)=1+min(d(n-1), d(n/2) for even n)` and
`V(n,s)=-(s+d(n))`. Training, candidate ranking and promotion do not import it.
Known completed paths supply lower bounds on negative return; `-s` supplies an
upper bound. Exact search values supply singleton bounds.

One deterministic local observation with the pinned CPU dependencies:

| Quantity | Round one | Round two |
| --- | ---: | ---: |
| Incumbent held-out MSE | 576 | 0.0572393 |
| Selected candidate (`small`) MSE | 0.0572393 | 0.0122340 |
| Other candidate (`wide`) MSE | 0.1376055 | 0.0138691 |
| Both Adam counters after Training | 32 | 64 |
| Accepted predictions / affected ancestors | 4 / 8 | 4 / 11 |
| Root backup before → after reevaluation | ≈20 → −4 | −4 → −4 |
| Nodes after continued Growth | 20 | 24 |
| Recommendation before → after activation | `dec1` → `dec1` | `half` → `half` |
| Recommendation after reevaluation and Growth | `half` | `half` |

The final independent check also reports a limitation: at `(12,0)` the new network
predicts about **−7.3467**, while the optimum is **−4**, an absolute error of
**3.3467**. It violates the known feasible-return lower bound of −4. The stored
old direct root prediction is still +20, while the effective search value is −4;
that value is not yet a proof that every alternative is solved. Search nevertheless
recommends the oracle-optimal `half` action. These distinct quantities are useful
diagnostics, not evidence of general learning improvement from a tiny holdout.

## What is actually shared

| Shared production operation | Existing Morpion consumer |
| --- | --- |
| Exact exported-target selection | `learning/target_policy.py` retains its policy/confidence adapter |
| Named bounded records and transitions | `continuous_contract.py` / `continuous_transitions.py` retain historical imports |
| Immutable proposal publication, active slot closure, prepared reader roots | `continuous_publication.py`; PR199 retirement remains local |
| Weight identity, Adam restoration, step counting and deterministic candidate ranking | Candidate `training/continuation.py`, `cycle_training.py`, `training_publication.py` |
| Admitted compute/publish/accept and verified result bytes | `training_publication.py` and Worker result resolution |
| Artifact stat fences and complete file-closure checks | `generation_publication_io.py`, `worker_result_io.check_declared_closure` |

Core coordination remains Torch-free. Morpion's exact flat/relational inventory,
configuration validator and historical wire formats remain local. The shared
`bounded_continuous_v1` policy retains its six slots, freshness/debt limits,
coalescing, stale-result checks and tie behavior; it is not a universal scheduler.
Compatibility names have current configuration, publication and recovery callers.

The focused regressions are in `tests/bootstrap/test_integer_cycle.py`,
`test_integer_observations.py`, `test_integer_candidates.py` and
`test_bounded_coordination.py`. Existing Morpion four-round retirement, cold-cut,
continuation and refusal tests still exercise the production consumers. Local
source checks are not installed-wheel or hosted NORMAL/FULL qualification.

## Add another game, or a native backend

Start with the existing Valanga/Atomheart rules and state identity, then declare
the reward, objective, target eligibility, feature encoding and codec. Compose
Anemone search and Coral models; reuse the shared transitions and numerical
operations. Prove one learning round and its refusal boundary, then a second
own-parent round and cold continuation. Keep game evidence and semantic closure
validation in the adapter. Do not copy the Integer fixed population or max-value
proof interpretation into an adversarial recipe.

### The ordinary backend contract

The [search contract](../../src/chipiron/bootstrap/search_backend.py) separates
construction from use. `fresh(root, backend=IntegerSearch)` and
`restore(root, backend=IntegerSearch)` select one explicit factory. The factory
identity is part of the accepted recipe; restoration cannot silently select a
different implementation. There is no backend registry or automatic fallback.

| Application-facing operation | Backend responsibility |
| --- | --- |
| `grow(steps)` | Bounded search, evaluation and propagation on its one graph |
| `observe(limit=...)` | Detached complete observations; refuse overflow, never truncate a Dataset silently |
| `prediction_inputs(limit=...)` | An ordered bounded window of unresolved inputs |
| `switch(predict)` / `generation` | Future-only scalar predictor replacement and explicit evaluator generation |
| `apply(updates)` | Whole-batch validation followed by native mutation and all-parent propagation |
| `recommendation(rng)` | An actual game action using the declared recommendation stream |
| `fingerprint()` / `save(directory)` | Complete continuation identity and native-owned recovery files |

The existing Anemone `TrainingNodeSnapshot` and `NodeValueUpdate` records are
reused as detached transport values. They are not Python node objects or another
authoritative graph. The shared protocol module imports neither the Python search
implementation nor Torch at runtime. The game owns interpretation of input payloads,
feature construction, raw scalar prediction and the depth transform. The ordinary
loop owns model/source-bound admission and one-use update receipts. The backend
owns lookup, exact-value protection, propagation, selection and native persistence.

Integer recovery no longer indexes Python's checkpoint dictionary to find an
evaluator version. It checks the public generation and authenticates opaque native
files through the shared closure mechanism. Its fingerprint covers the complete
backend continuation state; it is stronger than comparing only exported values.
The two-round witness still checks complete accepted roots and the next operation.
Morpion's existing live runtime capabilities and worker ownership remain unchanged.

### Integer objective compatibility

`tests/bootstrap/test_integer_objective.py` exercises these cases using actual
Python Anemone search, Atomheart-backed transitions and native cold recovery:

| Witness | Required interpretation |
| --- | --- |
| `4 → 2 → 1` versus `4 → 3 → 2 → 1` | Returns −2 and −3 at initial step zero |
| Integer 2 reached after one or two steps | Distinct `(value, steps)` identities |
| Both actions from `(2, s)` | The same `(1, s+1)` child, retaining both action edges |
| Initial step offset 7 | The two returns become −9 and −10; tree depth still starts at zero |
| Cold restore | Same terminal scores, proved root value, graph fingerprint and optimal `half` recommendation |

Rust Atomheart's `integer_reduction::State` stores the positive integer. Its simple
constant-reward reference remains unchanged. The optional native consumer wraps
that state with accumulated steps, delegates legal moves/transitions to Atomheart,
and maximizes terminal `-steps`. Identity and the explicit codec retain both values;
root depth zero does not discard an initial step offset.

`native_search.py` implements H's existing `SearchBackend`/`SearchFactory` contract.
One native Anemone graph owns Uniform selection, parallel edges, all-parent backup
and settled snapshots. Ordered float64 predictions are scaled exactly once by the
existing Python score function before crossing the bridge. Accepted reevaluation
scores are already scaled. Model switching preserves old values. Exact effective
values reject patches atomically. Terminal birth generations are small consumer
annotations; native terminals remain distinguished from neural predictions.

The native binary and objective/profile enter the accepted application recipe.
Immutable application recovery still owns candidate weights, individual Adam/RNG,
queued updates and acceptance. Stable restored node IDs rebind authenticated queued
application updates to the fresh graph epoch; foreign public epochs are rejected.
No alternate Bootstrap, second graph or Python node reconstruction is introduced.
Snapshots and fingerprints remain backend-specific; cross-language migration is
outside this contract. The native diagnostic ancestor recomputation count is `None`
(the existing protocol permits it); regression tests verify actual ancestor values.

Anemone's `docs/native_consumer.md` and dynamic-evaluation/learning-interface
specifications define the native owner contract. Native restore creates a fresh
public epoch: old handles/tickets are invalid.
A future queue adapter must bind or refuse restored proposals deliberately, rather
than assuming Python string node IDs and native handles have identical lifetime.
Native pending evaluation blocks snapshots; scientific cuts must settle that work.
Native exact-effective-value protection is stricter than some Python direct-slot
refresh paths. Population ordering, score scaling, ties, feature schemas and RNG
equivalence need explicit consumer fixtures; cross-backend checkpoint migration
and bitwise parity are not established.

The Python alias-cache normalization above is another concrete backend boundary:
native decision order and serialized cache order must agree for equivalent actions.
It is confined to the Integer adapter; the frozen Anemone installation is unchanged.

The Integer composition confines native graph access to `search.py`. Morpion still
reaches through Python graph objects in `live_inputs.py`, `live_growth.py` and
`live_recovery.py`; `runtime/reevaluation_patching.py` uses a private node lookup.
Its existing runtime capabilities also retain Morpion configuration/patch types.
The smallest next integration is an immutable observation window and ordered
prediction/update boundary behind the existing Morpion runner, with model and
source bindings verified against both real adapters. Its next consumer should be
R's native ticket interface. No Rust bindings, replacement search engine, live
barrier extraction or speculative registry is included here.

## Remaining coupling and the next useful extraction

A source inventory of the reviewed H1–H4 tree `e32b263a` counts physical Python
lines, including documentation; these are size indicators, not complexity or
performance measurements. Morpion's Bootstrap spans **215 modules / 96,379 lines**.
The two compatibility modules
for continuous records/transitions total only **128 lines**; their **2,025 lines**
of policy implementation now serve both applications from the shared package.
The remaining Morpion directory is not all game logic.

| Responsibility | Why it remains / next treatment |
| --- | --- |
| Game rules, geometric frames, flat/relational features, certificates and actor evidence | Legitimately game/scientific-recipe specific |
| Attempts, bounded coordination, target-slot selection, Adam mechanics, ranking and immutable closure | Shared production mechanisms already used by both games |
| Python node traversal, exact-value caches, evaluator hooks and checkpoint codecs | Backend implementation; retain behind the existing runtime owner |
| Live lease/resource journals, EMA observation lineage, barriers and recovery roots | Execution/scientific guarantees, not intrinsically Morpion rules; extract only with a real matching consumer |
| Direct node collections in input preparation and recovery | Accidental consumer coupling to Python implementation |

For example, `live_inputs.py`, `live_growth.py` and `live_recovery.py` contain
six `scientific_runtime()` accesses plus native traversal/snapshot calls. The
3,306-line Python runner has ten `.tree` and six `.tree_manager` accesses; the
215-line reevaluation adapter has two private node lookups. These AST counts
identify seams, not a request to eliminate necessary backend internals.

**Recommended H7:** put one source-owned immutable observation window behind the
existing Morpion runner and use it in Dataset/reevaluation preparation. Preserve
ordered IDs, target certificates, creation/origin evidence and source revision;
keep its lifetime under Growth's existing ownership. This removes caller knowledge
of native nodes from two actual preparation paths without duplicating a graph or
moving EMA/resource authority. Integrate the Rust Integer owner and its two-round
parity witness before generalizing live recovery or replacing the Morpion backend.

R's local Morpion shadow adapter already maps the same operations: `grow`,
`observe`, future-only `activate`, accepted `patch`, and native `save/restore`.
Keep its production Python runner, model loading, EMA arithmetic, origin ledger and
application receipts as their existing authorities. Its native peer accepts the
already accepted binary64 patch operands; it must not apply EMA or depth scaling
again. Its pending request/apply loop belongs inside bounded `grow`, while settled
observation/update operations map to the ordinary boundary above. Different game
patch records need translation, not a competing Bootstrap coordinator.

The shadow's direct native lookup for proposed inputs is the concrete next
consumer of an ordered detached window. Before promoting that interface, include
physical game frame, source revision, evaluator generation and creation/origin
evidence. The Integer snapshot metadata is useful diagnostic evidence, but is not
a substitute for Morpion's authenticated lineage or live ownership lease. No
production Morpion/B3 extraction is included in H7.

At the original H7 review, Integer still embedded the `(value, steps)` row shape, two-feature Coral MLP
construction, fixed `(2,3)` holdout, two-round limits, source-file recipe hashing,
and `pipeline/prepared_inputs_v1` path spelling. Model construction removes the
MLP's final activation to support negative returns. These are explicit example
choices, not yet a general game recipe. The real third consumer below would justify
small injected row/feature/holdout/model/recipe functions. It does not justify a
registry, a second graph, a new storage service or generalizing live recovery now.

## Historical H8 proposal: now implemented

The [Nim tutorial](../bootstrap/nim.md) and [shared architecture](../bootstrap/architecture.md)
describe the implemented application. The proposal below records its original
scientific choices; its closing sequencing restriction has been superseded.

Recommend **`nim-fixed-white-v1`** using Atomheart's existing single-pile Nim and
Anemone's existing minimax implementation. State identity is `(stones, turn)`;
actions remove one, two or three stones in that order when legal, alternate turns,
and taking the last stone wins. Depth is metadata, not part of game identity.
White maximizes and Black minimizes one fixed-White scalar. A White win is +1;
a Black win is −1. Thus `(0, White)` is −1 and `(0, Black)` is +1. Explicitly
override the default side-to-move terminal projection; never negate values again
during backup and never introduce an Integer-style step penalty.

Start with the existing two Coral candidates, MSE/Adam, independent candidate
histories and accepted comparison/recovery machinery. Proposed features are
`[stones / 12, +1 for White or -1 for Black]` with a linear output. Targets are
only proved exported **effective** fixed-White ±1 values, preserving state,
membership, order, certainty and provenance. Freeze a deterministic nonterminal
holdout from the first proved export, exclude its complete `(stones, turn)`
identity thereafter, and refuse empty train/validation splits. The independent
oracle remains outside data preparation and training.

For this first profile retain the existing nonterminal depth transform explicitly,
once during both growth and reevaluation. Terminal and proved targets stay
unscaled. The tradeoff is a small depth bias in estimates; a neutral transform
would be a separately named profile with an explicit Anemone configuration boundary,
not a silent arithmetic change. Use the named deterministic recommendation profile
for controlled comparison and declare the exact action/child tie order.

Proofs must retain structured outcomes. A network output numerically equal to ±1
is still `ESTIMATE`. Terminal states are `TERMINAL`; solved nonterminals are
`FORCED`. One certified winning child proves a win for the mover even before all
actions open. Proving a loss requires complete legal-action coverage and exact
children. Never inherit a child's terminal status at its parent. Preserve winner
metadata during observation, activation and recovery; never parse a display label
as a proof or allow learned updates to overwrite an exact effective value.

An independent exhaustive oracle should operate only on integers and two turn
labels, importing neither game dynamics, search nor training:

```text
U(0, White) = -1                    U(0, Black) = +1
U(n, White) = max U(n-a, Black)     U(n, Black) = min U(n-a, White)
              a in 1..min(3,n)                  a in 1..min(3,n)
```

Enumerate every `0..12` state for both starters and retain the whole optimal-action
set; divisibility by four is a separate sanity check. Acceptance must cover:

- Both terminal signs, ordered actions and opposite-turn state distinction.
- At three stones, taking three alone proves an incomplete winning parent;
  at four stones, one losing child cannot prove a loss, for both turns.
- Equal estimates never manufacture proofs or an undeclared depth tie rule.
- Shared `(4, White)` reached from `(8, White)` through `1,3` and `3,1`:
  increases and decreases propagate through both parents.
- Exact targets, membership and row order checked against the oracle;
  two complete learning rounds preserve each losing candidate's Adam and RNG.
- Future-only replacement, pending application reevaluation across cold recovery,
  continued search and an oracle-optimal recommendation.
- Separate same-backend exact continuation, cross-backend semantic/numerical
  equivalence and backend-specific checkpoint encoding.

Implement H8 only after the real Rust Integer consumer passes the complete H6
comparison. Integration recommendation: merge the independently useful H5 boundary,
retain H6/H7 locally until that evidence exists, and leave production Rust activation
and Morpion recovery with their current owners. No Nim source or dependency release
is part of this proposal; Parsley changes are not a prerequisite.

### H6 native comparison result

The locally reviewed witness uses Chipiron `4743d1d4` (including H's preserved
`27aa4f79`) and Anemone `3e7f7b0`. `search_backend.py`, the independent Python
objective/order fixtures, `comparison.py` and the learning/cold-process demonstration
are unchanged from H's reference. The same comparison command reports:

- Identical semantic observations, ordering, direct/tree/effective values,
  certainty, proof targets, parallel edges and generations; maximum numerical
  difference **0.0** across both rounds and the next interaction.
- Both real Coral/PyTorch candidates retain distinct weights, Adam histories and
  RNG streams. Each performs **32 → 64** Adam steps; the losing candidate continues
  its own prior weights and optimizer, never the winner's. Training populations
  grow from two to four rows with the same held-out position.
- Both model comparisons promote the same candidate. Each backend's two separate
  cold processes reproduce the **complete** application recovery roots: one repeats
  round-two learning, the other applies the saved learned update and grows again.
  The next update accepts three saved predictions (numerically unchanged on this
  final replay), then continues Growth; both recommend `half`. The preceding
  learned-model reevaluations are nonzero.
- Graph populations are 20 after round one and 24 after round two. Separate
  independent fixtures cover root `(4, 7)`, returns −9/−10, shared-child decreases,
  exact-value refusal and three subsequent restored expansions.

The receipt is `h6-comparison.json` beside the two `h6-4743d1d4-*` development
outputs in the existing R evidence holder. The two commands took 11.23/11.04 seconds
including imports, training, writes and both cold children; this tiny single-run
fixture is correctness evidence, **not a speedup benchmark**. Four native Rust
regressions, three focused Python bridge/refusal tests and the standard-library-only
bridge smoke passed. The optional smoke needs neither Torch nor Python Anemone.

This is a bounded development recipe, limited to 512 nodes, 256 total edges and
4 MiB native snapshots. It does not activate a production backend, reproduce live
Morpion durability, generalize candidate populations or authorize Nim/H8. Existing
Python APIs/defaults and the independently releasable Anemone 0.9.1 candidate remain
unchanged. R21–R23 Morpion candidates are preserved on their separate branches.
