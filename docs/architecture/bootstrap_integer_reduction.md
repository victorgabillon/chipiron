# Bootstrap through a complete second game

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

The inspected Rust Atomheart `integer_reduction::State` stores only the positive
integer. Anemone's controlled reference supplies constant terminal reward +1.
That reference is **not this learning objective**. The requested R-owned consumer
must carry accumulated steps in an application state/codec, delegate legal moves
to the existing game, and use terminal score `-steps`. This preserves Atomheart's
existing game. Recovery must bind the application objective and initial offset;
deriving reward solely from native tree depth would lose nonzero offsets.

The optional binding at Anemone's reviewed local source
`48e69be8e496d2fbb38891d17a6eceac5a64f56a` exposes `MorpionSearch`, not an Integer
owner. Consequently there is currently no runnable Rust **Integer Bootstrap**
command in this guide. R owns the bridge extension; Chipiron does not implement a
competing bridge. The minimum request is an Integer owner with the operations
above, complete state/step observations, ordered predictions, settled snapshot
restore and model-generation binding. Python model/training/publication code is
already selected independently of the search factory.
The bridge owner's review confirms this application-specific state/objective and
the required path, alias and offset witnesses as the missing native consumer.
That adapter must also bind its actual native artifact and objective/codec identity
in the accepted recipe; a backend name alone does not establish source identity.

The Python objective witnesses and complete learning continuation pass. Cross-backend
Dataset ordering, labels, selected candidates, weights/actual Adam tensors, RNG,
graph continuation and the next complete learning interaction remain unverified
until that owner is available. First compare controlled work with identical model
initialization, populations and numerical settings. Independent selectors/RNG
algorithms need not make identical choices; numerical tolerance or a decision tape
must never be reported as bitwise autonomous trajectory equivalence. Cross-backend
checkpoint migration is outside this contract.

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

Nim is then a useful third application: it would test two-player minimax, side-to-move
identity, terminal winner semantics and perspective-sensitive targets that the two
maximization applications do not exercise. Declare a fixed-player or side-to-move
value convention first, test both turns with an independent exhaustive oracle, and
reuse the same candidate/publication/recovery cycle. No third game is implemented
as part of this work, and Parsley 0.4 is not a prerequisite for this explicit typed
composition.
