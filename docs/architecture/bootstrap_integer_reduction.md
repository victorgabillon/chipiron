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

The Rust assessment was checked against Anemone's R9–R11 source
`7d88e18af4563d6c5f6ecfc925241919d878d300`, specifically
`specs/dynamic-evaluation-v1.md`, `specs/learning-interfaces-v1.md` and
`docs/native_rust.md`. The two specifications are unchanged in the subsequent
R9–R11 merge `62eafe095b24d7f7b2a8cedf9481448945243c72`; the guide only changes a
code-fence annotation. This is not the installed Python 0.9.0 backend used above.

| Required operation | Concrete future native boundary |
| --- | --- |
| Bounded growth | Existing native expansion with application work/resource bounds |
| Immutable learning observations | Settled node/edge views, explicit source revision and separate direct/tree/effective/certificate fields |
| State/action identity | Game semantic keys and ordered actions; arena handles alone are not portable identities |
| Ordered prediction batches | Borrowed `pending_inputs()` / ticket slices; bounded feature packing, atomic ordered response |
| Future evaluator replacement | `set_evaluator_for_future()` plus the application's generation → model-content binding |
| Selective reevaluation and accepted updates | Bounded requests, complete ticket validation, one-use application and all-parent propagation |
| Checkpoint and recovery | Native settled snapshots plus the application's model/Adam/queue closure |

Native restore creates a fresh public epoch: old handles/tickets are invalid.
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
