# Architecture and limits

![Before and after the shared compact application](architecture.svg)

## What actually became shared

Before extraction, Integer already reused production coordination/learning
primitives, but its round orchestration, candidate loop, recovery and command
driver lived inside the game. Nim now supplies game composition to the same
implementation. Morpion retains its production coordinator while sharing the
lower mechanisms; it does **not** run through the compact engine.

| Owner | Contract |
|---|---|
| Atomheart | Game states, ordered legal actions and transitions |
| Valanga | State/action/value interfaces and structured outcomes |
| Anemone, Python or Rust | One mutable search graph, backup/proof semantics, observation/update operations and native checkpoint encoding |
| Coral | Neural model construction |
| `chipiron.learning` | Regression batches, Adam continuation, candidate selection and runtime controls |
| `chipiron.bootstrap` | Admission/acceptance transitions, immutable publication, identities and file-closure verification |
| `chipiron.bootstrap.compact` | Shared sequential datasets/holdout, candidate rounds, activation, pending updates, recovery and CLI for Integer/Nim |
| Each game | Utility perspective, row codec/target policy, features, state codec, root and diagnostic oracle |

`SearchBackend` is the existing boundary: `grow`, `observe`, `prediction_inputs`,
`switch`, `apply`, `recommendation`, `fingerprint` and `save`, plus evaluator
`generation`. `SearchFactory` owns `fresh`, `restore` and immutable identity.
Detached Anemone records are transport values, not leaked mutable Python nodes.
The compact engine neither traverses a graph nor reconstructs one for each
dataset or reevaluation. Recovery constructs one graph after verifying closure.

### Measured extraction

Against integrated baseline `3433d364`, the six Integer modules `artifacts`,
`cycle`, `learning`, `recovery`, `search` and `__main__` contained **2,071 physical
lines**, including docstrings/blanks. They now contain **514 lines** of game
composition and compatibility entry points. That relocation alone does not
establish a net reduction. The complete production accounting is:

| Production scope | Before | After | Net lines |
|---|---:|---:|---:|
| New compact modules + Python adapter + existing backend contract | 86 | 2,370 | +2,284 |
| Complete Integer Bootstrap package, including native adapter/diagnostics | 2,714 | 1,162 | −1,552 |
| Complete Nim environment/Bootstrap package, including oracle/diagnostics | 0 | 510 | +510 |
| **Total** | **2,800** | **4,042** | **+1,242** |

These are physical lines, not a complexity score. Unchanged lower shared
mechanisms and Morpion source contribute zero to the delta and are excluded.
The three affected test files add **511 net lines** separately; tutorials,
diagrams, navigation and README add **742 net documentation lines**, not runtime behavior.
No dependencies, production scheduler, native engine or storage provider were added.

The repository grows: a new adversarial game, configuration, stronger checks and
explanation have costs. The concrete reuse improvement is **one** candidate
training/round/recovery implementation for two complete games, **zero**
Nim-specific learning engines, and configurable rounds/model counts without
coordinator edits. Existing Integer imports remain small bridges because the
established tests and contributor commands use them. Removing those bridges now
would add caller churn without deleting a second implementation.

For a next supported game, the delivered Nim integration gives an honest
boilerplate reference: **233 lines** of search/codec composition, **135 lines** of
features/proof-aware rows and **35 lines** of entrypoint composition; another
**105 lines** provide the independent oracle and diagnostic report. Two package
markers add two lines. The entrypoint only selects the factory and passes a
`Problem`, `Settings` and report callback to `Application`/`main`. A shorter
inline report is possible, but does not remove the need to validate a game's
science. The [runnable custom composition](adding_a_game.md#a-complete-custom-composition)
changes root/player/models/rounds through these same owners. No fourth game or
second learning engine is needed to demonstrate that seam.

## Observation review against integrated R work

The review of integrated PR210/PR212 found the original H7 boundary objectives
substantially implemented. No second observation API was introduced.

| Concern | Actual contract and evidence |
|---|---|
| Shared capture | Morpion `live_growth.py` supplies one Python/native observation population to Dataset and Reevaluation; `test_dataset_and_reevaluation_share_one_python_population` exercises it |
| Lifetime/source | Python captures runtime/tracker/generation identity; native captures epoch/revision/source/evaluator generation and refuses unsettled sources; stale projection tests refuse mutation |
| Order/bounds | Dataset follows depth/creation order; selected reads preserve caller order; reevaluation requires strictly ordered unique IDs and complete counts; native windows cap at 4,096 records and 16 MiB |
| Physical frames | Native state references reconstruct physical Morpion geometry; parity tests compare values and physical references |
| Origins/proof | Python retains exact value-object authentication; native authenticates epoch/direct-write revision, including equal-score writes and cold rebinding; certainty/absence/structured proof are validated |
| Consumer coupling | Dataset/Reevaluation consume detached projections; Python graph mechanics remain inside the Python adapter |

Relevant tests are in `tests/environments/test_search_observations.py`,
`test_native_morpion_observations.py`, `test_morpion_prediction_observations.py`
and `test_morpion_live_reevaluation.py`. These are inspected existing contracts,
not a claim that H reran production qualification.

Two precise R-owned follow-ups remain. Capturing/sorting populations and the
separate origin audit still involve O(N) work; compact full observations cost
O(N+E). Bounded result sizes do not imply sublinear total cost. Also, raw native
`metadata.search_observation_v1.edges` actions use the canonical engine frame
while state references are physical. Existing Dataset/Reevaluation do not consume
those actions, and the current parity test excludes that metadata. Before a
generic action consumer is added, R should label the frame or transform actions
explicitly and test the pairing. Do not silently advertise them as physical moves.

These observations are source-bound transient views, not durable archives.
Morpion's exclusive Growth ownership and authenticated origin lineage remain
authoritative; the compact fixture's detached metadata does not replace them.

## Recovery and execution: what stays in Morpion

The three consumers already share actual mechanisms: `run_attempt`, bounded
coordination transitions, immutable publication, `best_validation_candidate`,
`restore_adam`, `train_regression_batch` and file-closure verification. Integer
and Nim additionally share the whole sequential application recovery layer.

Morpion's continuous acquisition, reader/resource leases, asynchronous workers,
credit/budget accounting, EMA evaluator policy, large dataset sampling and
scientific provenance remain in its runtime. Their accepted units and recovery
ownership differ from a compact completed round. Moving that orchestration now
would force the small examples to inherit production policy or weaken Morpion's
guarantees. No B3 artifacts, production runtime, frozen environment or resource
ownership were modified for this extraction.

Compact recovery reuses native checkpoint encoding and reconstructs once after
closure validation. Re-saving an already present checkpoint may reconstruct it
to verify an interrupted write; candidate loading and accepted-closure validation
also repeat some reads. The native compact solved-root guard reads its bounded observation export.
Whole-source hashing, JSON snapshots and complete small
population exports remain intentional bounded-fixture costs. They are unsuitable
as claims of production-scale throughput. Performance-sensitive Morpion changes
belong with R's observation/consumer work and C's recovery ownership.

## Remaining constraints and integration recommendation

The compact application is CPU float32, sequential and POSIX-filesystem based.
Its observed population cap is 512 nodes; the configured Python search branch
limit is 256. Individual compact artifacts are capped at 1 MiB and semantic
closure at 4,096 objects. It keeps one accepted recipe, with exact source and
runtime identity. Model construction currently supports one Coral MLP family.
The game identity tuple allows arbitrary integer/string components, but row
payloads and features remain explicitly supplied by each game.

The backend boundary still uses Anemone's detached record types and the current
profiles share Anemone's nonterminal score transform. This is independence from
**Python versus Rust search implementation**, not independence from all Anemone
contracts. Native Nim needs an R-owned binding; no emulation or mandatory Rust
dependency was added. Checkpoint migration across backend languages is absent.

Review and integrate the shared extraction, Nim application and tutorials as
local, independently reviewable changes after coordination with M/R. Reconcile
the additive documentation include with the documentation owner. Ordinary hosted
CI is a later integration gate, not evidence already supplied by local checks.
Keep production Rust activation, scientific launches, dependency releases and
Morpion/B3 changes separate. The current runnable Python/Rust Integer comparison
and Python Nim recovery evidence support this bounded application integration.
