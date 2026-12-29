# Add a game without a new learning engine

Begin with {source}`Nim's implementation <src/chipiron/environments/nim/bootstrap/learning.py>`,
not Morpion's runtime. The compact engine deliberately supports one concrete
learning family: scalar regression on proved search evidence, independent Coral
MLP candidates, fixed validation identities and accepted sequential rounds.
It is reusable across these games; it does not pretend that every scientific
policy is interchangeable.

## The pieces you supply

| Piece | Responsibility | Nim reference |
|---|---|---|
| Rules/state | Legal actions, transition, complete identity, player and terminal rule | Atomheart `NimState`/`NimDynamics` |
| Search composition | Objective, terminal perspective, state codec, factory/restore | `bootstrap/search.py` |
| Learning problem | Feature vector, row codec, proved-target selection, identity grouping | `bootstrap/learning.py` |
| Application | Compose problem, backend selector, defaults and diagnostics | `bootstrap/__main__.py` |
| Independent validation | Oracle and actual-result report, outside learning decisions | `bootstrap/oracle.py`, `evaluation.py` |

You do not implement a round coordinator, Adam serializer, candidate ranking,
accepted-update queue or recovery root. Both small games already share those.

## Five implementation steps

1. Define the complete state identity and ordered legal actions in the game
   layer. Include every variable affecting future reward; omit incidental search
   depth unless it genuinely belongs to the game. Fix the utility perspective
   and terminal rule in writing before configuring minimax or maximization.
2. Compose Anemone's existing search with your evaluator and checkpoint codec.
   Reuse `PythonSearch` for observation/update/checkpoint operations. Keep graph
   access inside the adapter. A native implementation uses the same existing
   `SearchFactory` and `SearchBackend`; it need not build Python graph nodes.
3. Implement a row with `node_id`, `target`, `terminal`, `source`, `key`, `inputs`
   and `payload()`. `key` is a tuple of integer/string identity components of
   any length; `inputs` is a float vector. Decode persisted rows with the same
   scientific checks used during construction. Select actual exported values
   and certainty; never create labels from a diagnostic oracle.
4. Construct `Problem` with the row selector/decoder, feature function, terminal
   utility, feature names, source files and declared root. Construct `Settings`
   for candidate/round/holdout choices. Root mismatch is rejected. Features used
   for training rows and inference must agree; test this explicitly.
5. Compose `Application`, call the shared runner and validate actual behavior:
   ordered actions/aliases, proof boundaries, shared-parent decreases, held-out
   identities, independent candidate continuation, cold pending updates and the
   next recommendation. Include a small independent oracle where practical.

`Settings()` defaults to automatic holdout selection. Integer's legacy `(2,3)`
holdout belongs to Integer alone. Every future occurrence of a validation
identity is excluded, even when search represents it by another physical node.

## A complete custom composition

This changes Nim's root, starting player, candidates and round count without
changing either the coordinator or recovery. Save it as `custom_nim.py` in the
checkout and run `PYTHONPATH=src python custom_nim.py` in a compatible environment:

```python
from dataclasses import replace
from pathlib import Path

from chipiron.bootstrap.compact.artifacts import ownership
from chipiron.bootstrap.compact.problem import Candidate
from chipiron.bootstrap.compact.recovery import fresh, save
from chipiron.environments.nim.bootstrap.evaluation import report
from chipiron.environments.nim.bootstrap.learning import DEFAULT_SETTINGS, problem
from chipiron.environments.nim.bootstrap.search import NimBackend
from chipiron.learning.torch_runtime import configure_torch_process_threads

configure_torch_process_threads(intra_op=1, inter_op=1)
settings = replace(
    DEFAULT_SETTINGS,
    rounds=2,
    candidates=(
        Candidate("small", 4, 0.03, 72),
        Candidate("smooth", 6, 0.01, 93, "tanh"),
    ),
)
with ownership(Path("/tmp/custom-nim")):
    run = fresh(
        Path("/tmp/custom-nim"),
        problem=problem(11, "black"),
        settings=settings,
        backend=NimBackend(root_stones=11, turn="black"),
    )
    for _ in range(settings.rounds):
        run.run_round()
        save(run)
    print(report(run)["oracle"])
```

Use a new directory. To continue this custom composition in another process,
replace `fresh` with `restore` and retain its exact problem/settings/backend.
The built-in CLI's `resume` action already handles persisted settings for its
declared application. Scientific choices are immutable within a workspace.

## Models and policies

Feature dimension follows `len(problem.feature_names)`; no two-feature assumption
is built into the coordinator. Current `Candidate` exposes width, hidden
activation, learning rate and seed. `compact.learning.make_model` is the single
Coral MLP construction point, with a linear output supporting negative utility.
Different architectures would need explicit model construction and checkpoint
identity work there. There is no model registry or promise that arbitrary model
classes can already be substituted safely.

Game-specific `Problem.rows` owns target interpretation. The current compact
recipe selects proved effective scalar targets; soft estimates, policy heads,
draw-valued distributions or opponent-relative targets need a deliberately
identified policy and validation before reuse. Anemone's nonterminal depth
transform is shared by the two current profiles and recorded in the recipe.
Do not silently remove it or apply it twice.

## Is an afternoon realistic?

For a small deterministic game already supported by Atomheart and Anemone, a
working persistent application in an afternoon is realistic. Nim's delivered
game-specific application is five substantive modules, 507 physical lines
including docstrings and the independent oracle/report. 367 of those
lines are search/codec and learning-problem composition; the learning engine and
recovery are reused unchanged. Package marker files add no new concepts.

There are five game-facing concepts to understand: state/objective, proof-aware
search/codec, feature/target rows, recipe composition and independent validation.
The difficult remaining work is scientific: terminal perspective, partial proof,
reward identity and a trustworthy oracle. A new search algorithm, native binding,
large population or production resource policy is not an afternoon integration.
The [architecture assessment](architecture.md) records the remaining coupling
and measured extraction rather than using file count as a quality claim.
