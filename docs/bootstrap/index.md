# Bootstrap: learn, compare, continue

Bootstrap turns search evidence into a better evaluator, then uses that evaluator
to continue the same search. Its useful unit is a **persistent learning round**:
the dataset, every candidate's optimizer history, the comparison, the accepted
model and subsequent search changes remain explainable after a process restart.

Start here if you want to add a game without learning Morpion's production runtime.
The compact application is a bounded, single-process composition of the same
coordination and learning mechanisms. Integer Reduction and adversarial Nim use
one coordinator, candidate trainer, command runner and recovery implementation.

## Run a complete example

From a checkout with the project's declared Python 3.14 dependencies available:

```bash
PYTHONPATH=src python -m chipiron.environments.nim.bootstrap \
  --work-dir /tmp/nim-bootstrap
```

Choose a new or empty destination. This runs three real learning rounds with two
Coral networks, preserves both candidates' Adam and RNG histories, activates
accepted improvements, reevaluates unresolved positions and continues search.
It also runs two new Python processes with different hash seeds and requires their
complete accepted recovery roots to equal an uninterrupted control.

Read `/tmp/nim-bootstrap/observed.json`. Its `first`, `second` and `next` entries
contain the first round, all configured rounds, and the next operation after a
saved pending reevaluation. `complete_roots_equal` is a checked result, not a
claim based only on equal final scores. `second.oracle` compares actual search
proofs and recommendations with a small independent mathematical oracle.

The examples configure CPU float32 and one Torch intra/inter-op thread. They
need neither a GPU nor a Rust extension. Reuse an existing compatible environment;
the examples do not install dependencies or alter scientific environments.

## What happens in a round?

![One learning round and its durable boundary](round.svg)

1. **Observe and select.** Export detached search values and their certainty.
   Game code selects proved effective targets, preserving physical row order.
   Freeze validation identities and exclude every occurrence from training.
2. **Admit, train, publish.** Bind the source, dataset, incumbent and each
   candidate's own parent. Train independent Coral models with MSE/Adam and
   their own Python/Torch random streams. Publication alone does not accept work.
3. **Compare and activate.** Measure every candidate and incumbent on the same
   frozen validation rows. Retain the incumbent on equal loss; break candidate
   ties by name. Activation changes future evaluation and advances its generation.
4. **Reevaluate and grow.** Apply accepted predictions to eligible unresolved
   frontier nodes, propagate all affected parents and perform bounded search.
   Certified values remain protected. Recommendation randomness belongs to the
   application, separately from candidate training and search randomness.
5. **Commit.** Close all accepted artifact references and the backend checkpoint,
   then atomically replace `accepted.json`. This complete round is recoverable.

A mathematical oracle is a diagnostic instrument. It supplies neither training
labels nor acceptance decisions. A network producing the number +1 has not proved
a win; certainty and structured outcome remain separate from the scalar.

## Choose the next page

```{toctree}
:maxdepth: 1

integer
nim
adding_a_game
recovery
architecture
```

These are contributor applications with explicit population, artifact and
execution bounds. They demonstrate persistent learning; their small validation
sets do not establish playing-strength improvements or scientific qualification.
