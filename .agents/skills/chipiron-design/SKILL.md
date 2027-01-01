---
name: chipiron-design
description: "Resolve a consequential shared-interface, ownership, scientific-identity or recovery choice in Chipiron. Skip routine implementation and debugging."
---

# Resolve one consequential choice

Trace one real caller, owner, reader and behavioral test. Recover the reason for
the design from code, its contract or history; name the changed constraint before
reversing it. Use `docs/ecosystem.md` to locate responsibility.

For a consequential replacement, search targeted Git history (including old names
and deleted paths), sibling owners, alternative execution modes and existing tests.
In the existing PR or nearest design note, answer: what already solves this, which
installed caller uses or bypasses it, why direct reuse is insufficient, and which
test protects the useful property afterward. Distinguish missing, disabled,
superseded and incompatible mechanisms; do not assume a new path is faster.

Compare extending today's mechanism with one materially different alternative.
Show both call sites and one plausible next change. Count caller knowledge about
ordering, failures, configuration, cost, cleanup and recovery. Omit a layer if
deleting it simplifies both sides; keep one owner per decision. Compatibility
bridges require a named consumer and tested need. Keep today's solution when it fits.

Use values for parameters, functions for independent operations and narrow Protocols
for real consumer capabilities. Separate construction from use. Stateful objects
should protect invariants or resources; compose behavior rather than multiply
subclasses, and require substitutability for inheritance.

- In `src/chipiron/players/move_selector/modifiers.py`, distinguish
  `AccelerateWhenWinning.threshold`, its injected `progress_gain_fn`, and
  `ComposedBranchSelector`. Trace `src/chipiron/players/move_selector/factory.py`
  and `src/chipiron/environments/integer_reduction/players/wiring/integer_reduction_wiring.py`
  before changing chess wiring. The shared factory's chess progress function is
  a tradeoff, not proof of a defect. Preserve chess defaults; check
  `tests/players/test_move_selector_modifiers.py` and the affected game's caller.
- `src/chipiron/bootstrap/attempts.py` orders work; its production consumer in
  `src/chipiron/environments/morpion/bootstrap/training_publication.py` owns admission,
  resources and acceptance. `tests/learning/supervised/test_integer_reduction_durable_training.py`
  demonstrates durable training and fresh search, not a persistent cross-game
  Bootstrap loop.

For Morpion scientific or ownership changes, consult `GLOSSARY.md`,
`docs/architecture/morpion_bootstrap_runtime_map.md` and `docs/morpion_run_lifecycle.md`.
Trace normal operation and interruption or stale inputs. Distinguish fresh runs,
ordinary resume and explicit descendants; name the durable evidence enabling
recovery. Preserve learning objectives, evaluator/EMA meaning, each candidate's
optimizer lineage, RNG continuation, model activation and live ownership. Similar
validation before mutation and during recovery may protect different guarantees.

Recommend one solution, its main cost, a success and refusal/failure check, and
unverified claims. Ask only about unresolved scientific meaning, public behavior
or hard-to-reverse contracts; settled implementation needs no new design approval.
Update the nearest contract for lasting changes. When relevant work reveals a
misleading instruction, cite the concrete mistake or successful example and replace
stale advice; keep small tasks easy and executable invariants in tests.

Record consequential decisions briefly in that contract: evidence, alternatives,
selected tradeoff, scientific/resource effects, interruption and cold recovery,
executable protection and a condition for reconsideration. Link superseded decisions.
Account for the previous implementation: consolidate, retire through the reviewed
change, or name its continuing consumer. Preserve historical evidence and runtimes.

For performance, protect the real caller as well as the helper: count meaningful
work, exercise cold/warm/refusal paths, and demonstrate a controlled bypass is
detected without changing scientific outputs. Prefer properties permitting a better
implementation over exact incidental call sequences. Keep representative timings
and peak resource measurements in bounded qualification; no wall-clock CI threshold
or duplicate expensive lane follows from this guidance.
