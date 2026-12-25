# Offline actor readiness gates

`tests/environments/test_morpion_actor_readiness.py` contains two opt-in owner-run
gates. Ordinary pytest skips them unless their explicit inputs are supplied.
The focused unit suites remain independent of local scientific artifacts.
Retain the dedicated readiness receipt with the final complete-source qualification.

The historical gate takes `P3_ACTOR_HISTORICAL_MANIFEST`, a pinned immutable input
manifest, and writes its report to `P3_ACTOR_REPORT`. It calls `load_actor_dataset`
and the authenticated `iter_action_history` interface. It checks all four native
chunks, three original observation identities, provenance, achieved returns,
compact canonical replay and complete legal MOVE mapping. It reconstructs only
the three compact parent states. No search graph, learned model or optimizer is
created. The owner wrapper authenticates every historical file before and after.

The retained diagnostic's returns are `(52, 62)`, `(63, 60)` and `(59, 53)`, at
parent depths 0, 1 and 6, with 28, 27 and 20 legal actions. A declared fixture split
uses validation fraction 0.5 and seed 0 across the entire corpus: one training
parent and two validation parents. These names exercise partitioning only; no
historical pair is optimized. The zero-logit baseline uses achieved returns and
fair prediction ties. This tiny diagnostic is integration evidence, not a useful
scientific training or evaluation corpus.

The synthetic gate requires `P3_ACTOR_SYNTHETIC_OVERFIT=1` and rejects the historical
manifest environment variable. It reuses six explicitly synthetic parent fixtures
(four training, two validation), with two legal actions and fixed returns 52/53.
Test-only token features identify the known preference. Both partitions follow
that constructed rule; success cannot establish scientific generalization.

The native trainer uses a fresh CPU actor with d_model 8, two heads, one layer,
feedforward width 16, dropout zero, seed 7, Adam learning rate 0.01, batch size 1
and gap-weighted mean loss. Forty epochs give exactly 160 updates. The first
invocation stops after 80 updates; the second authenticates and resumes that
checkpoint for the remaining 80. Independent best/latest checkpoints retain
matching Adam state. Acceptance requires finite losses below 5% of initialization,
correct known preferences, exact repeated restoration, unchanged retained midpoint,
changed encoder/MOVE weights and an unchanged scalar value head excluded from Adam.

The prepared external wrapper uses separate processes for historical replay
(zero permitted Adam steps) and synthetic learning (160 permitted steps). It
enforces a 900-second total process deadline, a 1 GiB retained-output allowance
and a preflight of that allowance plus 20 GiB free space. It creates one new audit
output root and no environment or source checkout. All packages are reused offline;
the verified Coral 0.2.1 wheel is imported directly without installation. Detailed
logs, JUnit, source snapshots, execution identities, checkpoints, reports and hashes
are retained even on failure. Do not retry into an existing output directory.

These gates do not authorize scientific training, policy activation, a new search
or changes to existing experiments or installed dependencies. The historical
reader-integration prerequisite is satisfied by the current `iter_action_history`
implementation; these gates still authenticate their exact source and inputs.
Their existence is not evidence that a particular run passed.
