# Adversarial Nim: proof-aware learning

The `nim-fixed-white-v1` profile uses Atomheart's single-pile Nim. Legal actions
remove one, two or three stones, in that order when available. Players alternate;
taking the final stone wins. The complete game identity is `(stones, turn)`.
Search depth is metadata, not an extra game-state coordinate.

## Run three persistent rounds

```bash
PYTHONPATH=src python -m chipiron.environments.nim.bootstrap \
  --work-dir /tmp/nim-bootstrap
```

The default starts at twelve stones with White to move. Four initial growth
operations produce a partial graph with both proved and estimated positions.
Each round trains two independent Coral candidates, compares actual validation
loss, activates an improvement if one exists, reevaluates and grows. The first
round has real unresolved reevaluation and graph growth. Later rounds may reach
a fully proved root, where additional growth is a no-op.

The demonstration checks two separate cold processes, including queued
application-level reevaluation. `observed.json` records actual graph values,
rounds, independent candidate histories and oracle diagnostics. At twelve
stones the mover loses under optimal play, so all legal actions have the same
optimal value. The regression also exercises eleven stones from **both starting
players**, where removing three is the unique optimal recommendation.

## One fixed perspective

| State or operation | Meaning |
|---|---|
| White win | +1 |
| Black win | −1 |
| `(0, White)` | −1: Black took the last stone |
| `(0, Black)` | +1: White took the last stone |
| White backup | Maximum child value |
| Black backup | Minimum child value |

The adapter explicitly projects terminal outcomes to White's perspective.
It does not reuse a side-to-move terminal scalar or negate again during minimax.
Anemone owns backup and proof propagation; Atomheart owns legal transitions.

Values have three distinct certainties. A raw network result is `ESTIMATE` even
when numerically equal to ±1. A terminal state is `TERMINAL`. A certified
nonterminal result is `FORCED`, with a structured winner. A winning child can
prove a mover's win before all actions open; a loss requires complete legal-action
coverage and exact children. A parent never inherits a child's terminal status.

Growth and reevaluation retain Anemone's existing nonterminal depth transform,
`raw * (1 / 0.99999999) ** depth`, exactly once. Terminal/proved targets remain
unscaled. This small estimate bias is an explicit part of the profile. A neutral
transform would require a separately identified recipe rather than silent reuse.

## Evidence, features and shared positions

Features are `[stones / 12, +1 for White or -1 for Black]`. Training selects only
proved **effective** exported values and checks their scalar against the
structured winner. The first proved nonterminal identity becomes the default
holdout. Its complete identity is excluded from all later training populations.

Anemone merges appropriate same-depth transpositions, so an update to a shared
child must propagate to every parent, including decreases. It may retain distinct
physical nodes for the same game state at different depths. Observations keep
these node IDs and their row order; validation grouping uses game identity so
the duplicate positions cannot leak into training.

The independent oracle imports neither Atomheart rules nor search/training code.
It exhaustively evaluates integer states for both turns:

```text
U(0, White) = -1               U(0, Black) = +1
U(n, White) = max U(n-a, Black)
U(n, Black) = min U(n-a, White)    for a = 1..min(3,n)
```

Tests cover every zero-through-twelve position for both starters and check the
separate divisibility-by-four characterization. The oracle is used only by tests
and the diagnostic report. No oracle value enters dataset creation, training,
validation-loss ranking or model activation.

## Backend and policy limits

Nim defaults to `deterministic-best-v1`. Python also permits the explicitly
selected `almost_equal_logistic` profile, with application-owned recommendation
RNG. Candidate training RNG remains independent in either profile.

Anemone's Rust core has Nim functionality, but the available Python consumer
binding exposes Morpion and Integer, not Nim. `--backend rust` therefore refuses
before creating a workspace. The complete shared engine is exercised natively
through Integer; a future R-owned Nim binding can implement the existing
`SearchFactory`/`SearchBackend` operations without another learning coordinator.
