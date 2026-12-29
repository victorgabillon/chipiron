# Integer Reduction: one application, two search backends

The state is `(value, accumulated_steps)`. `dec1` reduces the integer by one;
`half` halves an even integer. Each action adds a step, and value one ends play.
The objective is **negative total steps**, including the accumulated prefix.
Consequently, `(2,3)` and `(2,5)` are different states with different returns.
At value two, the two ordered actions share a child; parallel edges remain two
legal actions rather than becoming one dataset or graph edge by accident.

## The original two-round example

```bash
PYTHONPATH=src python -m chipiron.environments.integer_reduction.bootstrap \
  --work-dir /tmp/integer-bootstrap
```

Defaults preserve the original scientific recipe: root `(12,0)`, four initial
growth operations, two rounds, two candidates, 32 updates per candidate per round,
unscaled `[value, steps]` features, a linear scalar output and the proved `(2,3)`
holdout. Python retains Anemone's `AlmostEqualLogistic` recommendation policy.
Each default demonstration checks two cold processes and the next operation.
The application no longer contains its own trainer, coordinator or recovery engine.

## Change the experiment through values

```bash
PYTHONPATH=src python -m chipiron.environments.integer_reduction.bootstrap \
  --work-dir /tmp/integer-four-rounds --rounds 4 \
  --widths 3 5 7 --activation tanh --auto-validation
```

This changes rounds, candidate count and model shape without changing the
coordinator. `--widths` creates independently seeded candidates named
`candidate_0`, `candidate_1`, and so on. The hidden activation is ReLU or tanh;
the output remains linear. A solved search may stop growing while candidates
continue training on the accepted evidence. More rounds do not promise more
positions or better recommendations.

For individually named candidates, write a configuration file:

```yaml
rounds: 4
updates_per_candidate: 32
candidates:
  - {name: compact, width: 3, learning_rate: 0.03, seed: 72}
  - {name: smooth, width: 5, learning_rate: 0.02, seed: 93, activation: tanh}
  - {name: wider, width: 7, learning_rate: 0.01, seed: 114}
validation_keys: []
validation_count: 1
```

Pass `--config /path/to/settings.yaml`. Explicit CLI options override YAML;
omitted fields inherit this game's defaults. Parsley 0.5 validates unknown keys
and constructs typed settings. Its current tuple-of-dataclasses construction has
a limitation: the runner parses each concrete `Candidate` first, then `Settings`.
This small composition uses the public parser without modifying Parsley or
introducing a configuration registry.

`validation_keys: []` freezes the first distinct proved nonterminal identity in
actual export order. Alternatively, specify complete identities such as
`validation_keys: [[2, 3]]`. Every physical occurrence of a held-out identity is
excluded in every later training round. Missing proved keys and empty partitions
refuse before training; the application never asks an oracle to fill a split.

The bounded settings allow 1–32 rounds, 1–16 distinct candidates, 1–256 updates
per round and hidden widths 1–256. The search/observation and artifact limits
still apply; these ranges are not a guarantee that every combination fits.

## Compare Python and Rust explicitly

The native Integer binding currently supports deterministic recommendation.
For a meaningful comparison, select the separately named
`deterministic-best-v1` profile **on both backends**:

```bash
PYTHONPATH=src python -m chipiron.environments.integer_reduction.bootstrap \
  --backend python --profile deterministic-best-v1 \
  --work-dir /tmp/integer-python

export ANEMONE_INTEGER_NATIVE_EXTENSION=/absolute/path/to/reviewed/extension.so
PYTHONPATH=src python -m chipiron.environments.integer_reduction.bootstrap \
  --backend rust --profile deterministic-best-v1 \
  --work-dir /tmp/integer-rust

PYTHONPATH=src python -m chipiron.environments.integer_reduction.bootstrap.comparison \
  /tmp/integer-python/observed.json /tmp/integer-rust/observed.json
```

Use an existing compatible native build. No extension is bundled or required by
the Python application, and unavailable native support refuses without fallback.
The binary digest is part of the accepted recipe. Both backends use the same Coral
models, training code, candidate continuation, comparison and application recovery.

The comparison reports four different guarantees:

| Guarantee | What is compared |
|---|---|
| Semantic/order equivalence | Identities, ordered actions including aliases, certainty, targets, membership, generations and recommendations |
| Numerical equivalence | Direct, tree and effective scalars, both exact equality and a declared tolerance |
| Exact continuation | Each backend's uninterrupted versus cold accepted root; candidate weights, Adam and RNG histories |
| Checkpoint encoding | Backend-specific bytes and structure; no cross-language migration claim |

The deterministic profile consumes no recommendation RNG draws. It is not a
replacement for Python's sampled default. Keep the chosen backend and profile
on recovery commands, and never describe profile changes as exact continuation.

For detailed objective and independent backend fixtures, see the
[original integration contract](../architecture/bootstrap_integer_reduction.md).
