# Native Morpion Bootstrap backend readiness

The integrated native ecosystem is a working independent search engine and an
optional experimental application consumer. Python remains Chipiron's default
backend. Rust can already supply meaningful learning observations and sustain
bounded learning/recovery cycles; selecting it as a production Morpion backend
still requires application acceptance and recovery integration.

## What the evidence establishes

| Capability | Demonstrated scope | Remaining boundary |
| --- | --- | --- |
| Morpion rules, identity and search | 5T/5D, canonical identities, first-discovery physical frames, transpositions, parallel parents, complete opening and selective natural rollouts | Qualify the exact production configuration; equal seeds across languages do not imply equal trajectories |
| Evaluation and backup | Actual linear/MLP/Transformer inference; direct/tree/effective values, certainty, exact protection, decreases through all parents, future-only model activation | Full model/profile matrix and independent numerical acceptance limits |
| Scientific observations | Bounded source-fenced native reads feed the existing compact Dataset, canonical sampling and descendant-derived labels | Replace production callers' Python graph access through their existing owner, including population analysis and inspection |
| Application observation policy | Existing prediction origins, frame identity, EMA alpha 0.1, repeat suppression and stale rejection exercised with detached write receipts | Installed producer identity, committed lineage and live acceptance must recognize an explicitly qualified native producer |
| Learning cycle | Controlled 5T/all-child and 5D/selective cases use real Dataset, Torch Training, two candidates, comparison, activation, EMA and further Growth | Continuous scheduler, leases/resource accounting, mailbox delivery and durable accepted transitions remain production-owned integration work |
| Recovery | Native graph restore, fresh public epochs and subsequent admitted expansions; bounded complete learning cuts retain candidates, Adam, RNG, records and origins | Production crash boundaries, accepted-root closure, interruption and clean pause across live workers; no historical migration is claimed |
| Integer cross-backend control | H's unchanged contract/comparator supports two learning rounds, both Adam histories and two fresh-process continuations with zero numerical difference | A bounded reference application, not proof of all Morpion production behaviors |

The native graph remains the sole search authority. Python transport records are
observations, not a reconstructed node graph. Scientific observation identity,
EMA, acceptance, candidate training and application persistence stay in Chipiron.
`examples/native_shadow` is deliberately isolated from production publication and
uses explicit experimental source/binary identities. Production installed-source
checks remain enforced.

## Performance interpretation

Existing measurements distinguish matched controlled work from independent native
trajectories. At 10k matched nodes, actual linear-model Growth was approximately
10.8–11.7 times faster with native search. This does not predict whole Bootstrap
speed: the later real-learning witnesses measured complete computational stages
including cut/restore at **3.069 → 2.191 seconds** for 5T and **9.559 → 5.839 seconds**
for 5D, or **1.40× / 1.64×**. Growth alone improved **8.03× / 10.49×** there. Training,
Dataset extraction and certificate projection explain much of the remaining cost.
Those single bounded cases are functional timing evidence, not confidence intervals.

Transformer inference initially limited end-to-end search gains to approximately
1.13–1.16×. Native contiguous entity/relational buffers remove intermediate Python
geometry construction, while Python tensor construction, padding and Torch
inference remain material. Scalar and batch numerical profiles are explicit;
changing batching to gain speed must not silently change a scientific contract.
There is no measured process-memory improvement in the small learning cases:
Torch dominates resident memory. Native certificate reconstruction and full
reevaluation/finalization were sometimes slower than Python.

An independent native capacity probe reached **99,993 nodes / 131,248 edges** in
43.36 seconds, then correctly refused the next complete opening at its 100k bound.
It is not a matched Python comparison. Its 206 MiB uncompressed snapshot restored
in 18.27 seconds; the complete validation witness reached 3.15 GiB RSS because
full graph JSON/hash exports materialized Python objects. R21 bounded inspection
addresses that interface shape, but has not established a new application-scale
learning-memory result. At capacity, subsequent decisions were matching refusals;
paired 10k cases provide admitted post-restore continuation evidence.

The consumer defaults remain explicit (10k nodes, 30k edges, 16 MiB snapshot), with
reviewed opt-ins bounded at 100k nodes, one million edges and 256 MiB snapshots.
Evaluation requests admit at most 4,096 positions. Larger bounds require validation
of memory, serialization and recovery costs; removing safeguards is not readiness.

## Smallest maintainable production path

1. Compose a selectable native implementation through the existing Morpion runner
   factory and H's `SearchBackend` operations. Keep Python as the default and load
   the optional bridge only on explicit native construction. Unsupported recipes
   must refuse before creating or mutating an experiment.
2. Give production population consumers bounded immutable observation windows from
   that runner. Preserve ordered IDs, direct/tree/effective slots, certainty,
   opening completeness, physical-frame identity and source fencing. Reuse the
   existing compact Dataset and descendant-label implementation.
3. Connect native direct-write receipts to the existing accepted lineage and model
   activation mechanisms. Qualify actual installed source/binary/model/numerical
   identities; experimental example receipts cannot become accepted evidence by
   relabeling them. Retain one-use/repeat/stale checks and exact-value protection.
4. Extend the existing application recovery closure to native snapshots alongside
   candidate-specific weights/Adam/RNG, queues, certified records and provenance.
   Exercise crash, refusal, interruption and clean-pause boundaries under existing
   supervision. Keep C's live durability architecture as the application authority.
5. Qualify representative complete learning workloads, including actual Transformer
   Training and larger Dataset populations, before a production activation decision.
   Include all finalization, checkpoint and cold-next-learning costs. Investigate
   certificate/feature materialization first; no additional inference framework or
   persistent cache is justified by the current evidence alone.

These are remaining readiness requirements, not development started by this
integration. A production backend should reuse the application scheduler and
learning machinery rather than acquire a second Bootstrap implementation. Native
Rust libraries continue to work without Python or Torch; Python users continue to
install and run the ordinary package without Rust. Optional bridge packaging and
platform support remain separate release decisions. No package release, scientific
launch or production activation follows from merging this work.

## Reproduction and retained evidence

Use the explicit existing-tool commands in
[the shadow/learning guide](../../examples/native_shadow/README.md) and
[the Integer guide](bootstrap_integer_reduction.md#h6-native-comparison-result).
Anemone's `docs/native_readiness.md`, `docs/native_consumer.md` and `specs/parity.md`
define the corresponding search and transport contracts and original measurements.

Retained local receipts identify exact source/binary/configuration inputs:
`r23-8798b524-5t-all/comparison-verified.json`,
`r23-8798b524-5d-selective/comparison-verified.json`, `H6_REVIEW.json` and
`h6-comparison.json` in the existing R evidence holder. The 5D comparison verifies
original Dataset/population hashes before resolving equivalent interned origins;
it does not require arbitrary local origin-table indices to match. Failed attempts
and the original comparison failure remain preserved. Hosted CI qualifies the
integrated source independently; retained timing evidence is not relabeled as a
new run on the merged commit.
