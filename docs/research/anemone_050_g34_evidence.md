# Anemone 0.5.0: canonical G34 evidence parity

The published `algorhino-anemone==0.5.0` wheel reproduced both quantities
exactly for all **93,345 canonical positions** in the frozen G34 snapshot.
There were zero missing, extra or duplicated positions and zero T/L differences.

| Observation | Positions |
| --- | ---: |
| T present | 84,068 |
| T absent | 9,277 |
| TERMINAL | 1,848 |
| FORCED nonterminal | 2,036 |

T is the maximum score of an actually reachable terminal, or `None` when none
is known. Only a terminal witnesses T. L propagates local physical floors and
exact scientific values, including FORCED nonterminals. Exact certificates
that contradict descendant bounds fail closed. These observations neither
change search values nor replace the existing learning targets.

The 0.5.0 reducer selected a different, equally scoring terminal witness for
711 positions: it chooses the smallest source ID on ties, whereas the old
audit chose the largest. All witnesses were checked against authenticated
edges and terminal facts. Values were compared exactly, without tolerance.

## Method and provenance

The unchanged frozen Chipiron reader (`b86f257f1945cd41c63a584b221445dd74668f35`)
authenticated G34 under its original producer: Anemone 0.4.1, Atomheart 0.3.2,
Valanga 0.3.0. It verified the committed capsule, prediction lineage, manifest,
shards, row contracts and topology. Its canonical move-set helper identified
positions independently of node IDs. No historical manifest was rewritten.

An isolated Python 3.14 environment installed only the published 0.5.0 wheel,
without dependency downloads, and reused existing dependencies read-only.
The candidate `reachable_training_evidence()` called Anemone's
`reduce_reachable()` twice per node in **one children-before-parents traversal**,
for T and L. The comparison joined results by canonical position identity and
verified witness reachability inductively. Source data and learning targets
remained unchanged; no inference, training or bootstrap was run.

The G34 input contains no FORCED nonterminal without a reachable terminal.
A small separate regression explicitly covers that case: it contributes to L
while T remains absent. Other regressions cover the existing closed reader,
terminal ties, transpositions, physical frontiers and corrupt graph facts.
They are qualified by the installed-package CI, not by the G34 receipt alone.

## Reproducible evidence

Local evidence directory:
`/home/pompote/oldata/victor/audits/chipiron-anemone050-g34-20261211/`.
`extract.py` uses the frozen reader; `compare_submitted.py` uses the published wheel.
`EXTRACTION.json` authenticates the scalar graph bridge; `submitted/COMPARISON.jsonl`
contains every result and immediate witness edge; `submitted/RESULT.json` seals it.
Historical references remain in
`chipiron-b86f257f-bound-targets-20261211/characterization-WhuVcQL1/`.

| Artifact | SHA-256 |
| --- | --- |
| PyPI wheel | `89405ae1226b5205e41d41e9fc194884fe9f65a59d5d911146d6c2c62b0575b3` |
| G34 scientific descriptor | `743ca5781e4a7f81174d6a2236a52492794660f6b581c5270c1fe6c8d0fd2845` |
| C's all_nodes.csv | `55685afcf355af7cf72d042e5db3d55825d7d43999a2bf0e782d60e426213ffd` |
| Complete comparison | `670c23f5dd773a4f186b4bc4a9a076d2ffcc229fe139b7943bbd73e7225d1cee` |
| Final receipt | `b08a55377a000b0faccf5d623009fa0f384be220196f12af87005feb195506c9` |

This PR aligns new producers with 0.5.0 and keeps exact reader matching.
A 0.4.1 capsule must still be read with its historical environment, as in this
diagnostic; adoption does not silently authorize cross-version restoration.
The historical CI replay contract stays frozen. Only the candidate package
override is derived from the verified wheel.

Use the evidence helper on demand after the existing reader, supplying absolute
played-move counts from the same authenticated state references. There is no
incremental table, cache, automatic Dataset hook, or new target policy.
