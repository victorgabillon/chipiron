# Representative sampling, D objectives and tracked EMA integration

Integration sources are qualified T2
`ade6d8be0a200cac0386c2c6178213d1a3b26781` (tree
`5ae258aa65ef1ef4dfc38e5204166c944ab3d573`) and frozen EMA
`c145240fd79714c53f91149ac339722d03fd911a` (tree
`c684aa30085aa1e7d40927e5e65924dc4a1eadfb`). Their common base is
`b86dbc9a97e9a00ef06813c88157fb201ff8e700`.

`BRANCH_INVENTORY.json` records the complete two source diffs, overlap and file
hashes. Only `bootstrap/launcher.py` was edited by both branches: T2 adds sampler
and objective persistence/options, EMA updates the alpha help. Both changes apply
without content conflict. Integration adds no production algorithm beyond the
reviewed T2 and EMA changes. Original worktrees, histories and environments are
preserved. One exceptional integration worktree is necessary because both source
checkouts are frozen and the ordinary checkout contains unrelated work.

The native launcher, scientific publication, Dataset admission/Ready, Training,
current-row objective evaluation, promotion, model-only activation, rolling
Reevaluation, atomic checkpoint/receipt/cursor publication and cold reader remain
the owners of their existing responsibilities. No new trainer, scheduler, journal,
model implementation or locking protocol is introduced. The final candidate pins the public Anemone 0.6.0 wheel. Its reachable-evidence
reducer still supplies certified B; D requires B and E only. The recursive L/U
statistical API is available for future consumers and does not change D.
The completed FULL on `4c7cde46` used Anemone 0.5.0; it is retained as historical
evidence and does not qualify the dependency update. See
[dependency adoption](anemone_060.md) for wheel identity and owner-run gates.

## Independent choices and the two row limits

The two JSON recipes select Transformer-v1, D, 8,192 Dataset rows (including held-out
rows), 20% terminal enrichment, uniform depth sampling for nonterminals, seed 1729,
one epoch, batch 8, learning rate .001 and model-only activation. They differ only
in alpha (1 or .1). CPU 2–5 and MemoryMax 24 GiB are declared in `service`; the
native policy retains group RSS 8 GiB, available-memory floor 16 GiB, 300 s for
other workers, Growth age exemption and a 7,200 s global window. The outer envelope
is 10,800 s; shutdown/restoration time must be reported separately. These are
reviewable proposed configurations, not permission to start either trajectory.

`configuration.py` is a small recipe adapter to the existing public Python launcher:
it picks the existing canonical evaluator spec, replaces its epoch/batch/rate
fields, then uses ordinary `prepare-continuous`. It does not initialize networks
itself. Architecture may be MLP10 or Transformer-v1; objective A or D; sampler,
row budget and alpha are independent. The resulting native bootstrap config is
saved and rechecked. Restart uses the saved config and original candidate Adam.

There IS a second cap: `--training-max-rows`, distinct from extraction `--max-rows`
and streaming `--training-row-chunk-size`. The recipes explicitly set it to `none`.
T2 rejects any training prefix when representative sampling is enabled, so an 8k
Dataset cannot silently become a 2k training population. The chunk size is 256 and
does not cap the population. Requested 8,192 rows still depends on eligible unique
positions; inspect the realized canonical-sampling receipt and actual train/validation
counts. Null terminal fraction means natural-frequency sampling, not excluding
exact values; FORCED nonterminals remain in the nonterminal pool.

## Provenance and recovery boundary

Sampling retains selected-row provenance, exactness and source identities. D adds
bounds without overwriting E, direct slots or raw-target origins. An EMA direct
slot is `blended_prediction` with its authenticated `ema_patch_v1` origin; a backup
is derived search evidence. Effective certified values remain authoritative even
when their direct slot is an estimate. Training, validation, ranking and incumbent
comparison use D on the same held-out population. MSE/MAE remain named diagnostics.
Adam belongs to each candidate and continues even if another candidate is active.

Alpha is immutable at creation. Alpha=1 retains historical replacement arithmetic
and receipt/origin representation. Alpha<1 averages estimated direct values before
native backup and deduplicates consecutive numerical inference identities, while
full artifact digests still authenticate models and packets. Accepted patch,
checkpoint, cursor and lineage commit atomically. Same-capsule blend references,
legacy inline evidence and repeated-only patches remain supported. Model-only
activation preserves accumulation; full refresh deliberately resets it. Neither
existing runs nor the unsupported tracked/model-only fork protocol are migrated.

## Owner-run qualification

Run after native experiments finish; the script checks for native bootstrap
processes and never terminates them. Use a fresh runtime and keep failed outputs.
All setup is offline: the small Chipiron wheel is built/installed into an overlay;
Anemone 0.6.0 is installed from its hash-verified cached public wheel into a
new small overlay; Atomheart 0.3.2, CPU Torch and the remaining frozen
dependencies are reused read-only. No package download or GPU reinstall is performed.

```bash
INTEGRATION_SOURCE=/home/pompote/oldata/victor/chipiron-t2-ema-20261218
INTEGRATION_RUNTIME=/home/pompote/oldata/victor/audits/chipiron-t2-ema-20261218/runtime-01
bash "$INTEGRATION_SOURCE/docs/research/t2_ema/qualify-focused.sh" "$INTEGRATION_RUNTIME"
```

Each phase records commit/tree, installed source/dependency identities before/after,
commands, log hashes, exits and `RECEIPT.json`/`pipeline.exit`. Tests emit JUnit,
selected/executed identities and native evidence. No retry is automatic.

* `parity`: run exactly the same deterministic indexed representative-MLP10/D
  fixture against the qualified T2 installed wheel and the integrated wheel;
  compare sampled rows, evidence, objective metrics, actual tensor digests and
  Adam counters exactly. Also compare both native D promotion/receipt contracts.
  The frozen T2 runtime is read-only and its identity is checked before/after.
  All new logs, outputs and models belong to the new integration evidence folder.
* `focused`: existing T2 arithmetic/cache/objective/admission tests plus tracked EMA
  suite and the new normal-entrypoint fixtures. MLP10/D/1 and Transformer/D/1 must
  genuinely earn promotion. Transformer/D/.1 must update the same already averaged
  node with a second distinct promoted model, prove the recurrence, acknowledge
  a duplicate observation without reweighting, restart and restore twice with
  identical values/origins/terminal evidence. No forced winner is used.
* Configuration checks exercise both architectures, both objectives, both alphas,
  both 2k/8k budgets and a separate uniform sampler; reject a second 2k cap.
  Mixed-source extraction compares native indexed/reference paths and admission
  with D and EMA provenance together. Existing crash/retry, exact precedence,
  repacked-model deduplication and alpha=1 tests remain in the suite.
* `checks`: pinned Ruff .17.6, mypy 2.4.1, Pyright 1.1.414, Pylint 4.1.4.

After reviewing the focused results, the final integrated FULL command is prepared
but has not been run. It requires 48 GiB free disk, uses the standard non-network
selection, two CI-style workers and the static gates, with actual skips recorded:

```bash
python3 "$INTEGRATION_SOURCE/docs/research/t2/external.py" full \
  --runtime "$INTEGRATION_RUNTIME" --workers 2
```

Optional development regression phase: substitute `regressions` and omit
`--workers 2`. FULL contains those tests; do not repeat them without a reason.
Historical T2 (5,181 passed, two CUDA skips) and EMA receipts keep their original
source attribution. They do not qualify this integrated tree.

## Proposed launch configuration handoff

After qualification and Victor's separate decision, use the installed runtime's
`configuration.py --config <matched JSON> --work-dir <new arm/work>` to prepare
each arm; use native `chipiron-bootstrap start --work-dir <that directory>` inside
the declared service envelope to start the ordinary four workers. Verify native
available memory from that service before worker startup. No launch script is
executed or enabled by this handoff. Freeze the exact installed commit/tree/wheel
and initial input identities for both arms; keep all mutable state separate.

The target experiment is a comparison of complete feedback policies on one seed,
not an isolated loss benchmark. Alpha changes future search, sampling and training
opportunities. Record actual accepted rows, Adam updates, models, discovery/activation
latency, durable nodes, exact scores, reevaluation coverage and retained evidence
size. EMA history can accumulate across generations; the external retention
measurement remains a separate prepared diagnostic, with no deletion or new storage
engine. Scientific benefit is unmeasured on this integrated source.

## First integrated focused result and correction

Owner-run `runtime-130d2822-concurrent-01` completed setup and deterministic parity
successfully. Both installed wheels produced identical MLP10/D sampled rows,
weights/Adam counters and objective metrics; native D promotion oracles also
matched. Focused validation recorded 190 passes and 20 failures on `130d2822`.
Those results remain attributed to that source, and its runtime/evidence is kept.

Sixteen config-only tests serialized raw launcher arguments before native
`prepare-continuous` resolved continual policy, sharded publication and save
settings. The matrix now constructs that resolved config under the existing
preparation environment; it still checks restart equality and the second-cap
refusal. It does not initialize a scientific run.

Two Transformer entrypoint cases exposed a real cohort restriction: shared input
eligibility demanded at least one flat candidate even though the same native
producer/consumer already supports a lone relational-v1 Transformer. Eligibility
now accepts any nonempty serial cohort wholly composed of the previously supported
flat/relational representations. All common-source/split/shape checks remain.
The existing shared-preparation regression now verifies a genuine relational-only
split rather than expecting fallback; no cache or training implementation changes.

The MLP entrypoint did train under D twice and legitimately retained seed. Its
recorded validation prediction means were negative (-.213 and -.112); the first
round's D loss was 3731.77 versus seed's 3703.5. The fixture then admitted another
Dataset without invoking native prepared-input reconciliation, hitting the two-slot
backpressure guard. Supervised fixtures now call the existing reconciliation
routine, as the normal worker does. These bounded lifecycle fixtures explicitly
use eight epochs/batch eight so they can genuinely earn a promotion; they never
force a winner. Scientific JSON recipes remain one epoch and are unchanged.

Finally, rows from the mixed EMA source agreed between indexed and reference
extraction, but sampling metadata and its extraction digest differed: the reference
path omitted authenticated creation generations. It now supplies the original
mixed-source map to the existing sampler, preserving ages and identity rather than
weakening the equality assertion. D, exactness and EMA arithmetic are unchanged.

The revised candidate requires a fresh external setup/parity/checks/focused result.
No test, build or static suite was run inside Codex. The original Anemone L/U API
source and its provenance remain untouched; no dependency or loss change is made.
