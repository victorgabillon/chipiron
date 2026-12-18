# Representative sampling, D objectives and tracked EMA integration

Prepared candidate, not an executed qualification. Source parents are qualified T2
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
model implementation or locking protocol is introduced. T2 already uses the
qualified Anemone 0.5.0 reachable-evidence reducer for B. D requires B and E only;
no alternative statistical reducer or dependency upgrade is necessary here.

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
Anemone 0.5.0, Atomheart 0.3.2 and CPU Torch plus pinned static tools are reused
read-only. No package download or GPU reinstall is performed.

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
