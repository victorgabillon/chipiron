# Queued reevaluation candidate

The producer can compute immutable chunks ahead of Growth. Growth remains the only tree writer and folds a contiguous group into one ordinary native proposal, one ancestor-update call and one checkpoint-bound receipt. A produced cursor is speculative and is never saved as the accepted cursor.

## Implementation

- `reevaluation_queue.py`: explicit run-state policy, single producer lease, bounded cursor chain, grouped mailbox publication and post-receipt cleanup. Uses existing proposal validation and atomic publication.
- `checkpoint_patch_receipts.py`: promote queued groups before native application; acknowledge constituent files only after verifying the checkpoint receipt. Group identity and continuation equal the last constituent; exact constituent hashes are retained inside the sealed aggregate.
- `model_activation.py`: fence the producer before acquiring tree ownership; drain both a pre-upgrade singleton and queued continuation before switching models. No old-model chunk can appear after cutover.
- `reevaluation_worker.py`: compute despite an outstanding mailbox, using speculative continuation for admission only. Models are reauthenticated before reusing a loaded immutable model in a persistent producer.
- `reevaluation_prediction_cache.py`: bounded SQLite memoization of raw predictions keyed by tensor/configuration identity, numeric policy and node, with position/depth and value-integrity checks. Cached values are not EMA values. Cache commit precedes queue publication. A crash before cache commit may repeat computation, but cannot apply a second EMA observation.
- `reevaluation_reader_source.py`, the supervisor and persistent worker: cache the actual fixed sweep instead of rotating the index for every independently advancing Growth head.
- Recovery/retention analysis conservatively retains queued source and model dependencies.

Recorded opt-in policy (`run_state.metadata.reevaluation_queue_v1`):

```json
{"schema_version":1,"capacity_rows":16384,"capacity_bytes":16777216,"chunk_rows":256,"prediction_cache_bytes":268435456}
```

This policy is NOT automatically added to existing runs. Do not edit the live run state manually. Queue storage is at most 16 MiB, plus an aggregate mailbox of comparable size. The prediction database is capped at 256 MiB, plus its bounded current-batch transaction journal. Existing checkpoints, model histories and provenance have their existing retention requirements. Filling the queue pauses production; filling the prediction-cache database fails explicitly instead of deleting history or silently recomputing.

The producer retains finite lexicographic traversal. EMA alpha, initial zero semantics, targets, held-out objective, sampling, training/Adam continuation and search budgets are unchanged. Faster arrival of updates changes the search trajectory and must be recorded as a new scheduling/source revision. The underlying deduplication of repeated inference identities remains the native tracked-EMA contract.

## Validation gate

No test suite or experiment was executed in Codex. Python syntax and shell syntax are inspected separately. The owner command reuses the Anemone 0.6.0 / CPU Torch environment, creates one validation-evidence directory, installs nothing, stops at the first failing case, and has a 900-second wall-time ceiling. It operates only on fresh small pytest fixtures, not the live experiment.

```bash
if bash /home/pompote/oldata/victor/chipiron-t2-20261217/scripts/validate_queued_reevaluation.sh \
  /home/pompote/oldata/victor/audits/chipiron-t2-ema-20261218/runtime-bee248a3-anemone060-01/env/bin/python \
  /home/pompote/oldata/victor/audits; then
  printf 'Queue checks passed. Return the printed evidence directory.\n'
else
  printf 'Stopped. Preserve the printed evidence directory.\n'
fi
```

The script saves commit/tree, source diff/status before and after, Python/package identities, pytest arguments, detailed log, JUnit XML and exit codes. New cases cover compute-ahead, full queue, grouped native commit, computing while a mailbox is outstanding, partial acknowledgement failure, activation with legacy and queued work, cursor-chain damage, fixed-snapshot reader reuse and damaged prediction cache. Selected existing cases cover finite traversal, stale model refusal, repeated EMA observations and atomic publication.

## Continuation gate still pending

Current experiment: `/home/pompote/oldata/victor/experiments/morpion-bootstrap-family-20261220-005403`.

Its frozen installation, controller and data remain unchanged. The new implementation is opt-in and not yet qualified. After focused evidence review, complete the integrated qualification and prepare an explicit native source/scheduling transition against a CLOSED managed session. Verify the saved tree, all nine candidate weights and Adam states, pending work, exact dependencies and remaining cumulative budget. Retain the pre-upgrade endpoint and record the queue policy and new source identity. The watchdog-only recovery exception does not authorize changing scientific worker code; do not reuse it as a source-upgrade bypass. The existing generic fork refuses prediction-tracked/model-only sources, so it is not a suitable workaround.

The continuation command and policy-enabling transition are deliberately not supplied at this unvalidated gate. They remain required work after the owner returns focused results. No push, new worktree, environment or scientific run has been created.

## Performance acceptance

Compare existing `patch_apply` measurements against grouped application, separately from reader setup, inference, queue wait and checkpoint time. Report rows per second, queue depth/bytes, completed sweep coverage, oldest prediction age and Growth edges per second. No throughput improvement is claimed from unexecuted tests. A small fixture establishes correctness, not production throughput.
