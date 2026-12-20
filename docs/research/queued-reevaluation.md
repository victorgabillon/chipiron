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

The continuation command and policy-enabling transition remain required work. No push, new worktree, environment or scientific run has been created.

## Focused evidence reviewed on 2026-12-20

Owner evidence: `/home/pompote/oldata/victor/audits/reevaluation-queue-check-XXdyQOvb`.

- 34 tests passed in 51.80 seconds; JUnit reports zero failures, errors or skips.
- Commit before/after: `bf56324fb46856a4bd966311a9ef77f9878996b2`.
- Tree before/after: `80747872e3751383502a6f3643d7fd6b691e4a7e`; clean status and empty source diffs.
- Verified log SHA-256: `a27634b90eb394f2d3190c1ebab002bd46b757bf0fa4a6f96361dc774d5ab5e7`.
- Python 3.14.10, CPU Torch 2.14.1+cpu, Anemone 0.6.0, pytest 9.2.0.

These results establish the focused queue cases, not integrated qualification or production throughput. The later checkpoint-review scripts do not change the tested worker implementation.

The saved experiment has a closed `operator_SIGINT` endpoint with confirmed shutdown, no forced cleanup and no reported worker failure. Its recorded consumed time is 15,114.346812603995 seconds of 43,200, leaving 28,085.653187396005 seconds (7h 48m 06s). The read-only process snapshot found the dashboard but no scientific worker. Available disk was 114.48 GiB and available RAM approximately 69 GiB. These are review-time measurements, not future launch guarantees.

Generation 54 retains a pending reevaluation proposal, a suspended extraction and a reserved promotion comparison. Ordinary managed resume classifies this interrupt as requiring explicit recovery. A code upgrade also conflicts with the original producer and supervisor identities. Do not remove these checks or re-label old capsules. Interrupted jobs must retain their original deadlines; an expired unaccepted job needs the existing explicit lifecycle disposition, not a renewed clock. Accepted candidates and Adam states must remain untouched.

### Next owner gate: verify the saved payloads

The command below performs one read-only checkpoint restoration and authenticates all nine accepted model bundles, loads their Adam states, checks the pending reevaluation proposal and reports interrupted-job clocks. It runs with the original frozen installation. It does not execute pytest, grow the tree, take an optimizer step, settle jobs, enable the queue or launch an experiment.

It creates one `queue-resume-review-*` audit directory with `review.log`, exit codes, source identity before/after and `result/REVIEW.json`. It reuses the existing environment with no downloads. Reserve 4 GiB for temporary reader scratch while retaining the existing 20 GiB experiment free-space floor; the script checks 24 GiB free on the experiment filesystem and 4 GiB on the evidence filesystem. The wall-time ceiling is 900 seconds plus at most 20 seconds for shutdown; it is not an estimate of expected duration. No scientific time is added or consumed.

```bash
if bash /home/pompote/oldata/victor/chipiron-t2-20261217/scripts/review_queued_reevaluation_resume.sh \
  /home/pompote/oldata/victor/audits/chipiron-t2-ema-20261218/runtime-bee248a3-anemone060-01/env/bin/python \
  /home/pompote/oldata/victor/experiments/morpion-bootstrap-family-20261220-005403 \
  /home/pompote/oldata/victor/audits; then
  printf 'Saved-state review completed. Return the printed evidence directory.\n'
else
  printf 'Stopped. Preserve the printed evidence and logs.\n'
fi
```

The saved-state review itself has not yet been executed. After its evidence returns, the remaining work is the explicit source/scheduling transition, its focused validation and one integrated qualification before the owner continuation command. The new source must have its own producer provenance, with original historical capsules retained. The existing watchdog-only recovery does not supply that transition.

## Performance acceptance

Compare existing `patch_apply` measurements against grouped application, separately from reader setup, inference, queue wait and checkpoint time. Report rows per second, queue depth/bytes, completed sweep coverage, oldest prediction age and Growth edges per second. No throughput improvement is claimed from unexecuted tests. A small fixture establishes correctness, not production throughput.
