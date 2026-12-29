# Recovery: continue accepted work

`accepted.json` is the sole authority in a compact workspace. Model files,
training results or native checkpoint directories that happen to exist are not
accepted merely because they were written. This distinction makes an interrupted
publication recoverable without guessing which candidate or optimizer is current.

## Resume a completed round

```bash
PYTHONPATH=src python -m chipiron.environments.nim.bootstrap \
  --work-dir /tmp/nim-manual --action first
PYTHONPATH=src python -m chipiron.environments.nim.bootstrap \
  --work-dir /tmp/nim-manual --action resume
```

`first` commits round one. `resume` reads the accepted settings and completes
the remaining configured rounds. Use `--action run` to execute all rounds
without the demonstration's uninterrupted/cold comparison. The same actions work
for Integer. Custom backend/profile choices must be supplied consistently.

To inspect a pending application update explicitly, use a separate destination:

```bash
PYTHONPATH=src python -m chipiron.environments.nim.bootstrap \
  --work-dir /tmp/nim-queued --action first
PYTHONPATH=src python -m chipiron.environments.nim.bootstrap \
  --work-dir /tmp/nim-queued --action second
PYTHONPATH=src python -m chipiron.environments.nim.bootstrap \
  --work-dir /tmp/nim-queued --action next
```

`second` completes the remaining rounds and commits a pending prediction batch.
`next` restores it, consumes it once, continues search and recommends. An empty
batch at a solved frontier is an explicit accepted no-op. The default `demo`
additionally proves equality against an uninterrupted control with two new
processes and distinct hash seeds; the manual sequence alone makes no such claim.

## What is preserved?

The accepted root closes over the immutable recipe, coordination state, frozen
validation rows, dataset/admission/comparison records, every candidate's own
weights and Adam state, Python/Torch training RNG, active evaluator generation,
application recommendation RNG, pending/applied updates and the backend's graph,
ordering, proof and search RNG checkpoint.

Recovery authenticates the complete file closure and semantic references before
constructing one mutable search graph. It validates each candidate parent and
the accepted incumbent, binds the actual root to the game recipe, and checks
the restored graph fingerprint and evaluator generation. Missing Adam is an
error, never permission to start a fresh optimizer. Saved candidate RNG bytes
must match their recorded digest, and resumed training must start from that
candidate parent's recorded RNG; another candidate's valid stream is refused. Losing candidates continue
their own history rather than adopting the winner's weights.

## Interruption boundaries

| Interruption | Recovery behavior |
|---|---|
| Private training or result publication | Return to the preceding complete accepted round; orphan files do not select state |
| Failure after mutation, during a round or `next` | Fence that in-memory incarnation; cold restore before further work |
| Uncertain atomic root replacement | Fence the process; reread the durable root to determine what committed |
| Already accepted update submitted again | Do not apply it twice |
| Changed recipe, source, backend binary or dependency identity | Refuse incompatible continuation |

The ordinary owner holds an exclusive filesystem lock and checks the accepted
root has not changed. Outputs are content-addressed under `objects/`; coordinated
reader inputs use `pipeline/prepared_inputs_v1`; native cuts live under
`checkpoints/`. Callers use the recovery API and do not infer acceptance by
enumerating these directories. This layout is still one supported compact
filesystem implementation, not a storage-provider abstraction.

## Compatibility is explicit

New roots use `compact_bootstrap_v2`. The recipe binds configuration, executable
sources and exact runtime identities. Existing pre-extraction Integer roots keep
their original schema and source identity; preserve their original checkout and
environment to resume them. This change does not migrate or overwrite them.

Python and Rust checkpoint encodings remain backend-specific. Equal game
observations or equal learned weights do not imply interchangeable checkpoints.
Changing a model family, target policy, recommendation algorithm or environment
is a new experiment identity, not an unnoticed continuation.
