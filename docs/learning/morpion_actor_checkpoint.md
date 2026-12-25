# Offline actor checkpoint contract

`learning.actor_checkpoint` persists one immutable CPU training boundary. It
reuses the existing named-weight digest, RNG recorder, deterministic private-RNG
epoch shuffle, artifact hashing, fsync and no-replace directory publication.
It does not register an actor in search or modify evaluator bundles.

`ActorTrainingPlan` fixes the seed, batch size, constant Adam learning rate and
gap/unit weighting. The dataset manifest separately fixes authenticated ancestry,
canonical-parent splitting, sampling and ordered selected pair identities.
`epoch_indices(count, epoch)` reproduces the schedule without consuming training
RNGs. `ActorCursor` records the next offset, epoch, actual Adam updates and skipped
tie batches. Its counts must describe a complete batch boundary. An end-of-epoch
offset is allowed before validation; advancing to the next epoch resets the offset
without an extra optimizer update.

`save_actor_checkpoint(path, actor, optimizer, dataset, plan, cursor,
validation_loss=...)` requires a new destination in an existing output directory
and nonempty training/validation partitions. The caller must exclusively own the
actor and serialize training with checkpoint writes. Each complete artifact has:

- `state.pt`: all actor tensors and the matching Adam state, without scalar-head
  optimizer entries. Parameters and moments must be finite CPU tensors.
- `actor_checkpoint.json`: actor role, architecture, representation, action order,
  achieved-return objective/reduction, corpus manifest, schedule/cursor, mode,
  ordered optimizer binding, Python/NumPy/Torch RNGs, named-weight/payload hashes,
  validation loss and execution identity.

Execution identity includes the strict-math profile, thread counts, Python and
dependency versions, machine architecture and hashes of the four actor source
modules. Resume requires equality. It is not a cross-version or cross-device
reproducibility promise; the eventual run handoff must also retain exact dependency
artifacts and full source provenance. The v1 checkpoint API is CPU-only.

The writer syncs staging files before exclusive no-replace publication and returns
`ActorCheckpointRef(path, sha256)`. It never retries publication. On failure it
retains staging or an unaccepted final directory for diagnosis. The last durably
accepted reference remains authoritative; never discover a replacement by scanning
directories. The caller must persist reference acceptance separately. Automatic
latest/best selection and its durable pointer are subsequent trainer work.

`load_actor_checkpoint(reference, dataset, plan, model_args)` checks the complete
artifact and expected contracts, validates raw Adam bindings and moment dtypes
before Torch can normalize them, and checks the artifact again after loading.
It constructs independent parameters and Adam storage, preserving the unused
scalar head's frozen status. Only after successful validation does it restore RNGs.
`restore_rng=False` supports inspection without changing process RNG state.

Keep distinct latest and best-validation references. Each references a complete
weights/Adam/RNG/cursor boundary; loading best weights must also load best Adam.
The checkpoint layer records the supplied validation loss but does not calculate
or certify it. The offline trainer must use the native pairwise validation mean,
including tied completed pairs, when selecting the best checkpoint.

Focused synthetic fixtures cover interrupted dropout training, a skipped tie batch,
bit-exact subsequent losses/weights/moments/RNG, independent storage, separate
latest/best states, schedule/cursor guards, malformed contracts and raw Adam state,
damaged/incomplete artifacts and failures before/after rename. They run only in
the owner's terminal and do not read scientific experiments or train on real pairs.
