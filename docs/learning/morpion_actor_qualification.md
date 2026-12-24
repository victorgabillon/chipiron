# Offline actor qualification boundary

P3 requires `algorhino-coral==0.2.1`. The CI CPU constraints match that requirement.
The candidate package override in `.github/ci-source-contracts.json` binds every
Coral package member to the verified public wheel. The historical package map and
Chipiron replay reference remain unchanged; old scientific environments keep their
original dependency identities.

Public Coral wheel SHA256:
`342e510b9bd6d0cc955af67b408ec48e21ddc9d34451dae2753a18a18dc4dba5`.
Publishing commit `6ed4325242907859f8f56a9831c564834c21df86`, tree
`ba83b733f5b6b84b75c41ac9df8eb2836432c263`. Both Transformer classes export the
qualified original-index-aligned `encode_entities` API.

Focused data, model/objective, checkpoint, trainer and interface receipts cover
18, 58, 40, 25 and 51 passing cases respectively. The separate readiness gate
replayed all three authenticated historical pairs with zero optimizer updates.
Its 160-update synthetic fixture passed loss, value-head exclusion and independent
checkpoint/Adam recovery checks. Initial synthetic preference accuracy was already
100%; the demonstrated learning improvement is the reduction in native loss.
These are correctness and synthetic learnability results, not scientific strength.

The readiness tests require explicit owner inputs. The final qualification report must bind
their successful dedicated receipt and unchanged test/runtime bytes, and must
identify any exact opt-in skips separately from executed cases. Do not silently
count skipped tests as passed or broaden skip allowances. Historical comparisons
must never be included in optimization.

Main `3a98b9cb7b182e0cfb7ac76e25a5035029f3da4b`, including C's merged PR #174,
was locally merged as `004498e523989a16804857dc4ede8d6522d9dccf`, tree
`bcb03e4ea98bf5e41c65543f24fc9662c6151637`. All actor runtime bytes were preserved;
`iter_action_history` now belongs to the candidate itself. The additional
initialization receipt passed all three cases: both deliberately incorrect rankings
reversed through learning, and evaluator tensor copying preserved independent actor
ownership. This used 65 synthetic updates and zero scientific training updates.
The original successful readiness gate is not repeated. See
[initialization](morpion_actor_initialization.md).

C has agreed to integrate the Growth publication and prediction-origin corrections
first with Coral 0.2.0 and reconciles PR #170's shared validation policy. Adopt the
actual verified merged main containing both, retain independently reviewable actor
commits, then qualify the exact combined final source once.
Do not interrupt or duplicate C's existing qualification. The Coral matching,
refusal and historical-identity checks are specified in
[Coral acceptance](morpion_coral_acceptance.md). Reuse applicable receipts while
retaining strict dependency/producer identities. The remaining production work for
live rollout execution is documented in
[live actor integration](morpion_actor_live_rollouts.md).

The owner approved **installed NORMAL + five targeted cases**, with
`full_qualification=false`. This supersedes the earlier requirement for an actor
FULL. Use `.github/ci-pedantic-tests.json`, `scripts/ci_test_metrics.py` and
`scripts/ci_validation.py` from C's reconciled base; do not introduce another
classification or selection implementation. Collect the complete standard reference
with `--ci-profile=pedantic --collect-only`; execute NORMAL with
`--ci-profile=normal` and the unchanged `not integration and not external_data`
expression. Require the exact reviewed manifest intersection as the exclusions;
all unclassified actor and Coral tests remain ordinary selected cases.

Execute these five omitted cases once in a separate targeted pass with the same
plugin and `--ci-profile=pedantic`:

- `tests/environments/test_morpion_t2_ema_integration.py::test_installed_native_d_training_activation_and_recovery[mlp_10-1.0]`
- `tests/environments/test_morpion_t2_ema_integration.py::test_installed_native_d_training_activation_and_recovery[transformer_v1-1.0]`
- `tests/environments/test_morpion_t2_ema_integration.py::test_installed_native_d_training_activation_and_recovery[transformer_v1-0.1]`
- `tests/environments/test_morpion_continuous_native_lifecycle.py::test_actual_native_resume_and_settled_fork`
- `tests/environments/test_morpion_fork.py::test_complete_independent_fork`

Keep the existing installed-source, dependency-identity, build, static,
independent-collection, branch/subprocess coverage, integration and recovery gates.
Record exact selected, excluded and targeted IDs, complete test phases, the profile
and manifest hash, final commit/tree and installed artifacts. Reject unexpected
skips, missing/duplicate executions and worker disagreement. Review any coverage
loss in changed code; do not claim FULL coverage or combine different sources.

Account for overlapping integration cases from completed NORMAL evidence only
after proving the same installed source, dependencies, required runtime configuration,
exact node identity, passing phases and preservation guards. Record each reused ID
and receipt. Execute the distinct installed Coral acceptance and any acceptance case
without equivalent evidence, including separately required runtime/instrumentation
checks. Reuse local dependencies without modifying frozen donors; any separate
installed qualification prefix requires the owner's approval.

No scientific training, policy activation, remote merge or package publication is
part of this implementation qualification.
