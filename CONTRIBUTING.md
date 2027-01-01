# Contributing to Chipiron

Start with the [installation guide](README.md#installation) for the application.
For a source change, reuse a compatible development environment, separate from
frozen scientific installations, and the [development extras](README.md#contributing).
The full chess setup downloads
data and engines. Most focused checks can use existing local dependencies.

## Before opening a pull request

1. Reproduce the issue or describe the behavior you want to add.
   Find a test that can distinguish the desired outcome from the old behavior.
2. Follow [the testing guide](docs/testing.md) for relevant checks and
   [CI scope](docs/ci_validation.md) for what GitHub will verify.
3. Describe the behavior change, tests run and remaining risks. For persistence
   changes, explain what happens to old data and how recovery is tested.
   For performance claims, include the baseline, workload and elapsed time.
   For consequential replacements, briefly identify the reused mechanism, its real
   caller, the reason direct reuse was insufficient and the fate of the previous
   path. Link the nearest architecture decision instead of creating another report.
4. Keep experiments and generated outputs outside the source tree. See the
   [artifact policy](docs/maintenance/artifacts.md).

For Morpion changes, start with the [operator guide](src/chipiron/environments/morpion/bootstrap/README.md)
and [runtime map](docs/architecture/morpion_bootstrap_runtime_map.md).
Check the active code path before relying on a dated example.

For Python/native search changes, review the owned
[capability inventory](specs/capabilities.json) and
[engineering parity contract](docs/architecture/engineering_parity.md). Add paired
success/refusal evidence or document an intentional support difference. A discovered
extension needs a support decision; updating a fingerprint alone is not that decision.
Keep upstream candidate, pinned native build and installed consumer results distinct.
Run `make test-capabilities` with the compatible existing `PYTHON` before pushing
changes to discovered consumers or their support declarations.

Material optimizations need output/refusal parity and a deterministic work bound
through the application consumer. Demonstrate that a prior inefficient path or a
test-only bypass fails the guard. Use counts, scaling and controlled interleavings;
keep machine-dependent timing thresholds out of ordinary CI. Review intentional
relaxations with measured tradeoffs and replacement protection. The
[runtime map](docs/architecture/morpion_bootstrap_runtime_map.md#computational-contracts-and-their-consumers)
links current Morpion protections and their limits.

Use one accountable maintainer for a task. A small bug fix needs a reproducing
behavioral check, its implementation and a concise result; it does not need a
separate design document, audit directory or multi-agent handoff. Split larger
work into independently verifiable behaviors, not separate test and implementation
projects. Ask about scientific meaning or a consequential public contract when it
is unresolved; reuse decisions and authorization already supplied for the task.

Local focused checks are development feedback. Use the approved CI selection and
evidence contract for integration, and reserve scientific execution and publication
for their explicit authorization. Do not silently add FULL or whole-workspace
cleanup as a new gate. Record a pending required gate without claiming completion.
