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
4. Keep experiments and generated outputs outside the source tree. See the
   [artifact policy](docs/maintenance/artifacts.md).

For Morpion changes, start with the [operator guide](src/chipiron/environments/morpion/bootstrap/README.md)
and [runtime map](docs/architecture/morpion_bootstrap_runtime_map.md).
Check the active code path before relying on a dated example.
