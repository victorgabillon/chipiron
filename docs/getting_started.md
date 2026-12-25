# Installation and quickstart

The Python requirement and runtime dependencies are declared in
[project metadata](../pyproject.toml). Examples target Python 3.14; a higher version is not automatically qualified.
Select a released version deliberately; a development checkout can differ from PyPI.

Follow the [repository installation guide](https://github.com/victorgabillon/chipiron#installation)
for a selected released package and the separately reviewed Torch backend.
Do not resolve this application into a frozen scientific environment.

Application installation is separate from building these docs.
Inspect resolved dependencies and reuse an existing compatible environment where
possible. Preserve frozen scientific environments and record actual package origins.

Select the PyTorch CPU/CUDA/ROCm backend for the actual machine before resolving
application dependencies. These documentation requirements do not install Torch.
The ongoing Torch modernization is not a qualification of arbitrary new Torch
versions or permission to resume old scientific checkpoints with different producers.

The optional dashboard is installed with `chipiron[dashboard]`. The bootstrap
console command is `chipiron-bootstrap`. Start with the
[existing operator guide](../src/chipiron/environments/morpion/bootstrap/README.md)
and [lifecycle contract](morpion_run_lifecycle.md). Inspect `--help` and a dry-run
plan before any fresh launch. Resume uses the stored recipe, not fresh defaults.

The [Record guide](learning/morpion_dashboard.md) distinguishes a compact saved
preview from authenticated current-source verification. The offline actor is
implemented; live actor rollout activation and evaluator warm-start CLI are not.
No example on this page launches search, training, a migration or a download of models.
