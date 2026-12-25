[![python](https://img.shields.io/badge/Python-3.14-blue)](https://www.python.org)
[![Checked with mypy](http://www.mypy-lang.org/static/mypy_badge.svg)](http://mypy-lang.org/)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)
[![linting: pylint](https://img.shields.io/badge/linting-pylint-yellowgreen)](https://github.com/PyCQA/pylint)
![Tests](https://github.com/victorgabillon/chipiron/actions/workflows/ci.yaml/badge.svg)
[![pytorch](https://img.shields.io/badge/-PyTorch-EE4C2C.svg?style=flat&logo=pytorch)](https://pytorch.org)
[![Pyright](https://img.shields.io/badge/pyright-type%20checked-blue)](https://github.com/microsoft/pyright)

# Chipiron

Chipiron is a Python framework for game-playing agents, generic tree search and
learned state evaluators. It supports chess, Morpion Solitaire (5T), checkers and
integer reduction. Game-specific code lives under `src/chipiron/environments/`;
Morpion's evaluator/training/bootstrap implementation is under its `morpion/`
subdirectory.

`main` is the current development line. The September canonicalization work is
retained as historical
[ancestry and audit evidence](docs/maintenance/canonicalization.md). For Morpion execution and ownership, start with the
[bootstrap source map](docs/architecture/morpion_bootstrap_runtime_map.md).
Its opening links point to the source for later changes to publication,
reevaluation and continuation. The [Morpion glossary](GLOSSARY.md) explains
run counters, training and comparison evidence, and Record verification.

Store new experiments, models, datasets and run logs outside this checkout, using
configuration-driven paths. See [artifact policy](docs/maintenance/artifacts.md),
[dependency provenance](docs/maintenance/reproducibility.md), and the
[small maintenance backlog](docs/maintenance_backlog.md). The
[dependency reconciliation](docs/maintenance/cross_repo_reconciliation.md)
supersedes the September Coral release blocker. Check [project requirements](pyproject.toml)
for new builds and the recorded software identity for an existing run.

Repository-local Codex methods are available by explicit invocation:
[`$chipiron-handoff`](.agents/skills/chipiron-handoff/SKILL.md),
[`$chipiron-diagnose`](.agents/skills/chipiron-diagnose/SKILL.md) and
[`$chipiron-design`](.agents/skills/chipiron-design/SKILL.md).
They reuse the existing instructions, evidence and validation policy.

## Acknowledgments

- Built on top of [python-chess](https://github.com/niklasf/python-chess) and its Rust version [shakmaty](https://github.com/niklasf/shakmaty)
- Integrates code from [chessboardjs](https://github.com/oakmac/chessboardjs/) in the website

## Play Online against Chipiron

Play at
[this website](https://chipiron-759534873716.europe-west1.run.app/) !

---

## Related Projects

- [Anemone](https://github.com/victorgabillon/anemone) provides tree search and rollout mechanics.

- [Coral](https://github.com/victorgabillon/coral) provides neural network models.

- [shakmaty_python_binding](https://github.com/victorgabillon/shakmaty_python_binding):
  Python bindings for the Rust chess library [shakmaty](https://github.com/niklasf/shakmaty).

- [parsley-coco](https://github.com/victorgabillon/parsley_coco):
  A generic parsing library, installed from PyPI as `parsley-coco` and
  imported in Python as `parsley`.

- [chipiron-website](https://github.com/victorgabillon/chipiron-website):
  Source code for the website where you can play against Chipiron online.

---

## Quickstart

For chess and the graphical launcher, use a dedicated Python 3.14 environment
with the [system prerequisites](#requirements). The full setup downloads data,
Syzygy tables and Stockfish. For source contributions, see
[CONTRIBUTING.md](CONTRIBUTING.md).

```bash
git clone https://github.com/victorgabillon/chipiron.git
cd chipiron
cp .env.example .env  # optional local path overrides; never commit this file
make init
python3 -m chipiron.scripts.main_chipiron
```

For Morpion Solitaire, use the [bootstrap operator guide](src/chipiron/environments/morpion/bootstrap/README.md)
and [managed run lifecycle](docs/morpion_run_lifecycle.md).
With a compatible installation, inspect a run without starting workers.

```bash
chipiron-bootstrap status --work-dir /path/to/run
```

## Requirements

Use Python 3.14 and pip. See [pyproject.toml](pyproject.toml) for Python
dependencies and optional extras.

- The Make targets for downloads use Make, curl, wget and tar.
- GUI use may require tkinter and libxcb-cursor0 on Linux.
- Some source builds require a C compiler or Rust toolchain.
- Use zstd to decompress Lichess PGN databases.

## Installation

Reuse a compatible existing environment when available. Setup can download
Python dependencies as well as assets; review backend and toolchain needs first.

### Public package

The upcoming 0.3.0 release requires Python 3.14 or newer. Until it is published,
PyPI's 0.2.4 package does not contain the functionality described on `main`.
See the [changelog](CHANGELOG.md) and [release procedure](docs/releasing.md).
After publication, install into a dedicated compatible environment:

```bash
python -m pip install "chipiron==0.3.0"
# Optional operator dashboard:
python -m pip install "chipiron[dashboard]==0.3.0"
chipiron-bootstrap --help
```

The 0.3.0 dependency line uses native PyTorch 2.16, Coral 0.3.0 and Anemone
0.8.0. Release qualification uses the exact verified public library distributions
and CPU Torch 2.16.0+cpu. Check publication and qualification status before installing:
a merged development version is not a public release or a scientific migration.
TorchScript and historical object-pickle trainer loading are retired. Preserve
old artifacts with their original environments; never disable safe loading to
make an old checkpoint load under a new runtime.

Core installation includes Torch and Qt even for headless use. Choose a compatible
Torch backend before installation; generic package resolution can download large
GPU runtimes. Reuse an existing compatible installation or reviewed local wheels
where possible. The dashboard extra adds Streamlit; it does not start a search.

Qualification targets CPython 3.14 on Linux with CPU Torch. The pure-Python wheel
does not imply equivalent platform support for its native dependencies. In
particular, the reviewed Rust chess-binding wheel targets Linux x86-64; other
platforms may require Rust and a source build. Qt also has platform and system
library requirements. Windows, macOS, ARM64 and alternate Torch backends have not
received equivalent scientific qualification.

The package includes configured YAML resources and both dashboard HTML components,
but no complete scientific experiment, trained-model collection, Stockfish or
Syzygy installation. Source-development commands need the Git checkout; the sdist
is a build distribution, not a complete contributor or experiment archive.

Keep historical experiments in their original environments. Ordinary resume
requires recorded source, dependency and recipe identities; installation of a new
package never authorizes migration. Historical Coral 0.2.x scientific runs cannot
silently resume under Coral 0.3.0, and no compatibility bridge is supplied. See
[reproducibility](docs/maintenance/reproducibility.md).

### Using Make

Use `make requirements` to install Chipiron and its core dependencies in
editable mode in the active environment. The [Makefile](Makefile) also offers
these setup targets.

| Target | Additional setup |
| --- | --- |
| `make init` | Installs the project and requests external data, Syzygy tables and Stockfish. |
| `make init-no-syzygy` | Runs the setup without requesting Syzygy tables. |
| `make stockfish` | Requests the configured Stockfish binary alone. |

Check the configured download URLs and platform assumptions before running
these targets. The default engine binary targets Linux x86-64 with AVX2.

#### (Optional) Using Conda

<details>
<summary>Click here for detailed instructions with conda</summary>

```bash
git clone https://github.com/victorgabillon/chipiron.git
cd chipiron
conda create --name chipiron3.14 python==3.14
conda activate chipiron3.14
conda install -c conda-forge tk=*=xft_* # to fix graphical problems with tkinter
make init
```
</details>

---

### Docker

Docker publication is **deferred for 0.3.0**. Existing Docker Hub images are
historical and must not be interpreted as the qualified 0.3.0 package. The release
workflow has no Docker build, registry credentials or image push. The retained
Dockerfile is a development starting point requiring separate dependency, asset,
platform and installed-wheel acceptance before future publication.

An explicitly reviewed local development build can use:
```bash
docker build -t chipiron-x11 .
```

After the local build, run the image with GUI support.
```bash
sudo docker run --rm \
  -e DISPLAY=$DISPLAY \
  -v /tmp/.X11-unix:/tmp/.X11-unix \
  --network=host \
  -u $(id -u):$(id -g) \
  chipiron-x11
```

## Usage

The examples below use the game launcher from the repository root.
Choose a script with `--script_name` and supply its YAML file with
`--config_file_name` when needed. Morpion bootstrap has its own installed
`chipiron-bootstrap` entrypoint.

### Base case with a GUI to play against chipiron or watch it play

Starts a gui to choose your options of play.

```console
python3 -m chipiron.scripts.main_chipiron
```

### Other Scripts:

#### One match:

Play a match between two players.

```console
python3 -m chipiron.scripts.main_chipiron --script_name one_match --config_file_name src/chipiron/scripts/one_match/inputs/base/exp_options.yaml
```

#### League

Run a league of selected players and compute their Elo ratings.

```console
python3 -m chipiron.scripts.main_chipiron --script_name league
```

#### Train a neural network on a labelled dataset

Train a neural network on a database of labelled boards.

```console
python3 -m chipiron.scripts.main_chipiron --script_name learn_nn --config_file_name src/chipiron/scripts/learn_nn_supervised/exp_options.yaml
```

---

## Documentation

See the [hosted API reference](https://chipiron.readthedocs.io/en/latest/).
Some source pages reference legacy modules. Check your revision for current imports.

To build and view the documentation locally:

```bash
cd docs
make clean
make html
xdg-open _build/html/index.html
```

---

## Testing

For a prepared development environment, choose the smallest relevant test
selection. The Make targets run the test stage only.

| Target | Selection |
| --- | --- |
| `make test-fast` | Representative cases without coverage. |
| `make test-pr` | Broader feedback excluding exhaustive cases, without coverage. |
| `make test-normal` | Standard selection excluding reviewed pedantic cases, with coverage. |
| `make test-full` or `make test-pedantic` | Standard selection including pedantic cases, with coverage. |

These targets exclude integration and external-data markers. Installed
qualification also checks the built distribution, dependency identity,
static analysis, coverage and relevant integration and recovery contracts.
Use [the testing guide](docs/testing.md) to choose targeted expensive cases
and distinguish routine qualification from FULL.

Run `tox` for the default environments in [pyproject.toml](pyproject.toml).
`tox -e tooling` checks tool versions. `tox -e py314` builds and tests the
installed wheel. `tox -e ruff` checks formatting and lint.
`tox -e static` requires clean strict mypy, Pyright and Pylint results.
The Tox test profile defaults to **pedantic**, including reviewed expensive cases.
Set `CHIPIRON_CI_PROFILE=normal` to request NORMAL explicitly. A component selection
remains targeted validation even when invoked with `make test-full`; it does not
establish a complete installed FULL qualification.
See [CI validation](docs/ci_validation.md) for the hosted profiles.

### Coverage

Some integration tests spawn subprocesses, including full Chipiron runs. To
ensure coverage is collected from those processes, coverage is configured in
`pyproject.toml` with `patch = ["subprocess"]`.

Use the metrics runner through Make or tox when collecting validation evidence.
Standalone pytest runs can help diagnose a failure. Their coverage alone cannot
establish which profile or installed distribution was tested.

### Integration testing

The [CI integration job](.github/workflows/ci.yaml) checks the installed
candidate against [a chess match](tests/integration_test/one_match/test_integration.py),
[Morpion training](tests/environments/test_morpion_continual_training.py),
[publication](tests/environments/test_morpion_continual_publication.py)
and [checkpoint parity](tests/environments/test_morpion_checkpoint_parity.py).
Use its environment and selection when investigating a failed integration test.

---

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md) before opening a pull request.

For development and testing, use the extras declared in `pyproject.toml`:

```bash
python -m pip install -e '.[test,lint,typecheck,dev]'
```

The development extras include tools for the following tasks.

- Type checking (mypy)
- Linting (pylint, ruff)
- Testing (pytest, tox)
- Documentation building (sphinx)
- Code formatting and development tools

The pre-commit hooks use the pinned Ruff from your active Python environment.
Install the development extras before installing the hooks.

```bash
pre-commit install
```

---

## License

This project is licensed under the GPL-3.0 License - see the [LICENSE](LICENSE) file for details.

---

## Contact

For questions or support, please open an [issue](https://github.com/victorgabillon/chipiron/issues).
