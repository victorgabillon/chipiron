<h1>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/brand/Chipiron-horizontal.png">
    <source media="(prefers-color-scheme: light)" srcset="docs/brand/Chipiron-horizontal.svg">
    <img alt="Chipiron" width="344" src="https://raw.githubusercontent.com/victorgabillon/chipiron/main/docs/brand/Chipiron-horizontal.png">
  </picture>
</h1>

**Explore possible futures.** Chipiron is an open-source platform for building
and studying game-playing AI.

**[Play chess and checkers against Chipiron online →](https://chipiron-759534873716.europe-west1.run.app/)** · No installation required.

Chipiron searches sequences of moves, evaluates the positions they lead to and
chooses a move. The squid in our logo traces those possibilities with its arms.
The orange dot marks its choice.

Use the chess application to play or watch two agents compete. Explore how neural
networks learn from search in Morpion Solitaire, or follow the bounded
[Integer Reduction](docs/architecture/bootstrap_integer_reduction.md) and
[adversarial Nim](docs/bootstrap/nim.md) applications, which share a
persistent Bootstrap learning engine.

[Install locally](#installation) ·
[Bootstrap examples](#persistent-bootstrap-examples) ·
[Morpion research](#search-and-learning-with-morpion-solitaire) ·
[Documentation](https://chipiron.readthedocs.io/en/stable/) ·
[PyPI](https://pypi.org/project/chipiron/)

[![PyPI](https://img.shields.io/pypi/v/chipiron)](https://pypi.org/project/chipiron/)
[![CI](https://github.com/victorgabillon/chipiron/actions/workflows/ci.yaml/badge.svg?branch=main)](https://github.com/victorgabillon/chipiron/actions/workflows/ci.yaml?query=branch%3Amain)
[![Documentation: stable](https://img.shields.io/badge/docs-stable-blue)](https://chipiron.readthedocs.io/en/stable/)
[![Python compatibility](https://img.shields.io/badge/Python-3.14%2B-blue)](https://pypi.org/project/chipiron/)

## Quickstart

### Play in your browser

[Open the game boards](https://chipiron-759534873716.europe-west1.run.app/) and choose
**Chess** or **Checkers**. You play White; Chipiron replies as Black. In chess,
try moving the pawn from e2 to e4. In checkers, select a White piece and a marked
destination. Each game keeps its place while you switch between boards.

### Play locally

To play locally or watch agents play, use the graphical launcher from a source
checkout. First read the [requirements](#requirements) and choose a compatible
Python 3.14 environment and PyTorch backend.

**The full chess setup downloads dependencies, data, Syzygy tables and Stockfish.**
Review the [Make setup targets](#using-make) before running it; reuse compatible
installed dependencies and locally available assets where possible.

```bash
git clone https://github.com/victorgabillon/chipiron.git
cd chipiron
cp .env.example .env  # optional local path overrides; never commit this file
make init
python3 -m chipiron.scripts.main_chipiron
```

## Persistent Bootstrap examples

From the current source checkout and an existing compatible project environment:

```bash
PYTHONPATH=src python -m chipiron.environments.integer_reduction.bootstrap --work-dir /tmp/my-integer
PYTHONPATH=src python -m chipiron.environments.nim.bootstrap --work-dir /tmp/my-nim
```

Use new destinations. These complete examples train independent Coral candidates,
compare them, activate accepted models and verify continuation in fresh processes.
Rounds, candidate counts and MLP settings are configurable. Integer supports
Python and an explicitly selected existing Rust binding; Nim currently supports
Python only. Python's default Integer recommendation remains sampled; deterministic
backend comparisons use a separately named profile.

The compact engine is bounded, sequential scalar regression with source-bound
recovery. Morpion retains its production scheduling, EMA and resource ownership.
These source capabilities do not imply a new package release or scientific result.
Start with the [Bootstrap tutorials](docs/bootstrap/index.md),
[architecture and measured costs](docs/bootstrap/architecture.md), and
[development documentation](https://chipiron.readthedocs.io/en/latest/docs/bootstrap/index.html).

## Search and learning with Morpion Solitaire

Morpion Solitaire is a single-player pencil-and-paper game. Starting from a
36-point cross, each move adds a point and a line of five points under the game's
line-placement rules. Chipiron's 5T research environment uses it to study a simple
question: can learning from explored positions help a search find longer games?
The score counts moves after the starting cross, not the initial points.

Search generates explored positions, value estimates and, where available,
exact terminal evidence. Models learn from that information. Passing a run's
acceptance checks makes a candidate eligible to guide search; actual activation
is a separate step that installs the selected evaluator. Acceptance alone does
not mean a running search uses that model. The current research asks when this
feedback helps find longer games;
the pipeline's existence is not evidence that every training round improves play.

```text
Search → positions, values and evidence
                    ↓
              Train candidate
                    ↓
           Acceptance checks
                    ↓
       Activate selected evaluator
                    ↓
            Guide later search
```

The implemented pipeline supports managed runs, candidate-specific training,
reevaluation and checkpoint recovery. Training targets follow the selected run
recipe. A prediction or a value backed up from descendants is not an achieved
game score; comparisons of playing strength need legal continuation evidence.

Offline action-comparison data and actor training are also available. Connecting
that actor to live rollout sampling and refresh remains future work in the
published line.

Start with the [operator guide](https://github.com/victorgabillon/chipiron/blob/main/src/chipiron/environments/morpion/bootstrap/README.md),
[managed lifecycle](https://github.com/victorgabillon/chipiron/blob/main/docs/morpion_run_lifecycle.md) and [glossary](https://github.com/victorgabillon/chipiron/blob/main/GLOSSARY.md).
With a compatible installation, this command inspects a run without starting workers:

```bash
chipiron-bootstrap status --work-dir /path/to/run
```

## Requirements

Use Python 3.14 and pip. See [pyproject.toml](https://github.com/victorgabillon/chipiron/blob/main/pyproject.toml) for Python
dependencies and optional extras.

- The Make targets for downloads use Make, curl, wget and tar.
- GUI use may require tkinter and libxcb-cursor0 on Linux.
- Some source builds require a C compiler or Rust toolchain.
- Use zstd to decompress Lichess PGN databases.

## Installation

Reuse a compatible existing environment when available. Setup can download
Python dependencies as well as assets; review backend and toolchain needs first.

### Public package

Use [PyPI](https://pypi.org/project/chipiron/) for released packages and the
[changelog](https://github.com/victorgabillon/chipiron/blob/main/CHANGELOG.md) for versioned changes. In your chosen environment:

```bash
python -m pip install chipiron
# Alternatively, include the optional operator dashboard:
python -m pip install 'chipiron[dashboard]'
chipiron-bootstrap --help
```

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
[reproducibility](https://github.com/victorgabillon/chipiron/blob/main/docs/maintenance/reproducibility.md).

The current dependency line uses eager PyTorch modules. Historical TorchScript
and object-pickle trainer loading are retired. Preserve old artifacts with their
original environments; never disable safe loading to force a checkpoint to load.

### Using Make

Use `make requirements` to install Chipiron and its core dependencies in
editable mode in the active environment. The [Makefile](https://github.com/victorgabillon/chipiron/blob/main/Makefile) also offers
these setup targets.

| Target | Additional setup |
| --- | --- |
| `make init` | Installs the project and requests external data, Syzygy tables and Stockfish. |
| `make init-no-syzygy` | Runs the setup without requesting Syzygy tables. |
| `make stockfish` | Requests the configured Stockfish binary alone. |

Check the configured download URLs and platform assumptions before running
these targets. The default engine binary targets Linux x86-64 with AVX2.

### Conda setup and local Docker development

#### Conda


```bash
git clone https://github.com/victorgabillon/chipiron.git
cd chipiron
conda create --name chipiron3.14 python==3.14
conda activate chipiron3.14
conda install -c conda-forge tk=*=xft_* # to fix graphical problems with tkinter
make init
```


#### Docker

Docker publication remains **deferred for 0.4.0**, as for 0.3.0. Existing Docker Hub
images are historical and must not be interpreted as a qualified package. The release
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

### Play or watch a game

Open the graphical launcher and choose the players.

```console
python3 -m chipiron.scripts.main_chipiron
```

### Other scripts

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

Use the [released documentation](https://chipiron.readthedocs.io/en/stable/) for
an installed release, or [development documentation](https://chipiron.readthedocs.io/en/latest/)
when working on `main`.

- [Game and research concepts](https://github.com/victorgabillon/chipiron/blob/main/docs/concepts.md)
- [Morpion dashboard and Record replay](https://github.com/victorgabillon/chipiron/blob/main/docs/learning/morpion_dashboard.md)
- [Search and learning ownership](https://github.com/victorgabillon/chipiron/blob/main/docs/architecture/morpion_bootstrap_runtime_map.md)
- [Offline actor and future live rollout work](https://github.com/victorgabillon/chipiron/blob/main/docs/learning/morpion_actor_live_rollouts.md)
- [Building the documentation](https://github.com/victorgabillon/chipiron/blob/main/docs/README.md)
- [Historical material](https://github.com/victorgabillon/chipiron/blob/main/docs/history.md)

## Related projects

Chipiron brings together independently usable libraries:

| Project | Responsibility | Distribution / import |
| --- | --- | --- |
| [Atomheart](https://github.com/victorgabillon/atomheart) | Game rules, states and transitions | `atomheart` / `atomheart` |
| [Valanga](https://github.com/victorgabillon/valanga) | Shared game protocols and value types | `valanga` / `valanga` |
| [Anemone](https://github.com/victorgabillon/anemone) | Game-independent search and rollouts | `algorhino-anemone` / `anemone` |
| [Coral](https://github.com/victorgabillon/coral) | Neural models and evaluation | `algorhino-coral` / `coral` |
| [Parsley Coco](https://github.com/victorgabillon/parsley) | General-purpose dataclass configuration | `parsley-coco` / `parsley` |

The [website repository](https://github.com/victorgabillon/chipiron-website)
contains the web app for chess and 8×8 checkers. See
[desktop and mobile screenshots of both games](https://github.com/victorgabillon/chipiron-website/blob/main/docs/review/README.md).

Chess support also uses
[shakmaty Python bindings](https://github.com/victorgabillon/shakmaty_python_binding).

## Contributing

Start with [CONTRIBUTING.md](https://github.com/victorgabillon/chipiron/blob/main/CONTRIBUTING.md) and the [testing guide](https://github.com/victorgabillon/chipiron/blob/main/docs/testing.md).
Keep generated experiments, datasets, models and logs outside the source checkout;
see the [artifact policy](https://github.com/victorgabillon/chipiron/blob/main/docs/maintenance/artifacts.md). Development setup and
scientific qualification are separate tasks. [AGENTS.md](https://github.com/victorgabillon/chipiron/blob/main/AGENTS.md) contains
AI-agent instructions; human contributors should start with the contributor guide.

For Codex-assisted work, the explicit skills are
[`$chipiron-handoff`](https://github.com/victorgabillon/chipiron/blob/main/.agents/skills/chipiron-handoff/SKILL.md),
[`$chipiron-diagnose`](https://github.com/victorgabillon/chipiron/blob/main/.agents/skills/chipiron-diagnose/SKILL.md) and
[`$chipiron-design`](https://github.com/victorgabillon/chipiron/blob/main/.agents/skills/chipiron-design/SKILL.md).
Maintainers should also read the [release guide](https://github.com/victorgabillon/chipiron/blob/main/docs/releasing.md).

### Development extras and test selection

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

#### Testing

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
Use [the testing guide](https://github.com/victorgabillon/chipiron/blob/main/docs/testing.md) to choose targeted expensive cases
and distinguish routine qualification from FULL.

Run `tox` for the default environments in [pyproject.toml](https://github.com/victorgabillon/chipiron/blob/main/pyproject.toml).
`tox -e tooling` checks tool versions. `tox -e py314` builds and tests the
installed wheel. `tox -e ruff` checks formatting and lint.
`tox -e static` requires clean strict mypy, Pyright and Pylint results.
The Tox test profile defaults to **pedantic**, including reviewed expensive cases.
Set `CHIPIRON_CI_PROFILE=normal` to request NORMAL explicitly. A component selection
remains targeted validation even when invoked with `make test-full`; it does not
establish a complete installed FULL qualification.
See [CI validation](https://github.com/victorgabillon/chipiron/blob/main/docs/ci_validation.md) for the hosted profiles.

#### Coverage

Some integration tests spawn subprocesses, including full Chipiron runs. To
ensure coverage is collected from those processes, coverage is configured in
`pyproject.toml` with `patch = ["subprocess"]`.

Use the metrics runner through Make or tox when collecting validation evidence.
Standalone pytest runs can help diagnose a failure. Their coverage alone cannot
establish which profile or installed distribution was tested.

#### Integration testing

The [CI integration job](https://github.com/victorgabillon/chipiron/blob/main/.github/workflows/ci.yaml) checks the installed
candidate against [a chess match](https://github.com/victorgabillon/chipiron/blob/main/tests/integration_test/one_match/test_integration.py),
[Morpion training](https://github.com/victorgabillon/chipiron/blob/main/tests/environments/test_morpion_continual_training.py),
[publication](https://github.com/victorgabillon/chipiron/blob/main/tests/environments/test_morpion_continual_publication.py)
and [checkpoint parity](https://github.com/victorgabillon/chipiron/blob/main/tests/environments/test_morpion_checkpoint_parity.py).
Use its environment and selection when investigating a failed integration test.


## Acknowledgments

- Built on [python-chess](https://github.com/niklasf/python-chess) and the Rust
  chess library [shakmaty](https://github.com/niklasf/shakmaty) through Python bindings.
- The website integrates code from [chessboardjs](https://github.com/oakmac/chessboardjs/).

## License and contact

Licensed under [GPL-3.0](https://github.com/victorgabillon/chipiron/blob/main/LICENSE). For questions, bug reports or suggestions,
open an [issue](https://github.com/victorgabillon/chipiron/issues).
