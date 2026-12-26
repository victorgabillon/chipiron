# Changelog

## 0.4.0 — Unreleased

This candidate prepares resource-bounded Morpion search and publication. Source
integration, installed qualification, package release and scientific activation
remain separate gates. It does not launch or migrate an experiment.

### Added

- Explicit value-only rollout allocation with complete initial-opening admission,
  independently recorded allocation RNG and natural continuations. Original
  managed deadlines and cancellation bound execution; interrupted prefixes keep
  normal evaluation and backup semantics. Compact outcome evidence is committed
  exactly once without enabling actor training or comparison collection.
- Optional Growth publication batches governed by soft node/time targets and a
  selection ceiling. A native step remains coherent; resource limits remain hard.
  Larger batches can change learning-feedback timing and require an explicit recipe.
- Managed native reader and SQLite temporary storage, contained beneath the
  workspace, with reservation and open-file accounting and confirmed-death cleanup.
- Readable `@recipe.args` input through the native operator parser and voluntary
  managed pause. Authenticated clean closure preserves remaining time for ordinary
  resume; cancellation, failure and budget exhaustion retain distinct meanings.

### Changed

- Model activation prepares private checkpoint data before final publication
  ownership and retains the accepted drain runtime through evaluator switching.
  Source revalidation, prediction-origin authentication, lazy pins and cold
  recovery remain required.
- Research, operator and contributor entrypoints are reconciled with the current
  implementation. Historical scientific artifacts and environments remain intact.

### Release gates

- Adopts verified public Anemone 0.9.0 with exact package membership and scientific
  writer identity checks. Coral 0.3.0 and CPU Torch 2.16 remain unchanged.
  The combined installed qualification remains a separate release gate.
- Existing experiment recipes remain unchanged. No historical migration, live
  actor activation or Docker publication is included.

## 0.3.0 — 2026-12-25

Chipiron 0.3.0 develops the Morpion scientific search and learning pipeline while
retaining its chess, checkers and integer-reduction adapters. It is a substantial
update from 0.2.4, rather than a transparent replacement for historical runtimes.

### Requirements and upgrade considerations

- The refreshed CPU validation baseline includes chess 2.0, Qt 6.12.1, MLflow
  3.19, PyArrow 26.0.1 and current test/coverage tools. Compatible public floors
  are retained except necessary security fixes and existing exact pins; see
  [dependency maintenance](docs/releasing.md#dependency-baseline-and-maintenance).

- Python 3.14 or newer is required, replacing the Python 3.13 minimum in 0.2.4.
  The qualified platform is CPython 3.14 on Linux with CPU Torch. Wheel tags do
  not establish equivalent numerical recovery on other platforms or backends.
- The new dependency line pins Anemone 0.8.0, Coral 0.3.0,
  Atomheart 0.3.2, Valanga 0.3.0 and Parsley 0.3.0. NumPy and pandas use the
  coordinated versions in the package metadata and CPU constraints.
- The optional `dashboard` extra installs the reviewed Streamlit version.
  Core dependencies still include Qt and Torch; installation is not a minimal
  headless dependency set. Review platform prerequisites and the Torch backend.
- Preserve existing experiment environments. Ordinary resume authenticates the
  saved recipe, producer and dependency identities. Installing 0.3.0 does not
  migrate an experiment, update its batch size or activate a learned policy.
  In particular, historical Coral 0.2.x scientific runtimes cannot silently
  resume under 0.3.0. No Coral compatibility bridge is supplied.

### Added

- Managed Morpion operation through the installed `chipiron-bootstrap` command,
  including explicit workspace selection, status, bounded start/resume,
  positively verified time renewal, recovery and independent descendant planning.
- Scientific continual learning with separately owned Growth, Dataset, Training
  and Reevaluation stages, bounded asynchronous coordination, immutable stage
  artifacts and authenticated commit authority.
- Candidate-specific training continuation: each evaluator retains its own
  accepted learned weights and Adam history independently of the incumbent.
  Prepared datasets, indexed readers and cached supervised inputs reduce repeated
  preparation while preserving source and population identities.
- Explicit A/D supervision, representative canonical sampling, confidence-aware
  policies, interval targets, and tracked EMA prediction accumulation. Native
  exact values, authenticated prediction origins and queued reevaluation remain
  distinct from learned estimates and derived search evidence.
- Queued reevaluation with finite recorded source inventories, durable accepted
  cursors and atomic patch/checkpoint receipts. Model switches do not silently
  reinterpret a recorded traversal as prediction freshness.
- Explicit composable fork options for training batch size and ordinary-to-selective
  rollout collection. Selective allocation receives its own deterministic RNG
  provenance while existing search and continuation RNG states are preserved.
- Opt-in selective rollout allocation and durable action-comparison evidence.
  Comparison admission retains terminal outcomes, native stopping reasons,
  observation identities and allocation/continuation policy provenance.
- An independent offline contextual Transformer actor: authenticated comparison
  data, pairwise achieved-return learning, independent Adam state, durable
  checkpoint recovery and frozen policy scoring. Synthetic ranking reversal and
  independent evaluator-to-actor tensor copying are tested. Live actor rollout
  sampling, actor refresh and an authenticated evaluator warm-start CLI are not
  implemented or scientifically activated.
- Bounded operator dashboard views and fast saved Record replay with browser-local
  navigation. Both custom HTML frontends and the typing marker are packaged.
- Shared Torch device, execution-profile and training utilities, plus durable
  integer-reduction training/recovery fixtures.

### Changed

- Neural evaluators use native eager PyTorch modules with Torch >=2.16.0.
  The CPU acceptance baseline is 2.16.0+cpu. TorchScript options and scripted
  evaluator wrappers are retired; training keeps the original parameter objects.
  Chess trainer recovery uses a restricted native `trainer.pt` archive of model
  tensors and SGD/StepLR state dictionaries, preserving momentum and live ownership.
  Historical object-pickle trainer files require their retained original runtime.
- Fresh Morpion training uses batch size eight across the supported evaluators.
  Explicit and persisted recipes remain authoritative; learning-rate and
  epochs-per-dataset transition options are not introduced.
- Fresh automatic continual preparation uses the supported continuous policy
  and model-only activation path. Legacy APIs and existing saved policies keep
  their own explicit contracts; defaults never authorize a scientific launch.
- Local test parallelism is configurable with verified worker counts. Eight
  workers with `loadfile` is the measured recommendation for the qualified
  12-core/24-thread workstation, subject to resource availability. Hosted CI
  counts and scheduling remain separately declared.
- NORMAL excludes the reviewed pedantic manifest; FULL includes it. Independent
  collection, installed-source identities, raw coverage and execution completeness
  remain enforced. Targeted expensive cases are recorded separately from NORMAL.
- Contributor and operator entrypoints now identify current source ownership,
  explicit transitions and historical evidence. Three repository-local Codex
  methods support concise handoffs, source-based design and focused diagnosis.

### Fixed

- Growth retains an already prepared result during a bounded, interruptible final
  publication wait. Initial admission remains nonblocking; stale sources,
  cancellation and exhausted deadlines still refuse acceptance.
- Prediction-origin membership uses event-local indexes in sealing and reading,
  preserving ordered serialized evidence and every authentication check.
- Publication/activation fencing, pending-patch handling, retained reader
  lifetimes, worker shutdown, checkpoint recovery and continuous dispatch have
  received focused concurrency and process-death regression coverage.
- Shared supervised-training mechanics retain chess optimizer/scheduler ownership
  and candidate-specific Morpion optimizer continuation.
- Package resources, strict static analysis and release/dependency provenance are
  checked against installed artifacts instead of implicit sibling source overrides.

### Scientific interpretation

Implemented, qualified, merged, published and scientifically activated are
different states. The offline actor and selective collection code do not establish
improved playing strength. Synthetic correctness fixtures are not experiments on
historical scientific comparisons. Historical checkpoints, unsuccessful results,
weights, optimizer state and software identities remain retained evidence.

The final release comparison will be
[v0.2.4…v0.3.0](https://github.com/victorgabillon/chipiron/compare/v0.2.4...v0.3.0)
after an explicitly approved tag exists.
