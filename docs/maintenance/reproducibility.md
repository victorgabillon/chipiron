# Dependency and result provenance

> Historical record: see [the subsequent reconciliation](cross_repo_reconciliation.md) for the current published dependency and review state.

Normal development dependencies are declared in `pyproject.toml`; there are no
moving Git-branch Python dependencies there. Coral, Anemone, Atomheart and Valanga
have exact PyPI versions, as does Parsley (`parsley-coco`). The initial September
audit used a Parsley lower bound; that is historical, not the current requirement.
The Python imports are `coral`, `anemone`, `atomheart`, `valanga`, and `parsley`.
Quality-tool versions are pinned and checked by `scripts/check_toolchain_versions.py`.
Docker additionally fixes its Torch version; record the actual environment used
for each result, rather than assuming a local editable install matches PyPI.

Before a meaningful run, write the small dependency record alongside the existing
external experiment manifest:

```bash
python scripts/record_dependency_state.py --output /absolute/external/run/dependencies.json --require-clean
```

It records Chipiron/source Git SHAs, each package's installed version and actual
import path, Coral/Anemone/Parsley/Atomheart/Valanga source state, Python, Torch,
platform, installer commit metadata and installed RECORD hashes. Dirty checkout
status and changed-file SHA-256 values are included; URL credentials and queries
are removed. `--require-clean` fails for dirty/missing/unpinned VCS sources while
still writing the diagnostic record. For intentional dirty experiments, first
archive the actual source/patch externally; hashes alone cannot reconstruct it.
Use this JSON with the existing bootstrap `metadata` or value-training
`provenance` field. No new experiment coordinator is introduced.

Tests no longer insert arbitrary sibling checkouts into `sys.path`. Use explicit
editable installs or `PYTHONPATH` when developing against siblings, and record
the resulting import paths. Clean-package checks must also run without these
overrides; otherwise unpublished sibling changes can hide release failures.

Model URIs ending in `@main` in shipped chess examples are moving model references,
not immutable research identifiers. The existing model-bundle mechanism supports
revisioned URIs and explicit weights. Record an immutable model revision plus
bundle-file hashes in the experiment manifest; keep the convenient example
references unchanged during maintenance. New weights/data remain outside Git.

## Dependency maintenance

Dependabot checks root Python requirements, `docs/requirements.txt` and GitHub
Actions monthly for routine updates. Scientific runtime and numerical updates are
separate review groups; quality tools, other Python dependencies, documentation
and actions are grouped to avoid redundant PR validation. Artifact upload/download
actions stay paired. No group is approved for automatic merge.

Security proposals remain independent and ungrouped. Monthly scheduling governs
routine version checks, not alert-driven security remediation. Repository
administrators must enable the dependency graph, alerts and security updates;
the YAML does not activate those settings. Review urgent advisories promptly even
when they affect a scientific dependency. Grouping never substitutes for source,
compatibility, installed-package and recovery acceptance.

Root pip discovery includes one-level child requirement files, including docs;
a second overlapping docs job would duplicate proposals. Chipiron uses local
pre-commit hooks, so it has no external hook revision for a separate pre-commit
ecosystem to update.

The bot does not reconcile every duplicated constraint: review the current CPU
constraints, source contracts, tool/hook pins and independent installed-package
verifiers with each candidate. It can rewrite matching Tox dependency declarations
while leaving Tox minimum versions, workflow installation pins or hooks unchanged;
inspect the actual whole diff. Historical constraints and frozen environments are
immutable scientific evidence. The current CPU constraint file is explicitly
excluded from bot edits and must be reconciled in reviewed dependency changes.
Docker dependency updates remain a separately
reviewed task while Docker publication is deferred. Do not update historical
identities merely to make a modern installation pass.

## September integration dependency gate (initial audit)

The validated local Coral evaluator-v1 implementation is commit
`40e4e76088f93764bedd01d19a16563f00ef20cb`. On September 18, PyPI's latest
`algorhino-coral==0.1.14` and Coral's remote `main`
`dc1c1f7e602584eaf4aeb96809e56747a3ab3307` did **not** include that implementation;
the validated commit was not available from GitHub. A clean published-package
smoke raises `TypeError` for `relation_bias_scale` when building Transformer-v1.
The corrected additive attention-mask inference behavior is also required.

Publishing the reviewed Coral implementation is a prerequisite to declaring this
canonicalization releasable. This sprint is not authorized to modify/push sibling
repositories. It therefore does not replace the evaluator with a fallback, vendor
Coral, disable compatibility tests, or point package metadata at an unpublished
commit. Once Coral is published, update its exact dependency to that validated
release (or a reachable immutable revision for research), rerun clean installation
and the complete quality gate, and update this status. Local passing tests alone
do not satisfy that release gate.

The clean-package test run also exposes an Anemone mismatch: the declared
`algorhino-anemone==0.2.21` wheel lacks `anemone.checkpoints.build_atoms`, which
existing checkpoint tests import. The local Anemone checkout contains that API
at reachable commit `7950881f436d3b1ca3dba1d3ed733bb3a43bfd14`, but additionally has
uncommitted selector changes. Do not confuse its version string with the published
wheel. Resolve and validate the dependency set explicitly before merging; do not
silently copy those selector changes into a maintenance release. The local audit
records this checkout's dirty status and source hashes.

The authorized dependency-unblock follow-up is recorded in
[PR #52 dependency audit](pr52_dependency_unblock.md). It supersedes the initial
publication restriction above and distinguishes published checkpoint/model APIs
from the separately excluded selector behavior.
