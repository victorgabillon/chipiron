# Maintenance backlog

## Recheck before scheduling

- **High priority — branch protection.** Inspect the live settings for required checks, forced
  updates and deletion restrictions. Repository settings can change independently
  of source commits. Coordinate changes with the repository owner.
- **Medium priority — parser and import contracts.** Cover package imports and
  normal argument parsing with focused tests before replacing workarounds.
- **Medium priority — chess bundles.** Determine
  whether `prelu_no_bug/param.yaml` can be retired after the remaining package-URI
  training examples migrate to complete model bundles. Keep it until then.
- **Low priority — legacy Sphinx pages.** Audit generated module pages against
  the current package tree. Start with the missing `atomheart` page referenced
  by `docs/chipiron.environments.rst` and the old `treevalue` API index.
  Check imports and links in a dedicated documentation build.

## Superseded audit items

- The [published dependency reconciliation](maintenance/cross_repo_reconciliation.md)
  resolved the original Coral and Anemone publication blockers. Check
  [project dependencies](../pyproject.toml) for the requirements at this revision.
- The [old diagnostic counts](maintenance/static_analysis_baseline/README.md)
  describe the archived Python 3.13 environment. The
  [static gate](testing.md#strict-source-checks) now requires clean results.
