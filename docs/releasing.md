# Releasing Chipiron

A source merge, a qualified artifact, a public package and scientific activation
are separate events. The [changelog](../CHANGELOG.md) records the release scope;
[testing](testing.md) defines NORMAL, targeted cases and exhaustive FULL.

## Qualify one final source

Finish dependency and documentation integration, verify required PR checks and
freeze a clean `main` commit/tree. Preserve historical scientific environments and
evidence. Ordinary recovery remains strict; a new release is not a migration.

The owner authorizes and launches **one** existing `ci.yaml` manual run with
`pedantic=true` on that exact commit. This is exhaustive FULL, not NORMAL plus
selected targets. Existing four full-suite shards each use two verified workers,
with a 60-minute test-step and 120-minute job budget. Fast, dashboard, integration,
static, packaging and aggregate coverage/provenance gates remain required. Do not
repeat this qualification inside the publication workflow.

The existing runner builds the wheel and sdist and retains them in the `full-0`
artifact. Installed-source verification, dependency identities, independent
collection, declared worker counts/skips, raw coverage and completeness checks
bind the tested distributions to the source. `scripts.ci_release` additionally
checks complete Git package membership, wheel RECORD hashes/sizes, metadata,
license, sdist source and packaging inputs. Publication does not rebuild them.

Review the successful run and retain its ID, attempt, final commit/tree, complete
qualification receipt, coverage hash and exact wheel/sdist hashes. Evidence must
be no older than the existing verifier's seven-day reuse limit. Expiry or changed
source requires a new owner decision; do not silently repeat expensive validation.

## Publish only after explicit authorization

Before a tag or upload, verify that the version is unused on PyPI, the tag matches
`pyproject.toml`, the source is on `main`, and the protected `pypi` environment and
PyPI trusted publisher are configured for this repository's release workflow.
Present the exact artifacts, accepted qualification and remaining limitations to
the owner. Preparing this procedure grants no tag or publication authority.

After approval, create the agreed version tag and explicitly dispatch `release.yml`
on that tag, supplying the completed `qualification_run_id`. **A tag push alone
does not publish.** The workflow authenticates the successful same-source manual
exhaustive run and its actual jobs/artifacts, then reuses the existing qualification
verifier. It downloads the sealed tested distributions, checks their source and
membership, and transfers the same bytes with a `release.json` manifest.

Only the separate protected publisher job receives an OIDC publication token. It
rechecks the transferred source, exact two-file membership and hashes immediately
before publishing. Retain the release bundle and verify actual PyPI hashes and
provenance afterward. Fill the GitHub Release notes from the observed identities;
do not describe an unpublished draft as a release.

If upload outcome is uncertain or only one distribution appears, inspect PyPI and
compare its hashes before any retry. PyPI artifacts cannot be overwritten: never
rebuild under the same version or automatically retry an uncertain publication.
Preserve the accepted source and original artifacts for diagnosis. A defective
public release requires an explicit corrective-release or yanking decision.

## Installation and platform limits

Before 0.3.0 publication, resolve the public Torch requirement explicitly. Coral
qualification with 2.16.0 failed existing TorchScript and legacy checkpoint
contracts. Pinning the historical 2.14.1 runtime is insufficient for a new public
release: [GHSA-v32g-mr63-3j83](https://github.com/pytorch/pytorch/security/advisories/GHSA-v32g-mr63-3j83)
identifies a checkpoint-loading vulnerability fixed in 2.15.0. The official
[PyTorch documentation](https://docs.pytorch.org/tutorials/intermediate/torch_compile_tutorial.html)
also confirms the TorchScript API removal in 2.16.

A corrected pre-2.16 dependency contract needs actual model, modern/legacy safe
checkpoint, training and recovery acceptance before adoption. Do not infer this
from an upper bound or replace `weights_only=True` with an unsafe fallback. Keep
the existing qualified CPU environments intact. Dependency reconciliation and
qualification are separate from scientific migration; no bridge or migration is
authorized by release preparation.

Use the [installation guide](../README.md#public-package) and exact package
requirements. CPU Linux CPython 3.14 is the qualified scientific configuration;
other operating systems, architectures and Torch backends are separate acceptance
work. Generic Torch resolution may download GPU runtimes. The sdist is suitable
for building the package, not a replacement for the Git development checkout or
scientific recovery archives. Both dashboard HTML resources and `py.typed` are
checked against source; actual installed dashboard acceptance remains required.

## Docker deferral

No Docker image is published for 0.3.0. `release.yml` contains no image job,
registry credentials or push. Existing images and the retained Dockerfile are
historical development material, not release acceptance evidence.

Future Docker work needs a separate reviewed installed-wheel image, coherent
dependency/backend and external-asset policy, platform checks and bounded build
acceptance. Preflight uncached network requirements before pulling a base or Torch
stack. Do not restore automatic image publication merely because a package tag
exists.
