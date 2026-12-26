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

## Dependency baseline and maintenance

Public requirements describe supported APIs and necessary security floors; the
CPU constraints select the exact versions exercised by validation. Testing a new
release does not by itself require excluding compatible older releases from the
public package. Historical experiment environments retain their original pins.

The 0.3.0 refreshed baseline selects the following versions. These are acceptance
targets until the final installed qualification passes, not a claim that the
pre-refresh receipts exercised these versions.

| Dependency | Validation target | Public requirement decision |
| --- | --- | --- |
| PyYAML | 6.0.5 | Raise the floor for the upstream safe-constructor security fix. |
| PySide6 | 6.12.1 | Update the existing exact pin and all six Qt distribution pins together. |
| Plotly | 7.3.0 | Retain the compatible 7.1.0 floor. |
| dacite | 1.9.3 | Retain the compatible 1.9.2 floor. |
| PyArrow | 26.0.1 | Retain the 25.0.0 floor; MLflow 3.19 and Streamlit 1.69 both require `<27`. |
| gprof2dot | 2026.12.5 | Retain the compatible 2025.4.14 floor. |
| MLflow | 3.19.0 | Retain the 3.17.2 floor; skinny/tracing packages move together. |
| gdown | 7.0.1 | Raise the floor for the upstream cache-path security fix. |
| zstandard | 0.26.0 | Retain the compatible 0.25.0 floor. |
| platformdirs | 4.16.0 | Retain the compatible 4.13.7 floor. |
| huggingface-hub | 2.8.0 | Retain the compatible 2.3.0 floor; update hf-xet to 1.8.2. |
| chess | 2.0.0 | Retain the 1.11.2 floor while qualifying the new major version. |
| coverage | 7.18.0 | Retain the public test-extra floor; worker and aggregation pins agree. |
| pytest-xdist | 3.9.0 | Retain the public test-extra floor; Tox and CPU pins agree. |
| types-PyYAML | 6.0.12.20261223 | Retain the compatible typecheck-extra floor. |

MyST 5.2.1 requires markdown-it-py 4.4 and mdit-py-plugins 0.8; these are included
in the refreshed CPU graph. The standalone documentation environment keeps its
small exact tool requirements and does not install scientific dependencies.

The root `requirements-ci.txt` connects the project extras, documentation inputs
and CPU constraints for Dependabot. Monthly `increase-if-necessary` maintenance
updates exact selections without gratuitously increasing public lower bounds.
Security updates remain independent; scientific updates require explicit review.
Do not exclude the CPU constraint file from the dependency graph. This is not a
promise that the bot can reconcile every transitive, embedded Tox or workflow pin.
The existing toolchain guard rejects manifest/CPU/Tox/docs/aggregation drift before
costly runtime installation; required resolver, static and installed tests still
establish actual compatibility. A green metadata guard is not qualification.

For refreshed-dependency acceptance, retain the native chess and Rust-board
characterization, PGN parsing, offscreen Qt GUI, Parquet/cache, compression,
configuration, dashboard packaged-resource, evaluator/actor/Adam/EMA and recovery
cases, plus the execution/coverage evidence verifier tests. Keep explicit worker
counts and `loadfile`; the earlier eight-worker measurement remains evidence for
its recorded tooling, not a benchmark of xdist 3.9. No scheduling redesign is part
of this refresh.

MLflow tests use isolated temporary tracking stores. Never point validation at
historical tracking databases or run `mlflow db upgrade` on an experiment store.
Chess supervised training logs the already-written weights, native trainer state,
architecture and input metadata as artifacts. It does not use MLflow's implicit
`pt2` export or pickle the live model. Tracking no longer performs an extra model
forward merely to infer a deployment signature; the native checkpoint and its
restricted reader remain authoritative. Historical MLflow model exports retain
their original readers and are not rewritten.
Likewise, gdown network downloads and HF model downloads are not acceptance steps.
Upstream [chess 2.0 migration notes](https://github.com/niklasf/python-chess/blob/main/CHANGELOG.md)
and [gdown release notes](https://github.com/wkentaro/gdown/releases) explain their
API changes; real consumer tests and strict static checks decide compatibility.
PyArrow 27 is blocked by two actual declared dependency bounds, not its major
version number. Revisit it when both consumers support it.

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

The new dependency contract is Coral 0.3.0 and Anemone 0.9.0 with native
PyTorch >=2.16.0. Chipiron pins both library versions exactly; the scientific CPU
qualification selects Torch 2.16.0+cpu and verifies actual package/source identities.
Eager modules and restricted modern state dictionaries replace TorchScript and
legacy trainer-object pickles. Existing artifacts keep their original frozen
readers. No unrestricted loading fallback or automatic migration is supplied.

Prepublication consumer acceptance may use the exact qualified candidate library
wheels. Their trusted release workflows rebuild distributions: retain separate
candidate, publishing-run and public hashes, verify complete runtime/source and
dependency equivalence, and account for approved metadata-only differences.
Public wheel/sdist bytes must equal their exact publishing-run artifacts. The
final Chipiron qualification adopts the verified public distributions; never
silently relabel candidate archive hashes as public identities. Chipiron's own
publisher still transfers its exact qualified distributions without rebuilding.

Finish dependency and documentation integration before the final exhaustive
release qualification. Required docs CI must build the reconciled source with
pinned documentation tools. Read the Docs service reactivation and public-site
verification are separate owner actions; successful local HTML is not published
documentation. Preserve scientific producer, source, numerical and recovery
checks. A library release does not authorize scientific continuation migration.

Use the [installation guide](../README.md#public-package) and exact package
requirements. CPU Linux CPython 3.14 is the qualified scientific configuration;
other operating systems, architectures and Torch backends are separate acceptance
work. Generic Torch resolution may download GPU runtimes. The sdist is suitable
for building the package, not a replacement for the Git development checkout or
scientific recovery archives. Both dashboard HTML resources and `py.typed` are
checked against source; actual installed dashboard acceptance remains required.

## Docker deferral

Docker publication remains deferred for 0.4.0, as for 0.3.0. `release.yml` contains no image job,
registry credentials or push. Existing images and the retained Dockerfile are
historical development material, not release acceptance evidence.

Future Docker work needs a separate reviewed installed-wheel image, coherent
dependency/backend and external-asset policy, platform checks and bounded build
acceptance. Preflight uncached network requirements before pulling a base or Torch
stack. Do not restore automatic image publication merely because a package tag
exists.
