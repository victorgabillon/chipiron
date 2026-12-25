# Public Anemone 0.6.0 adoption

The integrated FULL on `4c7cde46c80dc6f66077dbc989ea13bca79ef9a2`, tree
`59dacff3ef3cd91fbabf5eb0bd70f1b224984372`, passed 5,253 tests with two CUDA
skips. Its pyproject pin, immutable installed package and both FULL identity
receipts all used Anemone **0.5.0**, not 0.6.0. That receipt remains valid for
that environment only. It cannot qualify this dependency adoption.

The new pin is `algorhino-anemone==0.6.0`. Public wheel:
`algorhino_anemone-0.6.0-py3-none-any.whl`, SHA-256
`3762f0bff71cfdd910f32d847d34eb3139e7f7afe5a2c3ae18950aef69a70c86`.
The cached wheel is 471,297 bytes. Its existing public-release receipt and PyPI
response are under `/home/pompote/oldata/victor/audits/anemone-release-0.6.0-20261219/public-01/`.
No network download is needed.

The update covers the project pin, CPU CI constraint, candidate-only source
contract (all 304 wheel package members), scientific producer version guard,
installed-dependency tests and external validation. Frozen replay contracts are
unchanged. A 0.5.0 producer is not relabelled or silently read as a 0.6.0 producer.
Historical experiments keep their original source, environment and artifacts.

`from anemone.evidence import recursive_estimates` is checked from the installed
package. The small API contract verifies recursive endpoints and source
provenance. No production consumer of statistical L/U is added. D loss,
training/validation/promotion objective, samplers, architecture configuration,
Adam continuation, alpha and model-only activation remain unchanged.

## Owner-run gates

Use `docs/research/t2/external.py` with a **new runtime**. Setup builds only the
small Chipiron wheel, installs it plus the cached public Anemone wheel and cached
type stubs into a small isolated overlay, and reuses the other existing packages
read-only. There is no Torch/ML reinstall or download. The environment and all
receipts are retained to support scientific provenance.

`INSTALL.json` records both wheel hashes and source commit/tree. Each identity
check verifies Anemone version, imported path, every public-wheel package member
and the recursive API, plus installed Chipiron/source equivalence. Parity keeps
the qualified T2 baseline unchanged at Anemone 0.5.0, explicitly permits only this
Anemone dependency difference and requires equal deterministic sampled rows,
model tensors, Adam counters, D losses and promotion decisions. All other
packages retain exact versions, records and source bytes.

First run setup, checks, parity and focused integration tests externally. The
focused inventory includes scientific dependency refusal, L/U import, both
architectures, D and alpha=1/0.1, duplicate observations, two cold restorations,
restart and the second training-row-cap guard. Then qualify the final candidate
with one FULL including the same installed-package cases and static gates.
Missing files or a failed gate stop execution without retry. A wrapper with
2 CPU quota, affinity 20-21, low priority, idle I/O and 24 GiB memory is prepared
in the external audit directory. It records boundaries without polling or
changing running experiments. This is compatibility qualification, not an EMA
scientific result. Publication, merge and scientific runs require Victor's
separate decision.
