# EMA review revision — local preparation, qualification pending

## Entrypoint fixture disk reservation after `17ad6e00`

`checks-20261217T100538Z-584030` passed all pinned static checks and both
identities on `17ad6e00cb6ef65f1f3f3dd1e748c74857d13a9c`, tree
`98150a11f00acd830a46fc62224418a96ca8c211`.
`focused-20261217T100925Z-584960` then completed **145 passes, 3 failures,
0 skips/errors** in its 148-test JUnit. The three failures are the `default`,
`full` and `ema` variants of the installed CLI entrypoint. Both environment
identities still match. The regression phase did not start.

Each retained supervisor log identifies the same first cause:
`continuous_resources.reserve()` raises
`AdmissionDeferredError: Continuous resource_backpressure: disk floor`
at the first Dataset admission, before extraction. The outer CLI's worker-group
failure is secondary. This fixture invokes stages directly; it does not poll
an indefinitely deferred admission. Its recorded policy inherited a 32 GiB
workspace cap, a 20 GiB free-disk floor and 4 GiB scratch. With the 512 MiB
preparation headroom, an empty first admission can require about 37.75 GiB
free, exceeding the external validator's 36 GiB gate. The precise free bytes at
failure were not logged; 36.19 GiB were available at subsequent inspection.

The test now explicitly passes `--max-workspace-mb 8192` through the real CLI
and verifies the saved cap, the unchanged 20 GiB disk floor and unchanged
4 GiB scratch allowance. This restricts the fixture's reserved output capacity;
it does not bypass or lower the production disk guard. The same fix already
exists for the bounded activation-overlap fixture. Previous successful retained
CLI fixtures contained 88,511,333 / 52,505,267 / 90,152,174 logical bytes
respectively (not peak measurements), with growth from 146 to 1,499 nodes.
Eight GiB remains ample for their 32 rows and nine real candidate models.

All promotion, growth, reevaluation, origin, exact-value, resume and double-cold
assertions are unchanged. Production source is byte-identical to `17ad6e00`.
No experiment or historical directory is modified. `entrypoint-fix` runs the
three actual failing cases on the corrected installed wheel, followed by the
previously unexecuted regressions. Checks run first. The `remaining` phase groups
these steps in one invocation, like the existing `all` phase, so the source
archive and installed runtime are shared. The initial 36 GiB capacity gate,
native admission limits and command timeouts remain unchanged. The 145 passing cases stay
attributed to `17ad6e00`; the final integrated candidate still needs FULL after
separate publication authorization. No local validation is claimed before the
owner executes the new command.

## Optional-value typing correction after `04f69235`

Receipt `checks-20261217T095423Z-581540/RECEIPT.json` is bound to
`04f69235e379b993e1078d907be504bc63af61de`, tree
`396b503af2e2739aa95ece65d1255bc56eb34a0d`. Ruff formatting/check, mypy,
Pylint, package checks and both identity checks passed. Pyright now loads its
standard-library types correctly and reports 11 optional-value diagnostics in
three production files. Focused tests and regressions have not started.

The correction makes six existing boundaries explicit:

* `prediction_ema.validate_blend()` asserts a repeated observation's origin is
  present after the existing `require()` has validated that fact.
* `GrowthPredictionOrigins.apply_patch()` similarly narrows the direct value
  after the existing estimate/certainty check.
* The four optional node-map arguments use a typed cast only on the fallback
  call to the dynamic runtime. Anemone 0.5.0's `_nodes_by_public_id()` already
  declares `dict[str, NodeT]` and always returns that dictionary. Supplied maps,
  including empty maps, retain their existing handling.

The casts do not transform or copy data. The assertions duplicate facts already
enforced by `require()`; the scientific checks still execute under optimized
Python. No diagnostic suppression, fallback value, new runtime abstraction,
evidence schema or arithmetic change is introduced. Existing exact-value,
repeated-observation, native update and cold-restoration tests remain the
external functional qualification. No new behavior-specific test is needed for
these typing-only changes. The same pinned offline harness is reused unchanged.

The revised source still needs checks, focused tests and regressions. None was
executed inside Codex; earlier passing results stay attributed to their original
source. FULL and scientific A/B remain subsequent, separately authorized gates.

## Static qualification correction after `1bc4a3f1`

The owner completed exact tool provisioning. The retained failure receipt
`checks-20261217T094034Z-579971/RECEIPT.json` attributes the failed checks to
`1bc4a3f15d024225712f8d2a7cee37f03e0d9f6f`, tree
`9738341b1d7510f35a78f925e2d2f284555a8308`. Formatting and Pylint passed;
Ruff check, mypy and Pyright failed. Both package identity checks passed.
The checks-first runner did not reach focused tests or regressions.

The correction has three parts:

* Production: annotate the restore reader's `direct_values` dictionary, use the
  absolute import required by Ruff for `blend_value`, and fix a docstring. This
  does not alter EMA arithmetic, evidence format, authentication or recovery.
* Test/tooling: correct the reported docstrings, UTC alias, local variable,
  exception suppression and parenthesized command-string concatenations.
* Static harness: call Pyright's official bundled `dist/index.js`, which sets
  `__rootDirectory` for typeshed. Direct invocation of `dist/dist/pyright.js`
  omitted that initialization and produced 25,295 cascading diagnostics,
  including undefined `str`, `dict` and `AttributeError`. The entrypoint,
  package version and representative bundled standard-library stubs are checked
  and their hashes retained. No diagnostics are disabled.

The other mypy diagnostic (`YAMLError` as `Any`) came from missing PyYAML stubs
in the environment selected by `--python-executable`. The project already
requires `types-PyYAML>=6.0.12.20260906`. The exact local
`types_pyyaml-6.0.12.20260906-py3-none-any.whl` is 21,282 bytes, SHA-256
`bca893ff0d51df5c9053137d5d0e6ccd36e939a196356f1d5c16372422f5137b`.
The external validator installs only this cached stub wheel into the new
candidate overlay and verifies its bytes on every invocation. It leaves the
historical scientific environments and the already provisioned static tools
unchanged. No network access or repeated provisioning is needed.

These are source/configuration diagnoses; a passing corrected static receipt
is still required. The new pinned runner executes checks, focused tests and
regressions in that order, stopping at the first failing phase. Prior receipts
and candidate environments remain intact. Production storage implications are
unchanged from the review revision described below.

## Original review revision

This revision follows candidate `29d71dc98769dbe64d830e9a2f47f195e84505c6`.
The production patch remains based on main
`b86dbc9a97e9a00ef06813c88157fb201ff8e700`, confirmed through GitHub during this
revision. No scientific runs, installations, pushes or CI dispatches were made.

## Narrow production changes

`PatchDisposition.validate_receipt()` now constructs one set of applied and
repeated IDs before validating rows. Membership is expected constant time;
the row loop is linear rather than quadratic for a repeated-only packet.
The disjoint partition, receipt, row metadata and arithmetic checks are unchanged.

An accepted EMA patch uses `blend_event` when its complete write event is
already retained in the **same capsule**. The identifier is the existing
authenticated event digest. The reader first authenticates events, then checks
that the reference identifies an EMA event with the same complete receipt and
disposition. It resolves that event's blend for the unchanged receipt/digest
validation. It rejects missing references, unrelated events and simultaneous
inline/reference representations.

Historical inline `blend` remains readable. A repeated-only or zero-write patch
has no new write event: it keeps its complete inline evidence and original packet.
The writer also falls back to inline evidence if no corresponding event remains
in the current map. Alpha=1 keeps its existing field shape and replacement behavior.
There is no new hash definition, journal, transaction, lock, historical lookup or
storage engine. The existing capsule seal commits the reference and its content
together; an interruption cannot publish one independently of the other.

The existing three-model test now runs both wire formats through real capsule
publication, retry, model-only activation and cold restore, in both checkpoint
layouts and at alpha=.1/1. New refusal coverage exercises missing, ambiguous,
unrelated and mismatched references with authenticated-event content. Existing
before/after-commit death tests and payload-retirement tests remain in the focused
suite. No result is claimed for the revised source until external execution.

## Storage findings from existing bytes

Source: `benchmark-20261217T064637Z-560832/measurements/tracked-8192-*/work` under
the retained EMA audit directory. These were real publications on `fd19b70c`,
whose production source equals `29d71dc9`. The following is JSON inventory
inspection, not a new performance benchmark.

| Generation | Positions | Replacement evidence bytes | EMA evidence bytes |
| --- | ---: | ---: | ---: |
| G1 | 8,202 | 350,930 | 351,044 |
| G2, model-only activation | 8,202 | 350,930 | 351,044 |
| G3 | 8,220 | 406,768 | 1,167,906 |
| Sum of retained evidence files | — | 1,108,628 | 1,869,994 |

G3 also retains 601,219 bytes of original patch in each arm. These numbers exclude
lineage maps, model pins and native checkpoints. G2 copies G1's proof despite
having no changed direct estimate. At G3, replacing only the duplicate blend with
the local reference, using the existing JSON serialization, gives **795,587 bytes**:
372,319 bytes saved (31.88% of that file). The EMA increment over replacement falls
from 761,138 to 388,819 bytes. This is a byte-size projection on an existing
artifact, not a new publication or a measured speedup.

The G34 24.24 MiB figure is a synthetic **uncompressed JSON plan** for 91,497
direct ESTIMATE slots. It is not a measured compressed persisted capsule. The
new reference removes a second serialization of the plan when accepted; it does
not reduce the plan itself. Native checkpoint compression does not compress the
separate `prediction_evidence.json` or `prediction_patches/*.json` files.
In memory, the writer previously shared the blend object between two dictionaries;
serialization duplicated bytes. The old reader also decoded two copies. The new
reader reuses the event object, while membership validation uses an O(rows) set.
No revised RSS or timing measurement is claimed.

Per-capsule evidence is proportional to the position inventories plus all rows
in still-referenced events/packets, plus the latest accepted disposition. Events
are retained whole while **any** current direct origin refers to them, so partial
overwrites can keep obsolete rows inside a live event. There is no recursive
list of every observation in each EMA slot, but no universal O(nodes) bound on
the aggregate size of these partially live events either.

Cumulative storage is the sum of those per-generation files. Existing
`capsule_payload_files()` retires only checkpoint/scientific snapshot payloads;
it deliberately retains prediction evidence and original packets. Repeated-only
receipts also persist in their own historical capsule. For a stable-sized tree
and bounded live-event set, the baseline therefore grows approximately with
nodes × retained generations, with extra cost from accepted updates. This local
deduplication does not make cumulative history bounded.

`retention.py` prepares a read-only measurement on any existing work directories.
It checks descriptor and file hashes, rechecks input hashes after reading, and
reports generation-by-generation logical/allocated bytes, byte-identical complete
files, repeated events, local-reference savings and hypothetical per-file deflate
sizes. Compression is measured externally and **is not persistent storage**.
No files are deleted, rewritten or recompressed. The observed three-generation
sample establishes replication, but does not estimate a two-hour EMA run.

The next inexpensive storage option is compression of the self-contained files,
after these measurements. Cross-generation references or incremental records
would change retention/recovery dependencies; they are not justified in this
correction. Existing origin interning is preserved. Sharding alone does not
remove replication. No additional storage architecture is proposed here.

## Exact static tools, isolated from science

At the original revision: Ruff 0.17.3, mypy 2.4.0, Pylint 4.1.3, Pyright 1.1.414.
The project requires 0.17.6 / 2.4.1 / 4.1.4 / 1.1.414 respectively. The three
missing versions were not found in the inspected installed environment, uv/pip
caches (including cached wheel bodies), Conda roots or local wheelhouse.

`provision_static.py` defaults to offline. All dependencies and Pyright are
explicitly selected from the existing wheelhouse; their versions are listed in
`static-tools.json` and their wheel hashes are recorded in the provisioning receipt.
No dependency resolver downloads, Torch/GPU packages or environment-wide upgrades
are allowed. A new small venv installs only this enumerated static toolchain.
Pyright uses `/usr/bin/node`, not a downloaded Node runtime.

If the owner explicitly permits `--allow-download`, only three hash/size-pinned
wheels are fetched: 14,038,300 bytes total (13.39 MiB). mypy uses the official
pure-Python 2.4.1 wheel (2.8 MB instead of the 15.4 MB compiled wheel); its version
is unchanged, but static analysis may be slower. This choice is explicit. No
qualified scientific environment is modified. Setup saves command exits, wheel
identities and `pip check`; it refuses an existing target or receipt.

The external validator uses this exact tool environment by default. Pylint's
tool directory is prepended rather than appended so an older copy from the
scientific dependency overlay cannot shadow the qualified tool. Actual Pylint
version is asserted in that process. The existing old Ruff was used only as a
local source formatter; it is not evidence of pinned static qualification.
The subsequent static correction uses the now available Ruff 0.17.6 only as
a source formatter inside Codex; qualification remains external.

## External gates and final FULL

The pinned handoff runner provides `checks`, `evidence-revision`, `regressions`
and the unchanged full focused sequence `all`. Run checks before expensive test
phases to expose pinned-tool or formatting problems early. Each invocation
retains a new receipt, source identity, installed-source comparison, logs, JUnit,
coverage and original/candidate identity checks. No automatic retries or science.

After those receipts are green, the final integrated candidate needs the normal
GitHub `ci` qualification. Publication is **not authorized by this task**. Once
separately authorized, use the normal draft-PR-triggered run rather than a second
bespoke FULL suite. Require route `full`, all four installed-wheel shards,
`quality`, `static`, `full-evidence` and final `test`. Verify the synthetic merge
SHA and tree against the reviewed tree, aggregate JUnit/skips, and identify the
EMA reference, historical-inline, repeated-only, crash and alpha=1 cases in that
run. A changed main requires review of the combined diff before qualification.

The scientific EMA A/B remains separate from T1/interval loss. Its loss/data recipe
must be held fixed between alpha=1 and EMA. Preserve model-only activation:
explicit full refresh resets accumulated EMA observations. No experiment launch
command is included in this handoff.
