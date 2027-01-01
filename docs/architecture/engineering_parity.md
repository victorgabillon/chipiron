# Maintaining Python/Rust engineering parity

The authoritative Chipiron capability decisions live in
[`specs/capabilities.json`](../../specs/capabilities.json). Valanga, Atomheart and
Anemone each own the same-named inventory in their repository. Application support
does not imply a native game or engine capability, and an engine capability does
not imply an application binding. Chipiron remains one Python application with
two optional search implementations; Python remains the default.

Each decision records Python/native support, owner, reason, follow-up, accepted
domain, numerical limits and evidence. Intentional one-sided capabilities remain
visible. Integer Reduction and Nim share the compact Python application engine;
Integer Reduction can select either existing search backend. Nim has a Python
search adapter only and rejects native construction before creating a workspace.
Shared learning code does not establish a native Nim binding, cross-backend
checkpoint portability or large-scale application qualification. Morpion retains
its existing runtime and scientific contracts.

## Change one capability coherently

1. Follow the caller to its owning inventory and nearest behavioral fixture.
2. For shared behavior, change the fixture and run both existing adapters. Keep an
   unchanged implementation if it already satisfies the contract.
3. For an intentional difference, record its reason, owner, follow-up and limits.
   Refuse unsupported configurations explicitly; never fall back silently.
4. Review the discovered extension and update its fingerprint only after making
   that support decision. Retain the first mismatching field when behavior differs.

`scripts/capability_inventory.py` discovers actual public protocol/configuration
signatures, game-consumer modules, model/backend factory branches and feature
registry declarations. The test compares complete module membership and public
surfaces. Adding a method or game cannot be hidden by leaving a handwritten list
unchanged. This is a conservative source guard, not a proof of semantics: private
implementation changes still need behavioral fixtures. Runtime-generated plugins,
arbitrary internal branches and Coral-owned APIs are not fully discoverable here.
The patterns are intentionally scoped to the shared Bootstrap consumer boundary.
The dashboard's recovery-credit reader is shared Python application code: it
authenticates application metadata without restoring either graph. Its inventory
entry preserves seal/refusal checks and does not imply launch permission or native
scale qualification.

## Three distinct evidence identities

| Evidence | What it establishes | What it does not establish |
|---|---|---|
| Upstream candidate | Anemone full paired controlled-search and dynamic-evaluation traces, including first divergences and restoration | Compatibility with an older installed Python release or application |
| Pinned native build | Exact Anemone/Atomheart/Valanga source inputs, binary digest and Python ABI | Qualification of another binary or source pin |
| Installed consumer | Exact installed distribution membership/hashes/origins, pinned CPU numerical packages, upstream test/helper source and actual passing cases | Hosted qualification when run locally; a new release/adoption |

The existing integration lane builds the optional bridge once. Its new contract
step reuses that binary and installed environment, then runs all three Anemone
consumer/bridge/entity suites. It requires the exact identities in
`.github/anemone-contracts.json`, not a minimum count or class basename. Whole-suite
collection exposes new cases. A deliberate set expansion goes in `additions` with
an exact node ID and review reason; it must execute successfully too. Missing,
replaced, extra, duplicate, skipped or failed cases and incomplete phases refuse
qualification. The existing passive execution recorder is reused by its unique
module name, avoiding the two repositories' `scripts` namespace collision.

Artifacts alongside the existing installed integration evidence are
`anemone-native-build.json`, `anemone-contracts.xml`, `anemone-execution.json` and
`anemone-identity.json`. The native build receipt is produced immediately after the
existing build; the runner verifies source, installed identities and binary before
and after execution. These are source-bound CI receipts, not signatures against a
malicious maintainer who can rewrite a workflow. Ordinary framework-free users
still need neither Torch nor the bridge; skipped optional local tests are not
claimed as evidence.

The same integration job runs
`tests/environments/test_native_learning_parity.py` on 5T and 5D: two actual
learning rounds, separate candidate Adam histories, nonzero reevaluation, model
replacement and cold next choices. It reuses the bounded learning comparison and
typed decision tapes, not equal integer seeds. Existing nine-evaluator live,
failure/recovery and science tests remain required; no duplicate expensive lane
or benchmark is added. Anemone's own workflow runs full paired engine/evaluation
commands on either-language changes. Cross-repository candidate adoption still
needs the consuming pin reviewed separately.

## Frozen scientific boundaries

Comparators check ordered inputs, choices, direct/tree/effective values, certainty,
propagation, populations, model/optimizer histories and cold continuation. They
must reject a changed decision, input, certainty or restored choice even when the
final score is unchanged. Integer identities are exact; a score tolerance cannot
excuse another decision. Scalar and batch model identities remain distinct.

Native observation edge metadata contains actions in each parent's **canonical
frame**. Its exported `state_ref_payload` is in the **physical first-discovery
frame**. Current Dataset/reevaluation consumers use topology and physical states,
not replay of those raw metadata actions. Do not replay an edge tuple directly on
that state. Before adding a generic edge-action consumer, require an explicit frame
contract. No rotation, canonicalization policy or metadata encoding changes are
implied here; existing comparisons deliberately exclude this unequal metadata.

Scientific policy changes require scientific review. Checkpoints remain
backend-specific: test each backend's own restored continuation, never migrate one
backend's checkpoint into the other. Keep independent mathematical oracles and
negative controls; do not make Python or Rust automatically authoritative on a
disagreement.

## Focused contributor loop

Python Dataset population observations may reuse immutable physical facts within
one runner/runtime lifetime. One complete guard binds the concrete typed variant,
move count, points, segments, directional usage and played moves for each node.
Only successful historical legal replay and compact-coordinate validation can
create a proof; unsupported representations always take that original validator.
The store keeps at most one current proof per captured live node ID, retires removed
IDs on capture and clears on runtime replacement/disposal or validator change.
It stores neither decoded states nor checkpoint authority. Cold restore starts
without proofs, and evicted handles still resolve before lookup. Independent
selected-anchor validation, current scientific values/topology/origins, source
fences and the shared sampler are unchanged. Guards require the existing exclusive
tree ownership; proofs grant no concurrency or publication authority. Witnesses live in
`tests/environments/test_python_population_proofs.py` beside the original complete
JSONL and refusal comparisons.

Use the existing pinned environment and ordinary testing guide. The cheap guard is
`pytest -q -x --no-cov tests/maintenance/test_capability_inventory.py
tests/maintenance/test_engineering_parity.py`. Optional installed execution uses
the exact build/run commands in `.github/workflows/ci.yaml`; it installs nothing
itself. The broader hosted sequence remains the existing ordinary qualification,
with artifacts reused only under its source/dependency/execution identity contract.
Do not spend a new benchmark allowance or rerun scientific experiments for an
inventory change.
