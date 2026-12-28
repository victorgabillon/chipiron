# Parsley 0.4 adoption

The three consumer changes adopt published `parsley-coco==0.4.0`, reconciled
with Chipiron `bd463c67`. The rollout change uses argparse alone. Parsley
[release PR19](https://github.com/victorgabillon/parsley/pull/19) was integrated
and published from tag `v0.4.0` at `f714636c54f5c7a1b45cf0bce489be1b29d64369`.
The public wheel SHA-256 is
`6e02910679391b12b6627ad34814b6108b90c6ecc362445d32ec71ed073b4c15`;
the sdist SHA-256 is
`244149f2d82f6220d2248684b4e6f75df2806e1e83f410821bf95643dbb863bd`.
Both payloads and their PyPI publisher/workflow/tag/source attestations were
checked against that release. The exact candidate override covers all 13
public wheel payload members; historical dependency/replay contracts are retained.

## Growth recap

`growth_recap.main` retains the actual parser, required `--work-dir`, both rich
flags, renderer and invocation-time environment fallback. `_GrowthRecapArgs`
is now frozen/slotted. The global `set_verbosity(WARNING)` call becomes local
`Parsley(..., verbosity=WARNING)`. There is no new declaration of options or
environment policy and no `Script.initiate`/output-directory lifecycle.

Existing subprocess tests exercise help, malformed/unknown inputs, output bytes,
exit codes and read-only files/directories. The host can enable Parsley INFO logs
without recap changing handler levels or adding messages to its terminal output.

## GUI inputs and their consumer boundary

The complete configuration path is `script_gui` → `generate_inputs` →
`main_chipiron.get_script_and_args` → `factory.create_script` → `Script.initiate`
→ Parsley → `MatchScriptArgs`. Match-manager construction, model loading and GUI
process creation follow that boundary and remain unchanged.

The previous code generated eight partial dataclass types, cast each to a callable
returning a complete domain object, then assigned incomplete strength input over
the player preset. Its selector shape also predated `TreeAndValueAppArgs`' nested
`anemone_args`. Actual default chess selections failed with a missing player name.

Before, the intended override replaced the selected preset:

```python
gui_args.match_args.player_two = player_two.player_tag
# ...
gui_args.match_args.player_two = player_two_overwrite
```

The new selective input retains the preset and names its override:

```python
match_inputs = {
    "player_two": player_two.player_tag,
    "player_two_overwrite": {
        "main_move_selector": {
            "type": MoveSelectorTypes.TREE_AND_VALUE,
            "anemone_args": {
                "stopping_criterion": {
                    "type": StoppingCriterionTypes.TREE_BRANCH_LIMIT,
                    "tree_branch_limit": 4 * 10**player_two.strength,
                },
            },
        },
    },
}
```

Both participants use the same helper. Humans and absent strength produce no
strength override. Starting-position and schedule values use ordinary typed
constructors and `asdict`; the parser owns final composition/construction. Missing
required player fields remain errors, rather than receiving invented defaults.

The approved `generate_inputs`/`script_gui` middle tuple member is now a nested mapping,
instead of a generated partial dataclass. Tuple structure and final typed
configuration remain the same; raw attribute access on the intermediate value
changes to mapping access. The retained import module
`chipiron.scripts.script_gui.script_gui_custom` re-exports these same functions;
it preserves import paths, **not** the previous intermediate representation.
External consumers using `extra.match_args` must use `extra["match_args"]`.
All known repository callers, annotations and characterization tests are updated;
`create_script`/`Script` accept mappings while retaining existing dataclass inputs.
The owner explicitly approved this external compatibility change. No wrapper or
parallel TypedDict hierarchy was introduced. The final typed objects and the
tree-visualization route's `None` value remain unchanged.

Eight dynamic partial-class factories and eight misleading callable casts become
zero; the builder shrinks from 299 to 219 lines. The repeated
participant-specific application blocks become one loop. Its configuration formatting reports the selected preset rather than a
`notfilled` placeholder. Application logging still works when requested; remaining
factory/main global Parsley-level workarounds are removed.

Eight actual chess selections cover human/tree players on both sides, distinct
presets, absent strength, explicit zero and distinct strength limits. Assertions
compare all resolved fields against the real preset, except the requested stopping criterion. The production routing,
factory and `Script.initiate` are exercised through parse-log persistence, stopping
at the match/UI side-effect boundary. Existing checkers, Morpion and Integer
launcher topology cases remain; incomplete replacement and empty participant
selections are refused. The six original strength/preset scenarios plus two
omission/zero cases are collected as a parametrized `test_selected_presets_survive_strength_overrides`; the old uncollected
`tust_script_gui` runner is removed. Three non-chess cases also compose real presets
and assert final schedule types; the legacy import and `None` route have explicit tests.

## Rollout boundary: why direct argparse wins

Three designs were compared against the actual launcher:

| Design | Consequence for this boundary |
| --- | --- |
| Partial Parsley result adoption | The whole-parser result contract rejects existing explicit defaults and `set_defaults`; a group-specific result API would add machinery for one consumer. |
| Separate routing/configuration parsers | Sound for a new CLI, but here requires moving many unrelated declarations and controlling token forwarding. It adds a boundary before demonstrating value. |
| Suppress defaults only on the existing rollout argument group | One native parse, existing converters/spellings, truthful namespace presence and direct construction of the existing frozen domain dataclass. Chosen. |

Before, eight CLI defaults duplicated `MorpionBootstrapRolloutConfig`, a token
prefix scan decided whether any rollout option was supplied, and eight keyword
assignments copied values into the dataclass. Lifecycle separately maintained its
option-to-field map. Now:

```python
rollout = parser.add_argument_group("Rollout", argument_default=argparse.SUPPRESS)
# Existing eight declarations and converters, without duplicated defaults.
parsed = parser.parse_args(argv_list)
rollout_inputs = {
    field: vars(parsed)[destination]
    for destination, field in ROLLOUT_CONFIG_FIELDS.items()
    if destination in vars(parsed)
}
rollout_config_explicit = bool(rollout_inputs)
# Existing prepare-continuous policy supplies enabled=True/horizon=2 only
# when the entire rollout group was omitted.
configuration = MorpionBootstrapRolloutConfig(**rollout_inputs)
```

The eight ordinary defaults now belong only to the domain dataclass. The field
map is shared with lifecycle; the eight explicit constructor assignments disappear.
The launcher's ten manual `any(...)` token checks become nine: only the rollout
scan is removed. Lifecycle's existing start-option allow-list scan remains an
application authorization/compatibility check. No second parse, parser mutation,
new token scanner, configuration framework or Parsley adapter was introduced.

The raw parser namespace now omits absent rollout destinations. The canonical
`launcher_args_from_cli` typed output retains defaults and existing group-level
resume policy. Other groups still use explicit defaults/`set_defaults`. Ordinary
Python defaults remain disabled/unbounded; prepare-continuous retains its enabled,
two-step default only when **no** rollout option was supplied. Supplying seed 0
while omitting the horizon still yields the prior raw unbounded horizon and does
not silently enable rollout. The lifecycle recipe comparator checks only supplied
fields against the saved recipe. Positive boolean switches are unchanged; no new
`--no-rollout-*` syntax is introduced.

Forty-five production parser/operator cases cover omission, none/null/unbounded,
0/2/64, explicit defaults and flags, both option spellings, real shlex argument
files and nested-include refusal, fresh dry runs, invalid combinations, matching
and conflicting recipes, and unknown/forbidden start options. Eleven existing
launcher cases also verify persisted configuration inheritance, matching inputs,
selector drift refusal, growth adoption and refusal of unrelated dataset drift.
No worker, training loop, scientific run or active recovery is launched.

## Measured application changes

Counts compare the actual source against Chipiron `a76f6444`; they measure
declarations/glue, not performance or total application feature complexity.

| Item | Before | After |
| --- | ---: | ---: |
| GUI builder lines, including comments/imports | 299 | 219 |
| GUI partial-class factory calls / callable casts | 8 / 8 | 0 / 0 |
| Participant override application blocks | 2 | 1 loop |
| Explicit rollout argparse defaults duplicating the dataclass | 8 | 0 |
| Explicit rollout constructor field assignments | 8 | 0 (`**rollout_inputs`) |
| Rollout option inventories (launcher/lifecycle) | 2 | 1 shared map |
| Manual launcher token-presence scans | 10 | 9 |
| Rollout argument declarations / native parses | 8 / 1 | 8 / 1 |

## Compatibility and adoption

The 56-case consumer selection includes all real player/match tags, existing
learning factory/required-field tests, frozen nested Anemone rollout inputs,
GUI and growth recap. Twelve additional Anemone argument-contract cases pass
against its current source. Parsley construction/cache/result/CLI checks cover
135 cases. These are source development checks with authenticated read-only
foundation dependencies, not installed or hosted qualification.

The existing Python 3.14 interpreter used explicit candidate source paths and
read-only `runtimes/chipiron-0.4.0-cpu` dependencies. All five foundation payloads
matched the current `.github/ci-source-contracts.json` member hashes; candidate
Parsley is identified by its source commit separately from distribution metadata.
Frozen environments, source authentication and historical contracts are unchanged.

The published version and exact wheel membership/hashes are pinned together in
`pyproject.toml`, `.github/ci-cpu-constraints.txt` and the Parsley
`candidate_package_overrides` entry. The frozen `packages` map/reference is
unchanged. Ordinary authenticated candidate CI validates the installed consumer under
[the existing evidence contract](../ci_validation.md); do not
credit this source-only run as qualification. Keep growth, GUI and rollout commits
separate. Anemone can independently update its test pin plus hash-qualified
`requirements/validation-py314.txt` after the release; no runtime lockstep is needed.
Training recap remains direct argparse because no simplification was demonstrated.

## Proposed short configuration convention

For review with the design-guidance owner; this does not change AGENTS or skills.

- Prefer Parsley when an application composes YAML/presets, CLI and selective
  Python inputs into ordinary domain dataclasses. Prefer direct argparse for
  routing, read-only commands or a single input layer that already stays simple.
- Put ordinary defaults on the input/domain dataclass. Keep invocation environment
  fallback and operation-specific scientific defaults at their application owner.
- Add a scientific parameter with its type, meaning and default; preserve existing
  option spelling. Generate help/aliases from metadata when using generated CLI.
  A handwritten CLI retains its required converter/action declaration.
- Use SUPPRESS/key membership for omission. Explicit null, false, zero, empty and
  default-equal inputs remain supplied. Never infer presence from value equality.
- Compose first, construct/validate once, then perform effects. Keep sparse input
  mappings distinct from complete typed domain objects.
- For a resumable parameter, add omission, explicit-default, matching and conflict
  tests at the actual recipe reader. Input provenance does not authorize identity
  changes, new resource budgets, recovery or a different installed producer.
