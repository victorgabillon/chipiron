# Chipiron Scripts

Use the game launcher from the repository root. Select a registered script with
`--script_name` and provide its YAML configuration with `--config_file_name`.
Morpion bootstrap uses the separate `chipiron-bootstrap` entry point; see its
[operator guide](../environments/morpion/bootstrap/README.md).



## Base case with a GUI to play against chipiron or watch it play

Starts a gui to choose your options of play.

```console
python3 -m chipiron.scripts.main_chipiron
```

## Configuration ownership

Pass incomplete programmatic inputs as sparse mappings. Ordinary dataclasses
define the schema; Parsley composes YAML, presets, CLI and these overrides before
constructing the final objects. For example, this only parses configuration:

```python
from parsley import create_parsley
from chipiron.players.player_ids import PlayerConfigTag
from chipiron.scripts.one_match.one_match import MatchScriptArgs
from chipiron.utils.small_tools import get_package_root_path

args = create_parsley(
    MatchScriptArgs, package_name=get_package_root_path("chipiron")
).parse_arguments(
    argv=[],
    extra_args={
        "gui": False,
        "match_args": {"player_one": PlayerConfigTag.RANDOM},
        "base_script_args": {"seed": 0},
    },
)
```

For local diagnosis with Parsley 0.5.0, use the same schema and inputs with
`parse_result(..., inspect=True)`, then `result.explain()` or `result.as_dict()`.
The [Parsley inspection guide](https://github.com/victorgabillon/parsley/blob/v0.5.0/docs/configuration_inspection.md)
includes a runnable real GUI/preset example with nested strength overrides and
origins. Inspection returns a raw typed `result.configuration`; its text/data views
redact sensitive fields. It starts no script or match manager and is separate from
scientific provenance. Omitted input, explicit null, false, zero and empty values
keep their existing meaning. Public partial helpers remain compatibility APIs.

`Script.initiate` owns that composition and constructor validation. The one-match
script passes its result to
[`create_match_manager_from_resolved_args`](../games/domain/match/match_factories.py),
which preserves those objects and does not run their constructors again.
It requires fully resolved configuration, including nested game settings.
Do not mutate configuration between validation and assembly.

Direct callers constructing `MatchArgs()` still have unresolved preset fields;
they must use `create_match_manager_from_args`, which resolves before delegating
to the same assembly function. A dataclass instance alone is not evidence that
its nested values are resolved. Both routes retain the existing topology and
schedule validation before manager use. The public Parsley partial helpers remain
compatible for callers that need them; new incomplete inputs need no generated
classes. Scientific dependencies and replay contracts are independent of this
configuration boundary.

The repository's `scripts/benchmark_match_configuration.py` measures parser setup
and real `Script.initiate` through both match-manager configuration routes. Run
it in a fresh process for each already installed candidate, using the same
dependencies and interpreter:

```console
python scripts/benchmark_match_configuration.py --repetitions 7 > /tmp/match-configuration.json
```

It loads the actual GUI presets, persists configuration in a temporary directory,
and stops before game resources are created. JSON records imported package paths
separately from the script, all samples, generated classes, rollout constructor
hooks, object retention, default isolation and a complete typed-value digest.
Only the temporary output-folder field is normalized for comparisons. The first
wrapper run is cold; reported medians alternate the two routes after warm-up.
These are configuration measurements, not game throughput or CI qualification.

## Available Scripts

- **one_match**: Play a match between two players.
- **league**: Run a league of selected players and compute Elo ratings.
- **learn_nn**: Learn Neural Networks from a database of labelled boards.
- **learn_nn_from_scratch**: Train a neural network from scratch using value and fixed board datasets.
- **base_tree_exploration**: Run tree exploration benchmarks.
- **tree_visualization**: Visualize a search tree.
- **replay_match**: Replay a saved game.

The accepted names are defined in [`ScriptType`](script_type.py) and mapped to
implementations in [`get_script.py`](get_script.py).

### One match:

This allows to play a match between two players.

```console
python3 -m chipiron.scripts.main_chipiron --script_name one_match --config_file_name src/chipiron/scripts/one_match/inputs/base/exp_options.yaml
```

### League

This allows to run a league of selected players and compute their Elo ratings.





```console
python3 -m chipiron.scripts.main_chipiron --script_name league
```


### Train a neural network on a labelled dataset

This learns Neural Networks from a database of labelled boards.
```console
python3 -m chipiron.scripts.main_chipiron --script_name learn_nn --config_file_name src/chipiron/scripts/learn_nn_supervised/exp_options.yaml
```


<!---### Script: learn nn from supervised datasets
This learns Neural Networks from a database of labelled boards.
```console
python3 main_chipiron.py --script_name learn_nn --config_file_name scripts/learn_nn_supervised/exp_options.yaml
```
-->
