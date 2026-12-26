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
