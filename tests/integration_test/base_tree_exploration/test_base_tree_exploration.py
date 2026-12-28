"""Module for test base tree exploration."""

from typing import TYPE_CHECKING

import chipiron.scripts as scripts
from chipiron.players.player_ids import PlayerConfigTag
from chipiron.scripts.base_tree_exploration.base_tree_exploration import (
    BaseTreeExplorationScript,
)
from chipiron.scripts.factory import create_script

if TYPE_CHECKING:
    from pathlib import Path

    import pytest


def test_base_tree_configuration_uses_sparse_inputs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Reach the real script configuration without running a tree search."""
    monkeypatch.setattr(
        BaseTreeExplorationScript, "base_experiment_output_folder", str(tmp_path)
    )
    script = create_script(
        script_type=scripts.ScriptType.BASE_TREE_EXPLORATION,
        extra_args={"player_config_tag": PlayerConfigTag.UNIFORM_DEPTH},
        should_parse_command_line_arguments=False,
    )
    assert isinstance(script, BaseTreeExplorationScript)
    assert script.args.player_config_tag is PlayerConfigTag.UNIFORM_DEPTH
    assert script.args.base_script_args.seed == 0


def test_base_tree_exploration() -> None:
    """Test base tree exploration."""
    print("Running the SCRIPT with config ")
    script_object: scripts.IScript = create_script(
        script_type=scripts.ScriptType.BASE_TREE_EXPLORATION,
        extra_args={"player_config_tag": PlayerConfigTag.UNIFORM_DEPTH},
        should_parse_command_line_arguments=False,
    )

    # run the script
    script_object.run()

    # terminate the script
    script_object.terminate()


if __name__ == "__main__":
    test_base_tree_exploration()
