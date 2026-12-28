"""Module for test base tree exploration."""

import chipiron.scripts as scripts
from chipiron.players.player_ids import PlayerConfigTag
from chipiron.scripts.factory import create_script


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
