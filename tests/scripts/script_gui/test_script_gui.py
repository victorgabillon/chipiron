"""Test the script_gui functionality by simulating user inputs and creating scripts."""

import logging
import sys
from dataclasses import asdict
from typing import TYPE_CHECKING

import pytest
from dacite import MissingValueError
from parsley import create_parsley

from chipiron.players.player_args import PlayerArgs
from chipiron.players.player_ids import PlayerConfigTag
from chipiron.scripts.factory import create_script
from chipiron.scripts.gui_launcher import (
    ArgsChosenByUser,
    ScriptGUIType,
    generate_inputs,
)
from chipiron.scripts.gui_launcher.builders import MissingLauncherParticipantsError
from chipiron.scripts.gui_launcher.models import ParticipantSelection
from chipiron.scripts.one_match.one_match import MatchScriptArgs
from chipiron.utils.small_tools import get_package_root_path, resolve_package_path

if TYPE_CHECKING:
    from pathlib import Path

    from chipiron.scripts.script import Script

args_chosen_by_user_list: list[ArgsChosenByUser] = [
    ArgsChosenByUser(
        type=ScriptGUIType.PLAY_OR_WATCH_A_GAME,
        participants=[
            ParticipantSelection(player_tag=PlayerConfigTag.GUI_HUMAN),
            ParticipantSelection(
                player_tag=PlayerConfigTag.RECUR_ZIPF_BASE_3,
                strength=1,
            ),
        ],
    ),
    ArgsChosenByUser(
        type=ScriptGUIType.PLAY_OR_WATCH_A_GAME,
        participants=[
            ParticipantSelection(player_tag=PlayerConfigTag.GUI_HUMAN),
            ParticipantSelection(player_tag=PlayerConfigTag.UNIFORM, strength=1),
        ],
    ),
    ArgsChosenByUser(
        type=ScriptGUIType.PLAY_OR_WATCH_A_GAME,
        participants=[
            ParticipantSelection(player_tag=PlayerConfigTag.GUI_HUMAN),
            ParticipantSelection(player_tag=PlayerConfigTag.CHIPIRON, strength=2),
        ],
    ),
    ArgsChosenByUser(
        type=ScriptGUIType.PLAY_OR_WATCH_A_GAME,
        participants=[
            ParticipantSelection(player_tag=PlayerConfigTag.CHIPIRON, strength=2),
            ParticipantSelection(player_tag=PlayerConfigTag.GUI_HUMAN),
        ],
    ),
    ArgsChosenByUser(
        type=ScriptGUIType.PLAY_OR_WATCH_A_GAME,
        participants=[
            ParticipantSelection(player_tag=PlayerConfigTag.GUI_HUMAN),
            ParticipantSelection(player_tag=PlayerConfigTag.GUI_HUMAN),
        ],
    ),
    ArgsChosenByUser(
        type=ScriptGUIType.PLAY_OR_WATCH_A_GAME,
        participants=[
            ParticipantSelection(player_tag=PlayerConfigTag.CHIPIRON, strength=2),
            ParticipantSelection(player_tag=PlayerConfigTag.CHIPIRON, strength=2),
        ],
    ),
    ArgsChosenByUser(
        type=ScriptGUIType.PLAY_OR_WATCH_A_GAME,
        participants=[
            ParticipantSelection(player_tag=PlayerConfigTag.CHIPIRON, strength=None),
            ParticipantSelection(player_tag=PlayerConfigTag.GUI_HUMAN, strength=4),
        ],
    ),
    ArgsChosenByUser(
        type=ScriptGUIType.PLAY_OR_WATCH_A_GAME,
        participants=[
            ParticipantSelection(player_tag=PlayerConfigTag.UNIFORM, strength=0),
            ParticipantSelection(
                player_tag=PlayerConfigTag.RECUR_ZIPF_BASE_3, strength=1
            ),
        ],
    ),
]


@pytest.mark.parametrize("choices", args_chosen_by_user_list)
def test_selected_presets_survive_strength_overrides(choices: ArgsChosenByUser) -> None:
    """The real GUI builder must keep the preset while changing only its limit."""
    _, extra, config = generate_inputs(choices)
    assert extra is not None
    assert extra["gui"] is True
    assert extra["base_script_args"]["seed"] == 0
    assert extra["match_args"]["player_one"] is choices.participants[0].player_tag
    assert extra["match_args"]["player_two"] is choices.participants[1].player_tag
    parsed = create_parsley(
        MatchScriptArgs, package_name=get_package_root_path("chipiron")
    ).parse_arguments(
        extra_args=extra, config_file_path=resolve_package_path(config), argv=[]
    )
    for index, participant in enumerate(choices.participants):
        actual = getattr(
            parsed.match_args, "player_one" if index == 0 else "player_two"
        )
        assert isinstance(actual, PlayerArgs)
        expected = participant.player_tag.get_players_args()
        assert actual.name == expected.name
        if participant.strength is not None and not participant.player_tag.is_human():
            assert (
                actual.main_move_selector.anemone_args.stopping_criterion.tree_branch_limit
                == 4 * 10**participant.strength
            )
            before = asdict(expected)
            after = asdict(actual)
            before["main_move_selector"]["anemone_args"]["stopping_criterion"] = after[
                "main_move_selector"
            ]["anemone_args"]["stopping_criterion"]
            assert after == before
        else:
            assert actual == expected


def test_gui_inputs_reach_real_script_configuration(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Exercise routing, factory, Script.initiate and parse persistence before game/UI effects."""
    from chipiron.scripts import main_chipiron
    from chipiron.scripts.one_match.one_match import OneMatchScript

    received: list[MatchScriptArgs] = []
    choices = args_chosen_by_user_list[-1]

    def configuration_only(
        self: OneMatchScript, base_script: Script[MatchScriptArgs]
    ) -> None:
        self.base_script = base_script
        received.append(base_script.initiate(str(tmp_path)))

    monkeypatch.setattr(OneMatchScript, "__init__", configuration_only)
    monkeypatch.setattr(
        main_chipiron,
        "script_gui",
        lambda: generate_inputs(choices),
    )
    monkeypatch.setattr(sys, "argv", ["chipiron"])
    script_type, extra, config, logging_args = main_chipiron.get_script_and_args()
    caplog.set_level(logging.INFO, logger="chipiron_app")
    create_script(
        script_type,
        extra,
        config,
        should_parse_command_line_arguments=False,
        parsley_logging_level=logging.INFO,
    )
    assert len(received) == 1
    assert isinstance(received[0].match_args.player_one, PlayerArgs)
    assert (
        received[0].match_args.player_one.name
        == choices.participants[0].player_tag.get_players_args().name
    )
    assert list(tmp_path.rglob("base_script_merge.yaml"))
    assert any("Merged args" in record.message for record in caplog.records)
    assert logging_args.parsley == logging.ERROR


def test_missing_player_fields_are_not_filled_by_the_gui_fix() -> None:
    """An incomplete replacement still fails; only explicit overwrite preserves a preset."""
    with pytest.raises(MissingValueError, match=r"match_args.player_one.name"):
        create_parsley(MatchScriptArgs).parse_arguments(
            argv=[], extra_args={"match_args": {"player_one": {"oracle_play": False}}}
        )


def test_gui_rejects_missing_participants() -> None:
    """Clearing the UI after its default initialization must remain a refusal."""
    choices = ArgsChosenByUser()
    choices.participants.clear()
    with pytest.raises(MissingLauncherParticipantsError):
        generate_inputs(choices)


def test_tree_visualization_keeps_absent_gui_overrides() -> None:
    """The other public builder route retains its original tuple and None input."""
    from chipiron.scripts import ScriptType

    script_type, extra, config = generate_inputs(
        ArgsChosenByUser(type=ScriptGUIType.TREE_VISUALIZATION)
    )
    assert script_type is ScriptType.TREE_VISUALIZATION
    assert extra is None
    assert config == "scripts/tree_visualization/inputs/base/exp_options.yaml"


def test_legacy_gui_import_returns_mapping() -> None:
    """The old import path remains available with the same new payload contract."""
    from chipiron.scripts.script_gui.script_gui_custom import (
        generate_inputs as legacy_generate_inputs,
    )

    script_type, extra, config = legacy_generate_inputs(args_chosen_by_user_list[0])
    assert extra is not None
    assert extra["match_args"]["player_one"] is PlayerConfigTag.GUI_HUMAN
    assert extra["match_args"]["player_two"] is PlayerConfigTag.RECUR_ZIPF_BASE_3
    assert script_type.value == "one_match"
    assert config == "package://scripts/one_match/inputs/gui_launcher/exp_options.yaml"
