"""Keep composition before the match-manager resource boundary."""

from typing import TYPE_CHECKING, Any

import pytest
from anemone.tree_manager.opening_expansion_config import RolloutExpansionConfig
from parsley import create_parsley

from chipiron.games.domain.game.game_args import GameArgs
from chipiron.games.domain.game.game_tag import GameConfigTag
from chipiron.games.domain.match import match_factories
from chipiron.games.domain.match.match_args import MatchArgs
from chipiron.games.domain.match.match_role_schedule import TwoRoleMatchSchedule
from chipiron.games.domain.match.match_settings_args import MatchSettingsArgs
from chipiron.games.domain.match.match_tag import MatchConfigTag
from chipiron.players.player_args import PlayerArgs
from chipiron.players.player_ids import PlayerConfigTag
from chipiron.scripts.chipiron_args import ImplementationArgs
from chipiron.scripts.one_match.one_match import MatchScriptArgs, OneMatchScript
from chipiron.scripts.script import Script
from chipiron.scripts.script_args import BaseScriptArgs
from chipiron.utils.small_tools import get_package_root_path

if TYPE_CHECKING:
    from pathlib import Path


def test_script_configuration_reaches_match_manager_without_reconstruction(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Real initiation preserves hook results and isolates successive defaults."""
    assembled: list[dict[str, Any]] = []
    constructed: list[RolloutExpansionConfig] = []
    original_hook = RolloutExpansionConfig.__post_init__

    def observe_hook(self: RolloutExpansionConfig) -> None:
        original_hook(self)
        constructed.append(self)

    def assemble(**kwargs: Any) -> object:
        assembled.append(kwargs)
        return object()

    monkeypatch.setattr(RolloutExpansionConfig, "__post_init__", observe_hook)
    monkeypatch.setattr(match_factories, "create_match_manager", assemble)
    monkeypatch.setattr(Script, "base_experiment_output_folder", str(tmp_path))
    parser = create_parsley(
        MatchScriptArgs,
        should_parse_command_line_arguments=False,
        package_name=get_package_root_path("chipiron"),
    )
    for index in range(2):
        base_script = Script(
            parser=parser,
            extra_args={
                "gui": False,
                "match_args": {
                    "player_one": PlayerConfigTag.UNIFORM,
                    "player_two": PlayerConfigTag.RANDOM,
                },
                "base_script_args": {
                    "relative_script_instance_experiment_output_folder": str(index),
                },
            },
        )
        OneMatchScript(base_script)
        assert isinstance(base_script.args, MatchScriptArgs)
        match = base_script.args.match_args
        assert isinstance(match.match_setting, MatchSettingsArgs)
        assert assembled[index]["args_player_one"] is match.player_one
        assert assembled[index]["args_player_two"] is match.player_two
        assert assembled[index]["args_match"] is match.match_setting
        assert assembled[index]["args_game"] is match.match_setting.game_args
        assert assembled[index]["seed"] == 0
        assert assembled[index]["gui"] is False

    assert len(constructed) == 2
    assert constructed[0] is not constructed[1]
    assert assembled[0]["args_player_one"] is not assembled[1]["args_player_one"]
    assert assembled[0]["args_match"] is not assembled[1]["args_match"]
    assert len(list(tmp_path.rglob("one_match_script_merge.yaml"))) == 2


@pytest.mark.parametrize("nested", [False, True])
def test_direct_match_inputs_still_resolve_presets(
    nested: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An ordinary dataclass may still contain root or deeply nested presets."""
    assembled: list[dict[str, Any]] = []

    def assemble(**kwargs: Any) -> object:
        assembled.append(kwargs)
        return object()

    monkeypatch.setattr(match_factories, "create_match_manager", assemble)
    settings = (
        MatchSettingsArgs(
            schedule=TwoRoleMatchSchedule(
                number_of_games_player_one_on_first_role=1,
                number_of_games_player_one_on_second_role=0,
            ),
            game_args=GameConfigTag.PAIN,
        )
        if nested
        else MatchConfigTag.CUBO
    )
    inputs = MatchArgs(
        player_one=PlayerConfigTag.RANDOM,
        player_two=None,
        match_setting=settings,
    )
    match_factories.create_match_manager_from_args(
        inputs, BaseScriptArgs(seed=0), ImplementationArgs()
    )
    assert len(assembled) == 1
    assert isinstance(assembled[0]["args_player_one"], PlayerArgs)
    assert assembled[0]["args_player_two"] is None
    assert isinstance(assembled[0]["args_match"], MatchSettingsArgs)
    assert isinstance(assembled[0]["args_game"], GameArgs)
    assert assembled[0]["args_game"].max_half_moves is None
    assert assembled[0]["args_game"].each_player_has_its_own_thread is False
    assert inputs.player_one is PlayerConfigTag.RANDOM
    assert inputs.match_setting is settings


def test_invalid_script_configuration_fails_before_match_assembly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The constructor's real nested validation still precedes resource creation."""
    assembled: list[dict[str, Any]] = []

    def assemble(**kwargs: Any) -> object:
        assembled.append(kwargs)
        return object()

    monkeypatch.setattr(match_factories, "create_match_manager", assemble)
    monkeypatch.setattr(Script, "base_experiment_output_folder", str(tmp_path))
    base_script = Script(
        parser=create_parsley(
            MatchScriptArgs, should_parse_command_line_arguments=False
        ),
        extra_args={
            "gui": False,
            "match_args": {
                "player_one": PlayerConfigTag.UNIFORM,
                "player_one_overwrite": {
                    "main_move_selector": {
                        "type": "TreeAndValue",
                        "anemone_args": {
                            "type": "TreeAndValue",
                            "opening_expansion": {"rollout": {"max_extra_steps": -1}},
                        },
                    },
                },
            },
        },
    )
    with pytest.raises(ValueError, match="max_extra_steps must be non-negative"):
        OneMatchScript(base_script)
    assert assembled == []
