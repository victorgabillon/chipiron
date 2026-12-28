"""Builders for script types and arguments from GUI choices."""

from dataclasses import asdict
from typing import TYPE_CHECKING, Any

from anemone.progress_monitor.progress_monitor import (
    StoppingCriterionTypes,
)

from chipiron import scripts
from chipiron.environments.checkers.starting_position_args import (
    CheckersStandardStartingPositionArgs,
)
from chipiron.environments.chess.starting_position_args import (
    FenStartingPositionArgs,
    StartingPositionArgsType,
)
from chipiron.environments.integer_reduction.starting_position_args import (
    IntegerReductionValueStartingPositionArgs,
)
from chipiron.environments.morpion.starting_position_args import (
    MorpionStandardStartingPositionArgs,
)
from chipiron.environments.types import GameKind
from chipiron.games.domain.match.match_role_schedule import (
    SoloMatchSchedule,
    TwoRoleMatchSchedule,
)
from chipiron.games.domain.match.match_tag import MatchConfigTag
from chipiron.players.move_selector.move_selector_types import MoveSelectorTypes
from chipiron.utils.logger import chipiron_logger

from .models import ArgsChosenByUser, ScriptGUIType
from .registries import starting_positions_for_game

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from chipiron.environments.chess.starting_position_args import (
        AllStartingPositionArgs,
    )

    from .participant_selection import ParticipantSelection


class UnsupportedLauncherParticipantCountError(ValueError):
    """Raised when launcher state has an unsupported participant count."""

    def __init__(self, participant_count: int) -> None:
        """Initialize the error with the unsupported participant count."""
        super().__init__(
            "Launcher currently supports only 1 or 2 participants, "
            f"got {participant_count}."
        )


class MissingLauncherParticipantsError(ValueError):
    """Raised when launcher state has no selected participants."""

    def __init__(self) -> None:
        """Initialize the error for an empty participant selection."""
        super().__init__("Launcher state must contain at least one participant.")


def format_gui_args_for_display(gui_args: Mapping[str, Any] | None) -> str:
    """Display selected inputs without constructing or loading player presets."""
    if gui_args is None:
        return "None"
    parts: list[str] = []
    if gui_args.get("gui"):
        parts.append("GUI: Enabled")
    match_args = gui_args.get("match_args", {})
    for key, label in (
        ("player_one", "Player One"),
        ("player_two", "Player Two"),
        ("match_setting", "Match Setting"),
    ):
        value = match_args.get(key)
        if value is not None:
            parts.append(f"{label}: {getattr(value, 'name', value)}")
    base_args = gui_args.get("base_script_args", {})
    if base_args.get("profiling") is not None:
        parts.append(
            f"Profiling: {'Enabled' if base_args['profiling'] else 'Disabled'}"
        )
    if base_args.get("seed") is not None:
        parts.append(f"Random Seed: {base_args['seed']}")
    return "\n    ".join(parts) if parts else "Default settings"


def _schedule_for_participants(
    participants: Sequence[ParticipantSelection],
) -> SoloMatchSchedule | TwoRoleMatchSchedule:
    """Choose a neutral schedule from the configured participant topology."""
    if len(participants) == 1:
        return SoloMatchSchedule(number_of_games=1)
    if len(participants) == 2:
        return TwoRoleMatchSchedule(
            number_of_games_player_one_on_first_role=1,
            number_of_games_player_one_on_second_role=0,
        )
    raise UnsupportedLauncherParticipantCountError(len(participants))


def _game_args_from_user_choices(
    args_chosen_by_user: ArgsChosenByUser,
) -> dict[str, Any]:
    """Build game args from launcher state."""
    starting_positions = starting_positions_for_game(args_chosen_by_user.game_kind)
    starting_position_value = starting_positions[
        args_chosen_by_user.starting_position_key
    ]

    starting_position: AllStartingPositionArgs
    if args_chosen_by_user.game_kind is GameKind.CHESS:
        starting_position = FenStartingPositionArgs(
            type=StartingPositionArgsType.FEN, fen=starting_position_value
        )
    elif args_chosen_by_user.game_kind is GameKind.MORPION:
        starting_position = MorpionStandardStartingPositionArgs()
    elif args_chosen_by_user.game_kind is GameKind.CHECKERS:
        starting_position = CheckersStandardStartingPositionArgs()
    else:
        starting_position = IntegerReductionValueStartingPositionArgs(
            value=int(starting_position_value)
        )
    return {
        "game_kind": args_chosen_by_user.game_kind,
        "starting_position": asdict(starting_position),
    }


def _player_overwrite_from_participant(
    *,
    game_kind: GameKind,
    participant: ParticipantSelection,
) -> dict[str, Any]:
    """Change only the selected preset's nested search stopping criterion."""
    if (
        game_kind is not GameKind.CHESS
        or participant.player_tag.is_human()
        or participant.strength is None
    ):
        return {}
    return {
        "main_move_selector": {
            "type": MoveSelectorTypes.TREE_AND_VALUE,
            "anemone_args": {
                "stopping_criterion": {
                    "type": StoppingCriterionTypes.TREE_BRANCH_LIMIT,
                    "tree_branch_limit": 4 * 10**participant.strength,
                },
            },
        },
    }


def generate_inputs(
    args_chosen_by_user: ArgsChosenByUser,
) -> tuple[scripts.ScriptType, dict[str, Any] | None, str]:
    """Generate script type and arguments from GUI selections."""
    gui_args: dict[str, Any] | None

    match args_chosen_by_user.type:
        case ScriptGUIType.PLAY_OR_WATCH_A_GAME:
            participants = args_chosen_by_user.participants
            if not participants:
                raise MissingLauncherParticipantsError

            player_one = participants[0]
            player_two = participants[1] if len(participants) > 1 else None

            match_inputs: dict[str, Any] = {
                "match_setting": MatchConfigTag.DUDA,
                "match_setting_overwrite": {
                    "schedule": asdict(_schedule_for_participants(participants)),
                    "game_args": _game_args_from_user_choices(args_chosen_by_user),
                },
                "player_one": player_one.player_tag,
                "player_two": player_two.player_tag if player_two is not None else None,
            }
            for name, participant in (
                ("player_one", player_one),
                ("player_two", player_two),
            ):
                if participant is not None:
                    overwrite = _player_overwrite_from_participant(
                        game_kind=args_chosen_by_user.game_kind, participant=participant
                    )
                    if overwrite:
                        match_inputs[f"{name}_overwrite"] = overwrite
            gui_args = {
                "gui": True,
                "base_script_args": {"profiling": False, "seed": 0},
                "match_args": match_inputs,
            }
            # Keep participant choices in the input layer; resolve presets once
            # in Script.initiate, alongside CLI/YAML and programmatic overrides.
            config_file_name = (
                "package://scripts/one_match/inputs/gui_launcher/exp_options.yaml"
            )

            script_type = scripts.ScriptType.ONE_MATCH
        case ScriptGUIType.TREE_VISUALIZATION:
            config_file_name = "scripts/tree_visualization/inputs/base/exp_options.yaml"
            gui_args = None
            script_type = scripts.ScriptType.TREE_VISUALIZATION

    chipiron_logger.info(
        "GUI Configuration Selected:\n"
        "  Script Type: %s\n"
        "  Arguments:\n    %s\n"
        "  Config File: %s",
        script_type.name if hasattr(script_type, "name") else script_type,
        format_gui_args_for_display(gui_args),
        config_file_name,
    )

    return script_type, gui_args, config_file_name
