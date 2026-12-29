"""CustomTkinter UI for the script launcher."""

from dataclasses import dataclass
from importlib.resources import files
from tkinter import Canvas
from tkinter import font as tkfont
from typing import Any, cast

import chess
import customtkinter as _customtkinter
from atomheart.games.morpion import initial_state as morpion_initial_state
from PIL import Image

from chipiron.displays.native_theme import (
    BOARD_DARK,
    BOARD_LIGHT,
    INK,
    KELP,
    PAPER,
    SECONDARY,
    SURFACE,
)
from chipiron.environments.checkers.types import CheckersState
from chipiron.environments.types import GameKind

from .builders import generate_inputs
from .logic import apply_game_kind_defaults
from .models import ArgsChosenByUser, ScriptGUIType
from .participant_selection import ParticipantSelection
from .registries import (
    launcher_spec_for_game,
    player_label_for_tag,
    player_option_for_label,
)

ctk: Any = _customtkinter
STRENGTH_OPTIONS: tuple[str, ...] = ("1", "2", "3", "4", "5")


@dataclass(frozen=True, slots=True)
class ParticipantRowModel:
    """Pure UI model for one participant row."""

    label_text: str
    player_labels: tuple[str, ...]
    selected_player_label: str
    show_strength: bool
    strength_value: str


@dataclass(slots=True)
class ParticipantRowWidgets:
    """Widget bundle for one participant row."""

    label_widget: Any
    player_var: Any
    player_menu: Any
    strength_label: Any
    strength_var: Any
    strength_menu: Any

    def destroy(self) -> None:
        """Destroy the widgets owned by this row."""
        self.label_widget.destroy()
        self.player_menu.destroy()
        self.strength_label.destroy()
        self.strength_menu.destroy()


def participant_row_models_for_state(
    args_chosen_by_user: ArgsChosenByUser,
) -> tuple[ParticipantRowModel, ...]:
    """Build pure row models from the launcher state."""
    launcher_spec = launcher_spec_for_game(args_chosen_by_user.game_kind)
    player_labels = tuple(option.label for option in launcher_spec.player_options)
    row_models: list[ParticipantRowModel] = []

    for index, participant in enumerate(args_chosen_by_user.participants):
        selected_player_label = player_label_for_tag(
            args_chosen_by_user.game_kind,
            participant.player_tag,
        )
        row_models.append(
            ParticipantRowModel(
                label_text=(
                    launcher_spec.participant_labels[index]
                    if index < len(launcher_spec.participant_labels)
                    else f"Participant {index + 1}"
                ),
                player_labels=player_labels,
                selected_player_label=selected_player_label,
                show_strength=player_option_for_label(
                    args_chosen_by_user.game_kind,
                    selected_player_label,
                ).supports_strength,
                strength_value=str(
                    participant.strength if participant.strength is not None else 1
                ),
            )
        )

    return tuple(row_models)


def _set_user_args_from_ui(
    args_chosen_by_user: ArgsChosenByUser,
    game_var: Any,
    participant_rows: list[ParticipantRowWidgets],
    starting_position_choice: Any,
) -> None:
    """Save current widget values into ArgsChosenByUser."""
    game_kind = GameKind(cast("str", game_var.get()))
    args_chosen_by_user.type = ScriptGUIType.PLAY_OR_WATCH_A_GAME
    args_chosen_by_user.game_kind = game_kind
    participants: list[ParticipantSelection] = []
    for row in participant_rows:
        option = player_option_for_label(game_kind, cast("str", row.player_var.get()))
        participants.append(
            ParticipantSelection(
                player_tag=option.tag,
                strength=int(row.strength_var.get())
                if option.supports_strength
                else None,
            )
        )
    args_chosen_by_user.participants = participants
    args_chosen_by_user.starting_position_key = cast(
        "str", starting_position_choice.get()
    )


def _set_tree_visualization(args_chosen_by_user: ArgsChosenByUser) -> None:
    """Switch launcher state to tree-visualization mode."""
    args_chosen_by_user.type = ScriptGUIType.TREE_VISUALIZATION


def match_summary_for_state(args: ArgsChosenByUser) -> str:
    """Describe the selected registry configuration without loading a player."""
    spec = launcher_spec_for_game(args.game_kind)
    descriptions = []
    for label, participant in zip(
        spec.participant_labels, args.participants, strict=True
    ):
        name = player_label_for_tag(args.game_kind, participant.player_tag)
        strength = (
            f" · strength {participant.strength}"
            if participant.strength is not None
            else ""
        )
        descriptions.append(f"{label}: {name}{strength}")
    game = args.game_kind.value.replace("_", " ").capitalize()
    return f"{game} · {args.starting_position_key}\n" + "\n".join(descriptions)


def available_font(preferred: str, root: Any) -> str:
    """Use a scalable native fallback when Tk cannot load packaged TrueType fonts."""
    families = {name.casefold(): name for name in tkfont.families(root)}
    return families.get(
        preferred.casefold(), families.get("helvetica", "TkDefaultFont")
    )


def draw_starting_position(canvas: Any, args: ArgsChosenByUser) -> None:
    """Draw a read-only miniature from released rules and the selected start preset."""
    canvas.delete("all")
    size = 256
    start = launcher_spec_for_game(args.game_kind).starting_positions[
        args.starting_position_key
    ]
    if args.game_kind == GameKind.INTEGER_REDUCTION:
        canvas.create_text(
            size / 2,
            size / 2,
            text=start,
            font=(available_font("Manrope", canvas), 66, "bold"),
            fill=KELP,
        )
        return
    if args.game_kind == GameKind.MORPION:
        points = morpion_initial_state().points
        min_x, max_x = min(x for x, _ in points), max(x for x, _ in points)
        min_y, max_y = min(y for _, y in points), max(y for _, y in points)
        step = (size - 48) / max(max_x - min_x, max_y - min_y)
        for x, y in points:
            px, py = 24 + (x - min_x) * step, 24 + (y - min_y) * step
            canvas.create_oval(px - 4, py - 4, px + 4, py + 4, fill=INK, outline=INK)
        return
    chess_board = chess.Board(start) if args.game_kind == GameKind.CHESS else None
    checker_pieces = (
        CheckersState.standard().pieces_by_square() if chess_board is None else []
    )
    for row in range(8):
        for col in range(8):
            x, y = col * 32, row * 32
            canvas.create_rectangle(
                x,
                y,
                x + 32,
                y + 32,
                fill=BOARD_DARK if (row + col) % 2 else BOARD_LIGHT,
                width=0,
            )
            if chess_board is not None:
                piece = chess_board.piece_at(chess.square(col, 7 - row))
                if piece is not None:
                    canvas.create_text(
                        x + 16,
                        y + 17,
                        text=piece.unicode_symbol(),
                        font=(available_font("DejaVu Sans", canvas), 24),
                        fill=INK,
                    )
            elif (row + col) % 2:
                piece_value = checker_pieces[row * 4 + col // 2]
                if piece_value:
                    canvas.create_oval(
                        x + 6,
                        y + 6,
                        x + 26,
                        y + 26,
                        fill=SURFACE if piece_value > 0 else INK,
                        outline=INK,
                        width=2,
                    )


def build_script_gui(root: Any, args_chosen_by_user: ArgsChosenByUser) -> None:
    """Build a native, registry-driven launcher with an honest match preview."""
    ctk.set_appearance_mode("light")
    font_resources = files("chipiron").joinpath("data/visual_identity/fonts")
    for name in ("DMSans_400Regular.ttf", "Manrope_700Bold.ttf"):
        ctk.FontManager.load_font(str(font_resources.joinpath(name)))
    root.title("Chipiron · Choose your game")
    root.configure(fg_color=PAPER)
    root.geometry("980x780")
    root.minsize(860, 680)
    root.grid_columnconfigure(0, weight=3)
    root.grid_columnconfigure(1, weight=2)
    root.grid_rowconfigure(1, weight=1)
    heading_family = available_font("Manrope", root)
    body_family = available_font("DM Sans", root)
    ctk.ThemeManager.theme["CTkFont"]["family"] = body_family
    heading_font = (heading_family, 24, "bold")
    body_font = (body_family, 16)
    ctk.CTkLabel(
        root,
        text="A small laboratory for curious players",
        font=heading_font,
        text_color=INK,
    ).grid(row=0, column=0, columnspan=2, sticky="w", padx=28, pady=(24, 20))
    options = ctk.CTkScrollableFrame(root, fg_color=SURFACE, corner_radius=18)
    options.grid(row=1, column=0, sticky="nsew", padx=(24, 12), pady=(0, 24))
    options.grid_columnconfigure(0, weight=1)
    summary_panel = ctk.CTkFrame(root, fg_color=SURFACE, corner_radius=18)
    summary_panel.grid(row=1, column=1, sticky="nsew", padx=(12, 24), pady=(0, 24))
    summary_panel.grid_columnconfigure(0, weight=1)
    with Image.open(
        str(files("chipiron").joinpath("data/visual_identity/brand/Parsley.png"))
    ) as image:
        mascot = ctk.CTkImage(light_image=image.copy(), size=(88, 88))
    ctk.CTkLabel(summary_panel, image=mascot, text="").grid(
        row=0, column=0, pady=(18, 0)
    )
    ctk.CTkLabel(
        summary_panel,
        text="Parsley helps you set up",
        font=(heading_family, 18, "bold"),
        text_color=INK,
    ).grid(row=1, column=0, pady=(0, 12))
    preview = Canvas(
        summary_panel, width=256, height=256, background=SURFACE, highlightthickness=0
    )
    preview.grid(row=2, column=0, padx=20)
    summary = ctk.CTkLabel(
        summary_panel,
        text="",
        font=body_font,
        text_color=INK,
        wraplength=300,
        justify="left",
    )
    summary.grid(row=3, column=0, padx=20, pady=20, sticky="w")
    error = ctk.CTkLabel(
        summary_panel, text="", text_color="#8C360C", wraplength=300, justify="left"
    )
    error.grid(row=4, column=0, padx=20)

    menu_style = {
        "fg_color": KELP,
        "button_color": KELP,
        "button_hover_color": "#125449",
        "height": 44,
        "font": body_font,
        "dropdown_font": body_font,
        "anchor": "w",
    }
    ctk.CTkLabel(
        options,
        text="1 · Choose a game",
        font=(heading_family, 20, "bold"),
        text_color=INK,
    ).grid(row=0, column=0, padx=18, pady=(20, 10), sticky="w")
    game_var = ctk.StringVar(value=args_chosen_by_user.game_kind.value)
    game_menu = ctk.CTkOptionMenu(
        options,
        values=[game_kind.value for game_kind in GameKind],
        variable=game_var,
        **menu_style,
    )
    game_menu.grid(row=1, column=0, padx=18, sticky="ew")
    ctk.CTkLabel(
        options,
        text="2 · Starting position",
        font=(heading_family, 20, "bold"),
        text_color=INK,
    ).grid(row=2, column=0, padx=18, pady=(24, 10), sticky="w")
    starting_position_choice = ctk.StringVar(
        value=args_chosen_by_user.starting_position_key
    )
    starting_position_menu = ctk.CTkOptionMenu(
        options,
        values=[args_chosen_by_user.starting_position_key],
        variable=starting_position_choice,
        **menu_style,
    )
    starting_position_menu.grid(row=3, column=0, padx=18, sticky="ew")
    ctk.CTkLabel(
        options,
        text="3 · Who is playing?",
        font=(heading_family, 20, "bold"),
        text_color=INK,
    ).grid(row=4, column=0, padx=18, pady=(24, 10), sticky="w")
    participants_frame = ctk.CTkFrame(options, fg_color="transparent")
    participants_frame.grid(row=5, column=0, sticky="ew", padx=18)
    participants_frame.grid_columnconfigure(0, weight=1)
    participant_rows: list[ParticipantRowWidgets] = []
    updating = False

    def refresh_summary(*_args: Any) -> None:
        if updating:
            return
        _set_user_args_from_ui(
            args_chosen_by_user, game_var, participant_rows, starting_position_choice
        )
        summary.configure(text=match_summary_for_state(args_chosen_by_user))
        draw_starting_position(preview, args_chosen_by_user)
        error.configure(text="")

    def update_strength_visibility(row: ParticipantRowWidgets) -> None:
        option = player_option_for_label(
            GameKind(cast("str", game_var.get())), cast("str", row.player_var.get())
        )
        for widget in (row.strength_label, row.strength_menu):
            if option.supports_strength:
                widget.grid()
            else:
                widget.grid_remove()
        row.strength_menu.configure(
            state="normal" if option.supports_strength else "disabled"
        )
        refresh_summary()

    def rebuild_options() -> None:
        nonlocal updating
        updating = True
        spec = launcher_spec_for_game(args_chosen_by_user.game_kind)
        for row in participant_rows:
            row.destroy()
        participant_rows.clear()
        for index, model in enumerate(
            participant_row_models_for_state(args_chosen_by_user)
        ):
            label = ctk.CTkLabel(
                participants_frame,
                text=model.label_text,
                font=body_font,
                text_color=INK,
            )
            label.grid(row=index * 3, column=0, sticky="w", pady=(8, 4))
            player_var = ctk.StringVar(value=model.selected_player_label)
            player_menu = ctk.CTkOptionMenu(
                participants_frame,
                values=list(model.player_labels),
                variable=player_var,
                **menu_style,
            )
            player_menu.grid(
                row=index * 3 + 1, column=0, columnspan=2, sticky="ew", pady=(0, 8)
            )
            strength_label = ctk.CTkLabel(
                participants_frame, text="Search strength", text_color=SECONDARY
            )
            strength_label.grid(row=index * 3 + 2, column=0, sticky="w")
            strength_var = ctk.StringVar(value=model.strength_value)
            strength_menu = ctk.CTkOptionMenu(
                participants_frame,
                values=list(STRENGTH_OPTIONS),
                variable=strength_var,
                width=80,
                **menu_style,
            )
            strength_menu.grid(row=index * 3 + 2, column=1, sticky="e")
            row = ParticipantRowWidgets(
                label,
                player_var,
                player_menu,
                strength_label,
                strength_var,
                strength_menu,
            )
            participant_rows.append(row)

            def on_player_changed(
                *_ignored: object, row: ParticipantRowWidgets = row
            ) -> None:
                update_strength_visibility(row)

            player_var.trace_add("write", on_player_changed)
            strength_var.trace_add("write", refresh_summary)
            update_strength_visibility(row)
        starting_position_menu.configure(values=list(spec.starting_positions))
        starting_position_choice.set(args_chosen_by_user.starting_position_key)
        updating = False
        refresh_summary()

    def on_game_changed(*_args: Any) -> None:
        args_chosen_by_user.game_kind = GameKind(cast("str", game_var.get()))
        apply_game_kind_defaults(args_chosen_by_user)
        rebuild_options()

    game_var.trace_add("write", on_game_changed)
    starting_position_choice.trace_add("write", refresh_summary)

    def on_play_or_watch() -> None:
        refresh_summary()
        try:
            generate_inputs(args_chosen_by_user)
        except (ValueError, KeyError) as invalid:
            error.configure(text=f"Please review this setup: {invalid}")
            return
        root.destroy()

    def on_visualize_tree() -> None:
        _set_tree_visualization(args_chosen_by_user)
        root.destroy()

    ctk.CTkButton(
        summary_panel,
        text="Start this game",
        command=on_play_or_watch,
        fg_color=KELP,
        hover_color="#125449",
        height=48,
        font=body_font,
    ).grid(row=5, column=0, padx=20, pady=(4, 18), sticky="ew")
    ctk.CTkLabel(
        options,
        text="Only settings supported by this game and player are shown. Solo games have one participant.",
        wraplength=380,
        justify="left",
        text_color=SECONDARY,
        font=(body_family, 14),
    ).grid(row=6, column=0, padx=18, pady=24, sticky="w")
    advanced = ctk.CTkFrame(options, fg_color="transparent")
    advanced.grid(row=8, column=0, padx=18, pady=(0, 16), sticky="ew")
    ctk.CTkButton(
        advanced,
        text="Open a saved search tree",
        command=on_visualize_tree,
        fg_color=KELP,
        height=44,
    ).pack(fill="x")
    advanced.grid_remove()

    def toggle_advanced() -> None:
        if advanced.winfo_ismapped():
            advanced.grid_remove()
            advanced_button.configure(text="Advanced options ▸")
        else:
            advanced.grid()
            advanced_button.configure(text="Advanced options ▾")

    advanced_button = ctk.CTkButton(
        options,
        text="Advanced options ▸",
        command=toggle_advanced,
        fg_color="#E5F0E9",
        text_color=INK,
        hover_color="#D8E9DF",
        height=44,
    )
    advanced_button.grid(row=7, column=0, padx=18, pady=(0, 12), sticky="ew")
    rebuild_options()
