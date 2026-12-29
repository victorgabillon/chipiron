# Native play and replay

The launcher stays in CustomTkinter; live games and recorded chess replays stay in
PySide6. All three use the packaged Chipiron family palette and artwork. No browser,
external asset service or additional game search is involved.

Choose a game, starting position and participants in that order. The miniature
uses the selected chess FEN or the released rules' standard checkers/Morpion
position. Integer reduction shows its exact starting value. The summary describes
the actual registry choices. Solo games have one participant; strength appears
only for players that support it. **Start this game** passes the setup through the
existing argument builder. **Advanced options** retains the saved-search-tree tool.

In a live game, turn status and the latest action stay beside the board. The
board scales with the window, including its click coordinates. **Pause / Resume**
(Space), **Back one move** and **Close** use the existing runtime mailbox commands.
The match still closes its window when the runtime reports that the match has
finished. The move history and participant progress are runtime observations.
**Position and evaluation details** expands the exact position, legal moves and
reported evaluations. Values from different evaluators need not share a scale;
certainty labels are preserved and an estimate is not a proven result.

Recorded chess replay begins at the recording's own root position, including
nonstandard positions and recordings with no moves. Use **Previous / Next**,
Left / Right (the existing 1 / 2 shortcuts also work), or **Play replay / Pause
replay** (Space). Playback uses a Qt timer and stops at the last recorded move;
going backwards pauses playback. The recording is never modified. The FEN remains
available under **Position details**.

The compact native artwork is decorative; controls have text labels and visible
keyboard focus. Qt registers the bundled fonts for this application, and CTk loads
them through its existing font manager. Native font fallback is retained when a
platform cannot load them. Search trees and candidate explanations are shown only
by their existing data-owning tools; these windows do not synthesize search data.
