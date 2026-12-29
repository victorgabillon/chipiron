"""Independent exhaustive single-pile oracle, excluded from learning and search.

Only integer arithmetic and two explicit turn labels determine these results.
Taking the final stone wins; every optimal action is retained, including ties.
"""


def exhaustive_oracle(
    max_stones: int = 12,
) -> dict[tuple[int, str], tuple[int, tuple[int, ...]]]:
    """Solve all positions up to the bound by independent max/min recurrence."""
    if (
        not isinstance(max_stones, int)
        or isinstance(max_stones, bool)
        or max_stones < 0
    ):
        message = "Oracle bound must be a nonnegative integer."
        raise ValueError(message)
    solved: dict[tuple[int, str], tuple[int, tuple[int, ...]]] = {
        (0, "white"): (-1, ()),
        (0, "black"): (1, ()),
    }
    for stones in range(1, max_stones + 1):
        for turn, opponent in (("white", "black"), ("black", "white")):
            children = tuple(
                (action, solved[stones - action, opponent][0])
                for action in range(1, min(3, stones) + 1)
            )
            scores = tuple(score for _, score in children)
            best = max(scores) if turn == "white" else min(scores)
            solved[stones, turn] = (
                best,
                tuple(action for action, score in children if score == best),
            )
    return solved


def oracle_value(stones: int, turn: str) -> int:
    """Return the exact fixed-White utility of one position."""
    if turn not in {"white", "black"}:
        message = "Oracle turn must be white or black."
        raise ValueError(message)
    return exhaustive_oracle(stones)[stones, turn][0]


def optimal_actions(stones: int, turn: str) -> tuple[int, ...]:
    """Return every optimal legal action in increasing action order."""
    if turn not in {"white", "black"}:
        message = "Oracle turn must be white or black."
        raise ValueError(message)
    return exhaustive_oracle(stones)[stones, turn][1]
