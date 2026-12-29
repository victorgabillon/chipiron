"""Byte closure and volatile identity checks beneath game-owned recovery roots."""

from typing import TYPE_CHECKING

from .coordination import file_reference
from .integrity import require
from .observation import count, observed

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence
    from pathlib import Path

    from .bounded_contract import Ref


@observed("io.stat_inventory", detail=False)
def artifact_stat_identity(path: Path) -> dict[str, tuple[int, ...]]:
    """Fence a pinned, already hashed private artifact without rereading payloads.

    Private artifacts have one writer. Include directory membership and nanosecond
    change times so a replaced, added, removed or modified entry cannot use its
    earlier validation. This is volatile evidence, never a recovery authority.
    """
    result: dict[str, tuple[int, ...]] = {}
    for entry in [path, *sorted(path.rglob("*"))] if path.is_dir() else [path]:
        require(not entry.is_symlink(), "Symlinked prepared publication artifact.")
        value = entry.stat()
        count("stat.entries")
        result[entry.relative_to(path).as_posix()] = (
            value.st_dev,
            value.st_ino,
            value.st_mode,
            value.st_size,
            value.st_mtime_ns,
            value.st_ctime_ns,
        )
    return result


def verify_file_closure(
    root: Path, declared: Mapping[Path, Ref], payloads: Sequence[Path]
) -> dict[Path, dict[str, tuple[int, ...]]]:
    """Verify every declared byte and require coverage of all accepted payloads.

    The adapter decodes the recovery root and resolves its semantic dependencies
    before this call. Extra files never become accepted merely by being present.
    Returned stat fences are volatile; saved references remain the authority.
    """
    fences = {}
    for path, ref in declared.items():
        fences[path] = artifact_stat_identity(path)
        require(file_reference(root, path) == ref, "Recovery dependency bytes changed.")
    for path in payloads:
        fences.setdefault(path, artifact_stat_identity(path))
        candidates = sorted(path.rglob("*")) if path.is_dir() else [path]
        found = False
        for candidate in candidates:
            require(
                not any(p.is_symlink() for p in (candidate, *candidate.parents)),
                "Symlinked recovery payload.",
            )
            if candidate.is_file():
                found = True
                require(candidate in declared, "Recovery closure omits a root payload.")
        require(found, "Empty recovery payload.")
    return fences
