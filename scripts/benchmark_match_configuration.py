"""Measure real match configuration without creating game resources.

Run once per installed Parsley candidate in a fresh process. The imported packages
and this script are identified separately in the JSON result. Only the terminal
``create_match_manager`` resource assembly is replaced; script initiation, preset
loading, constructor hooks, seed setup and configuration persistence remain real.
"""

import argparse
import dataclasses
import hashlib
import importlib.metadata
import json
import logging
import statistics
import sys
import time
from enum import Enum
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING, Any
from unittest.mock import patch

import anemone
import parsley
from anemone.tree_manager.opening_expansion_config import RolloutExpansionConfig
from parsley import create_parsley

import chipiron
from chipiron.games.domain.match import match_factories
from chipiron.games.domain.match.match_settings_args import MatchSettingsArgs
from chipiron.players.player_ids import PlayerConfigTag
from chipiron.scripts.gui_launcher import ArgsChosenByUser, generate_inputs
from chipiron.scripts.gui_launcher.models import ParticipantSelection
from chipiron.scripts.one_match import one_match
from chipiron.scripts.script import Script
from chipiron.utils.logger import chipiron_logger
from chipiron.utils.small_tools import get_package_root_path

if TYPE_CHECKING:
    from collections.abc import Callable


def _snapshot(value: Any, path: str = "") -> Any:
    """Retain every value and dataclass/enum type, normalizing only output location."""
    if path == "base_script_args.experiment_output_folder":
        return "$BENCHMARK_OUTPUT"
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return {
            "dataclass": f"{type(value).__module__}.{type(value).__qualname__}",
            "fields": {
                field.name: _snapshot(
                    getattr(value, field.name), f"{path}.{field.name}".lstrip(".")
                )
                for field in dataclasses.fields(value)
            },
        }
    if isinstance(value, Enum):
        return {
            "enum": f"{type(value).__module__}.{type(value).__qualname__}",
            "value": value.value,
        }
    if isinstance(value, Path):
        return {"path": str(value)}
    if isinstance(value, dict):
        return {key: _snapshot(item) for key, item in value.items()}
    if isinstance(value, list | tuple):
        return {type(value).__name__: [_snapshot(item) for item in value]}
    return value


def _dataclass_ids(value: Any) -> set[int]:
    """Check isolation of the complete nested dataclass graph between parses."""
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        children = [getattr(value, field.name) for field in dataclasses.fields(value)]
        result = {id(value)}
    elif isinstance(value, dict):
        children, result = list(value.values()), set()
    elif isinstance(value, list | tuple):
        children, result = list(value), set()
    else:
        return set()
    for child in children:
        result.update(_dataclass_ids(child))
    return result


def measure(repetitions: int) -> dict[str, Any]:
    """Compare both configuration boundaries against the same imported artifact."""
    _, extra, config = generate_inputs(
        ArgsChosenByUser(
            participants=[
                ParticipantSelection(PlayerConfigTag.UNIFORM, strength=0),
                ParticipantSelection(PlayerConfigTag.RECUR_ZIPF_BASE_3, strength=1),
            ]
        )
    )
    assert extra is not None
    extra["gui"] = False
    extra["base_script_args"]["relative_script_instance_experiment_output_folder"] = (
        "match-configuration-benchmark"
    )
    counters = {"generated_classes": 0, "rollout_constructor_hooks": 0}
    original_make = dataclasses.make_dataclass
    original_hook = RolloutExpansionConfig.__post_init__
    original_initiate = Script.initiate
    active: dict[str, Any] = {}
    retained: list[one_match.MatchScriptArgs] = []
    previous_ids: set[int] = set()
    expected: Any = None

    def counted_make(*args: Any, **kwargs: Any) -> Any:
        counters["generated_classes"] += 1
        return original_make(*args, **kwargs)

    def counted_hook(self: RolloutExpansionConfig) -> None:
        counters["rollout_constructor_hooks"] += 1
        original_hook(self)

    def timed(call: Callable[[], Any]) -> tuple[Any, dict[str, Any]]:
        before = dict(counters)
        started = time.perf_counter()
        result = call()
        elapsed = (time.perf_counter() - started) * 1000
        return result, {
            "milliseconds": elapsed,
            **{name: counters[name] - before[name] for name in counters},
        }

    def initiate(self: Script, *args: Any, **kwargs: Any) -> Any:
        active["initiate_started"] = time.perf_counter()
        result, active["initiate"] = timed(
            lambda: original_initiate(self, *args, **kwargs)
        )
        return result

    def assemble(**kwargs: Any) -> object:
        active["initiate_to_assembly_ms"] = (
            time.perf_counter() - active["initiate_started"]
        ) * 1000
        active["assembled"] = kwargs
        return object()

    def boundary(*args: Any, **kwargs: Any) -> Any:
        function = (
            match_factories.create_match_manager_from_args
            if active["mode"] == "wrapper"
            else match_factories.create_match_manager_from_resolved_args
        )
        result, active["boundary"] = timed(lambda: function(*args, **kwargs))
        return result

    def make_parser() -> parsley.Parsley[one_match.MatchScriptArgs]:
        return create_parsley(
            one_match.MatchScriptArgs,
            should_parse_command_line_arguments=False,
            package_name=get_package_root_path("chipiron"),
            logger=chipiron_logger,
            verbosity=logging.WARNING,
        )

    def run(
        mode: str, parser: parsley.Parsley[one_match.MatchScriptArgs]
    ) -> dict[str, Any]:
        nonlocal active, expected, previous_ids
        active = {"mode": mode}
        base = Script(parser, extra_args=extra, config_file_name=config)
        _, whole = timed(lambda: one_match.OneMatchScript(base))
        assert isinstance(base.args, one_match.MatchScriptArgs)
        args = base.args
        assert isinstance(args.match_args.match_setting, MatchSettingsArgs)
        parsed_parts = {
            "args_player_one": args.match_args.player_one,
            "args_player_two": args.match_args.player_two,
            "args_match": args.match_args.match_setting,
            "args_game": args.match_args.match_setting.game_args,
        }
        assembled = active["assembled"]
        identities = {
            name: value is assembled[name] for name, value in parsed_parts.items()
        }
        assert (
            all(identities.values())
            if mode == "resolved"
            else not any(identities.values())
        )
        assert _snapshot(parsed_parts) == _snapshot({
            name: assembled[name] for name in parsed_parts
        })
        actual = _snapshot(args)
        if expected is None:
            expected = actual
        assert actual == expected
        current_ids = _dataclass_ids(args)
        assert current_ids.isdisjoint(previous_ids)
        previous_ids.update(current_ids)
        retained.append(args)  # Keep objects alive so identity checks cannot reuse IDs.
        return {
            "initiate": active["initiate"],
            "boundary": active["boundary"],
            "initiate_to_assembly_ms": active["initiate_to_assembly_ms"],
            "one_match_total": whole,
            "assembled_objects_are_parser_objects": identities,
        }

    with (
        TemporaryDirectory(prefix="chipiron-config-benchmark-") as temporary,
        patch.object(Script, "base_experiment_output_folder", temporary),
        patch.object(Script, "initiate", initiate),
        patch.object(RolloutExpansionConfig, "__post_init__", counted_hook),
        patch.object(match_factories, "create_match_manager", assemble),
        patch.object(one_match, "create_match_manager_from_resolved_args", boundary),
        patch("dataclasses.make_dataclass", counted_make),
        patch("parsley.alternative_dataclasses.make_dataclass", counted_make),
        patch("parsley.utils.make_dataclass", counted_make),
    ):
        parser, cold_setup = timed(make_parser)
        cold = run("wrapper", parser)
        setup_samples = []
        samples: dict[str, list[dict[str, Any]]] = {"wrapper": [], "resolved": []}
        for index in range(repetitions):
            _, setup = timed(make_parser)
            setup_samples.append(setup)
            order = (
                ("resolved", "wrapper") if index % 2 == 0 else ("wrapper", "resolved")
            )
            for mode in order:
                samples[mode].append(run(mode, parser))

    return {
        "repetitions": repetitions,
        "cold_first_boundary": "wrapper",
        "cold_setup": cold_setup,
        "cold_one_match": cold,
        "setup_samples": setup_samples,
        "median_setup_ms": statistics.median(
            item["milliseconds"] for item in setup_samples
        ),
        "samples": samples,
        "medians_ms": {
            mode: {
                "initiate": statistics.median(
                    item["initiate"]["milliseconds"] for item in rows
                ),
                "boundary": statistics.median(
                    item["boundary"]["milliseconds"] for item in rows
                ),
                "initiate_to_assembly": statistics.median(
                    item["initiate_to_assembly_ms"] for item in rows
                ),
                "one_match_total": statistics.median(
                    item["one_match_total"]["milliseconds"] for item in rows
                ),
            }
            for mode, rows in samples.items()
        },
        "counters_total": counters,
        "all_typed_values_equal": True,
        "nested_defaults_isolated": True,
        "configuration": expected,
        "configuration_sha256": hashlib.sha256(
            json.dumps(expected, sort_keys=True).encode()
        ).hexdigest(),
        "normalization": "Only base_script_args.experiment_output_folder becomes $BENCHMARK_OUTPUT.",
    }


def main() -> None:
    """Print repeatable measurements with exact imported paths, without installs."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repetitions", type=int, default=7)
    args = parser.parse_args()
    if args.repetitions < 1:
        parser.error("--repetitions must be positive")
    logging.disable(logging.CRITICAL)
    result = measure(args.repetitions)
    result["environment"] = {
        "python": sys.version,
        "executable": sys.executable,
        "script": str(Path(__file__).resolve()),
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "imports": {
            "parsley": parsley.__file__,
            "chipiron": chipiron.__file__,
            "anemone": anemone.__file__,
        },
        "distribution_versions": {
            name: importlib.metadata.version(name)
            for name in ("parsley-coco", "chipiron", "algorhino-anemone")
        },
    }
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
