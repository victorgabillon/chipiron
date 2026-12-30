"""Discover Bootstrap consumer extension points without loading optional runtimes."""

import ast
import hashlib
import json
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from pathlib import Path

PATTERNS = (
    "src/chipiron/environments/morpion/bootstrap/**/*activation*.py",
    "src/chipiron/environments/morpion/bootstrap/**/*recovery*.py",
    "src/chipiron/environments/morpion/bootstrap/**/*worker*.py",
    "src/chipiron/bootstrap/**/*.py",
    "src/chipiron/environments/*/bootstrap/__init__.py",
    "src/chipiron/environments/integer_reduction/bootstrap/*.py",
    "src/chipiron/environments/nim/bootstrap/*.py",
    "src/chipiron/environments/morpion/bootstrap/backend_selection.py",
    "src/chipiron/environments/morpion/bootstrap/config.py",
    "src/chipiron/environments/morpion/bootstrap/evaluator_config.py",
    "src/chipiron/environments/morpion/bootstrap/runtime/*.py",
    "src/chipiron/environments/morpion/bootstrap/prediction_origin_tracking.py",
    "src/chipiron/environments/morpion/bootstrap/prediction_ema.py",
    "src/chipiron/environments/morpion/bootstrap/compact_dataset.py",
    "src/chipiron/environments/morpion/bootstrap/live_inputs.py",
    "src/chipiron/environments/morpion/bootstrap/live_growth.py",
    "src/chipiron/environments/morpion/bootstrap/promotion.py",
    "src/chipiron/environments/morpion/bootstrap/reevaluation_transaction.py",
    "src/chipiron/environments/morpion/bootstrap/sharded_training_v2.py",
    "src/chipiron/environments/morpion/players/evaluators/neural_networks/model.py",
    "src/chipiron/environments/morpion/players/evaluators/neural_networks/feature_schema.py",
    "src/chipiron/environments/morpion/players/evaluators/neural_networks/entity_tokens.py",
    "src/chipiron/environments/morpion/players/evaluators/neural_networks/entity_relations.py",
)


def python_surface(source: str) -> list[str]:
    """Describe public definitions, members, aliases and explicit export mutations."""
    result: list[str] = []

    def visit(statements: list[ast.stmt], prefix: str = "") -> None:
        for node in statements:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                if node.name.startswith("_") and not (
                    node.name.startswith("__") and node.name.endswith("__")
                ):
                    continue
                if isinstance(node, ast.ClassDef):
                    result.append(
                        prefix
                        + ast.dump(
                            ast.ClassDef(
                                name=node.name,
                                bases=node.bases,
                                keywords=node.keywords,
                                body=[],
                                decorator_list=node.decorator_list,
                                type_params=node.type_params,
                            )
                        )
                    )
                    visit(node.body, prefix + node.name + ".")
                else:
                    node.body = []
                    result.append(prefix + ast.dump(node))
            elif isinstance(node, (ast.Import, ast.ImportFrom)):
                result.append(prefix + ast.dump(node))
            elif isinstance(node, (ast.Assign, ast.AnnAssign, ast.TypeAlias)):
                targets = (
                    node.targets
                    if isinstance(node, ast.Assign)
                    else [node.target if isinstance(node, ast.AnnAssign) else node.name]
                )
                if any(
                    isinstance(target, ast.Name)
                    and (
                        not target.id.startswith("_")
                        or target.id in {"__all__", "_FEATURE_SUBSET_REGISTRY"}
                    )
                    for target in targets
                ):
                    result.append(prefix + ast.dump(node))
            elif (
                isinstance(node, ast.Expr)
                and isinstance(node.value, ast.Call)
                and any(
                    isinstance(item, ast.Name) and item.id == "__all__"
                    for item in ast.walk(node)
                )
            ):
                result.append(prefix + ast.dump(node))
            elif isinstance(node, (ast.If, ast.Try)):
                visit(node.body, prefix)
                visit(node.orelse, prefix)
                if isinstance(node, ast.Try):
                    for handler in node.handlers:
                        visit(handler.body, prefix)
                    visit(node.finalbody, prefix)

    tree = ast.parse(source)
    # Factory branches are real extension points even when their function signature
    # stays unchanged. Capture tags before visit strips implementation bodies.
    for node in ast.walk(tree):
        if isinstance(node, ast.Compare) and any(
            (
                isinstance(item, ast.Attribute)
                and item.attr
                in {
                    "model_kind",
                    "backend",
                    "action_selector_kind",
                    "runtime_checkpoint_format",
                }
            )
            or (isinstance(item, ast.Name) and "model_kind" in item.id)
            for item in ast.walk(node)
        ):
            result.append("dispatch:" + ast.dump(node))  # noqa: PERF401 - retain the named dispatch predicate
    visit(tree.body)
    return sorted(result)


def discover(root: Path) -> dict[str, str]:
    """Require a support decision for new modules and changed public contracts."""
    paths = sorted({path for pattern in PATTERNS for path in root.glob(pattern)})
    return {
        path.relative_to(root).as_posix(): hashlib.sha256(
            json.dumps(python_surface(path.read_text())).encode()
        ).hexdigest()
        for path in paths
    }
