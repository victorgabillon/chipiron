"""Tests for generic bundle-based NN runtime helpers."""

import sys
import types
from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING

import pytest

pytest.importorskip("dacite")

from chipiron.models.model_bundle import ResolvedModelBundle
from chipiron.players.boardevaluators.neural_networks import model_bundle_runtime

if TYPE_CHECKING:
    from pathlib import Path


@dataclass(frozen=True, slots=True)
class _FakeArchitectureArgs:
    """Small dataclass used to test generic architecture loading."""

    width: int


def test_native_bundle_factory_preserves_inference_and_training(tmp_path: Path) -> None:
    """Use the real public Coral factory and safe weights through Chipiron's caller."""
    import torch
    import yaml
    from coral.board_evaluation import PointOfView
    from coral.neural_networks.models.multi_layer_perceptron import (
        MultiLayerPerceptron,
        MultiLayerPerceptronArgs,
    )
    from coral.neural_networks.neural_net_architecture_args import (
        NeuralNetArchitectureArgs,
    )
    from coral.neural_networks.nn_model_type import ActivationFunctionType, NNModelType
    from coral.neural_networks.output_converters.model_output_type import (
        ModelOutputType,
    )
    from valanga import Color

    from chipiron.utils.dataclass import custom_asdict_factory

    args = MultiLayerPerceptronArgs(
        type=NNModelType.MULTI_LAYER_PERCEPTRON,
        number_neurons_per_layer=[5, 1],
        list_of_activation_functions=[ActivationFunctionType.TANGENT_HYPERBOLIC],
    )
    architecture = NeuralNetArchitectureArgs(
        args, ModelOutputType(point_of_view=PointOfView.WHITE)
    )
    weights, configuration = tmp_path / "param.pt", tmp_path / "architecture.yaml"
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(216)
        original = MultiLayerPerceptron(args)
        torch.save(original.state_dict(), weights)
        configuration.write_text(
            yaml.safe_dump(asdict(architecture, dict_factory=custom_asdict_factory))
        )
        bundle = ResolvedModelBundle(
            str(tmp_path),
            str(weights),
            str(configuration),
            str(tmp_path / "unused.yaml"),
        )
        inputs = torch.ones(5, requires_grad=True)
        evaluator = (
            model_bundle_runtime.create_nn_state_eval_from_model_bundle_and_converter(
                bundle, lambda state: inputs
            )
        )
        position = types.SimpleNamespace(turn=Color.WHITE)
        with torch.no_grad():
            expected = original(inputs).item()
        assert evaluator.evaluate(position).score == expected
        assert not evaluator.net.training
        assert torch.is_grad_enabled() and inputs.grad is None
        for actual, saved in zip(
            evaluator.net.parameters(), original.parameters(), strict=True
        ):
            torch.testing.assert_close(actual, saved, rtol=0, atol=0)
        evaluator.net.train()
        evaluator.net(inputs).sum().backward()
        assert inputs.grad is not None
        assert all(
            parameter.grad is not None for parameter in evaluator.net.parameters()
        )


def test_load_nn_architecture_args_from_file() -> None:
    """Architecture loading should parse YAML into the runtime dataclass."""
    calls: dict[str, object] = {}
    coral_module = types.ModuleType("coral")
    coral_neural_networks = types.ModuleType("coral.neural_networks")
    coral_architecture = types.ModuleType(
        "coral.neural_networks.neural_net_architecture_args"
    )
    coral_architecture.NeuralNetArchitectureArgs = _FakeArchitectureArgs

    def fake_yaml_fetch_args_in_file(path_file: str) -> dict[str, int]:
        calls["path_file"] = path_file
        return {"width": 7}

    original_fetch = model_bundle_runtime.yaml_fetch_args_in_file
    model_bundle_runtime.yaml_fetch_args_in_file = fake_yaml_fetch_args_in_file
    original_modules = {
        name: sys.modules.get(name)
        for name in (
            "coral",
            "coral.neural_networks",
            "coral.neural_networks.neural_net_architecture_args",
        )
    }
    sys.modules["coral"] = coral_module
    sys.modules["coral.neural_networks"] = coral_neural_networks
    sys.modules["coral.neural_networks.neural_net_architecture_args"] = (
        coral_architecture
    )
    try:
        architecture_args = model_bundle_runtime.load_nn_architecture_args_from_file(
            "/tmp/model-bundle/architecture.yaml"
        )
    finally:
        model_bundle_runtime.yaml_fetch_args_in_file = original_fetch
        for name, module in original_modules.items():
            if module is None:
                del sys.modules[name]
            else:
                sys.modules[name] = module

    assert architecture_args == _FakeArchitectureArgs(width=7)
    assert calls == {"path_file": "/tmp/model-bundle/architecture.yaml"}


def test_load_nn_architecture_args_from_bundle() -> None:
    """Bundle architecture loading should delegate through the bundle path."""
    bundle = ResolvedModelBundle(
        bundle_root="/tmp/model-bundle",
        weights_file_path="/tmp/model-bundle/weights.pt",
        architecture_file_path="/tmp/model-bundle/architecture.yaml",
        chipiron_nn_file_path="/tmp/model-bundle/chipiron_nn.yaml",
    )
    original_loader = model_bundle_runtime.load_nn_architecture_args_from_file
    calls: dict[str, object] = {}

    def fake_load_nn_architecture_args_from_file(path: str) -> object:
        calls["path"] = path
        return object()

    model_bundle_runtime.load_nn_architecture_args_from_file = (
        fake_load_nn_architecture_args_from_file
    )
    try:
        _ = model_bundle_runtime.load_nn_architecture_args_from_bundle(bundle)
    finally:
        model_bundle_runtime.load_nn_architecture_args_from_file = original_loader

    assert calls == {"path": "/tmp/model-bundle/architecture.yaml"}


def test_create_nn_state_eval_from_model_bundle_and_converter_uses_local_paths() -> (
    None
):
    """Generic runtime should pass resolved local paths and converter to coral."""
    bundle = ResolvedModelBundle(
        bundle_root="/tmp/model-bundle",
        weights_file_path="/tmp/model-bundle/weights.pt",
        architecture_file_path="/tmp/model-bundle/architecture.yaml",
        chipiron_nn_file_path="/tmp/model-bundle/chipiron_nn.yaml",
    )
    architecture_args = object()
    content_to_input = object()
    evaluator = object()
    calls: dict[str, object] = {}
    coral_module = types.ModuleType("coral")
    coral_neural_networks = types.ModuleType("coral.neural_networks")
    coral_factory = types.ModuleType("coral.neural_networks.factory")

    original_bundle_loader = model_bundle_runtime.load_nn_architecture_args_from_bundle
    original_modules = {
        name: sys.modules.get(name)
        for name in (
            "coral",
            "coral.neural_networks",
            "coral.neural_networks.factory",
        )
    }

    def fake_load_nn_architecture_args_from_bundle(
        bundle_arg: ResolvedModelBundle,
    ) -> object:
        assert bundle_arg == bundle
        return architecture_args

    def fake_create_nn_state_eval_from_existing_model(
        *,
        model_weights_file_name: str,
        nn_architecture_args: object,
        content_to_input_convert: object,
    ) -> object:
        calls["model_weights_file_name"] = model_weights_file_name
        calls["nn_architecture_args"] = nn_architecture_args
        calls["content_to_input_convert"] = content_to_input_convert
        return evaluator

    coral_factory.create_nn_state_eval_from_nn_parameters_file_and_existing_model = (
        fake_create_nn_state_eval_from_existing_model
    )

    model_bundle_runtime.load_nn_architecture_args_from_bundle = (
        fake_load_nn_architecture_args_from_bundle
    )
    sys.modules["coral"] = coral_module
    sys.modules["coral.neural_networks"] = coral_neural_networks
    sys.modules["coral.neural_networks.factory"] = coral_factory
    try:
        built = (
            model_bundle_runtime.create_nn_state_eval_from_model_bundle_and_converter(
                bundle,
                content_to_input,
            )
        )
    finally:
        model_bundle_runtime.load_nn_architecture_args_from_bundle = (
            original_bundle_loader
        )
        for name, module in original_modules.items():
            if module is None:
                del sys.modules[name]
            else:
                sys.modules[name] = module

    assert built is evaluator
    assert calls == {
        "model_weights_file_name": "/tmp/model-bundle/weights.pt",
        "nn_architecture_args": architecture_args,
        "content_to_input_convert": content_to_input,
    }
