"""Exports trained models to ONNX with int8 weights, a quarter of the size and faster on a CPU."""

from __future__ import annotations

import shutil
import warnings
from pathlib import Path

import torch
from torch import Tensor, nn

from .model import Classifier, Retriever, load

KINDS: dict[str, tuple[type[Retriever] | type[Classifier], dict[str, int]]] = {
    "retriever": (Retriever, {}),
    "reranker": (Classifier, {}),
    "sentiment": (Classifier, {"outputs": 3}),
}


class _Probabilities(nn.Module):
    def __init__(self, model: nn.Module) -> None:
        super().__init__()
        self.model = model

    def forward(self, ids: Tensor, mask: Tensor) -> Tensor:
        return torch.softmax(self.model(ids, mask), -1)


def export(name: str, trained: Path, output: Path) -> Path:
    """Writes output/<name>.onnx (float32), output/<name>.int8.onnx and the vocabulary. Returns the int8 file."""
    from onnxruntime.quantization import QuantType, quantize_dynamic
    from onnxruntime.quantization.shape_inference import quant_pre_process

    kind, options = KINDS[name]
    model: nn.Module = load(kind, trained, **options).eval()  # type: ignore[type-var]
    inputs = {"ids": torch.randint(1000, 2000, (3, 17)), "mask": torch.ones(3, 17, dtype=torch.int64)}
    if name == "reranker":
        inputs["types"] = torch.zeros(3, 17, dtype=torch.int64)
    if name == "sentiment":
        model = _Probabilities(model)
    output.mkdir(parents=True, exist_ok=True)
    full, prepared, small = output / f"{name}.onnx", output / f"{name}.prepared.onnx", output / f"{name}.int8.onnx"
    batch, length = torch.export.Dim("batch", min=1), torch.export.Dim("length", min=2, max=512)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        torch.onnx.export(
            model, (), str(full), kwargs=inputs, input_names=list(inputs), output_names=["output"], opset_version=18, dynamo=True,
            dynamic_shapes={k: {0: batch, 1: length} for k in inputs}, external_data=False, verbose=False,
        )  # fmt: skip
    quant_pre_process(str(full), str(prepared), skip_symbolic_shape=True)
    # Without VNNI instructions, x86 processors add pairs of products in 16 bits, which overflows with 8-bit weights.
    # Weights of 7 bits avoid that, and the results are then the same on every machine.
    quantize_dynamic(
        str(prepared), str(small), weight_type=QuantType.QInt8, per_channel=True, reduce_range=True, op_types_to_quantize=["MatMul", "Gather"]
    )
    prepared.unlink()
    if (trained / "vocab.txt").exists():
        shutil.copyfile(trained / "vocab.txt", output / "vocab.txt")
    return small
