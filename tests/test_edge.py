"""The ONNX export matches PyTorch, the int8 file is quantised as intended, and evaluate.py runs
either file in place of a checkpoint."""

import numpy as np
import onnx
import pytest
import torch
from omegaconf import OmegaConf
from onnx import numpy_helper

from face_verif_gen import evaluate
from face_verif_gen.edge import (
    CalibrationPhotos,
    export,
    latency,
    layers,
    max_difference,
    prepare,
    quantise,
)
from face_verif_gen.model import IResNet, preprocess
from face_verif_gen.onnx_model import OnnxModel, run_info

INFO = {"model": "iresnet18", "head": "arcface", "seed": 0}
EDGE = OmegaConf.create({"per_channel": True, "method": "MinMax", "calibration_stride": 2})


class FakePhotos:
    """A dataset of random uint8 photos, label 0, as FaceDataset returns them."""

    def __init__(self, n: int):
        g = torch.Generator().manual_seed(0)
        self.images = torch.randint(0, 256, (n, 3, 112, 112), dtype=torch.uint8, generator=g)

    def __getitem__(self, i: int):
        return self.images[i], 0


@pytest.fixture(scope="module")
def model():
    torch.manual_seed(0)
    model = IResNet().eval()
    # Running statistics a trained model might have, so activations aren't all of one scale.
    for m in model.modules():
        if isinstance(m, torch.nn.BatchNorm2d):
            m.running_var.uniform_(0.5, 2)
            m.weight.data.uniform_(0.05, 2)
    return model


@pytest.fixture(scope="module")
def files(model, tmp_path_factory):
    out = tmp_path_factory.mktemp("edge")
    fp32, int8 = out / "fp32.onnx", out / "int8.onnx"
    export(model, fp32, {**INFO, "precision": "fp32"})
    prepare(fp32, out / "prepared.onnx")
    reader = CalibrationPhotos(FakePhotos(32), np.arange(32), batch_size=8)
    quantise(out / "prepared.onnx", int8, EDGE, out / "ranges.json", reader)
    return fp32, int8


def images(n: int) -> torch.Tensor:
    return preprocess(FakePhotos(n).images)


def test_export_matches_pytorch_at_any_batch_size(model, files):
    """The file takes batches of other sizes than the one exported with, and gives the same
    embeddings as PyTorch."""
    for n in (1, 3):
        assert max_difference(model, files[0], images(n)) < 1e-4


def test_export_is_one_file(files):
    """Weights inside the .onnx, not in a .data file beside it that could be left behind."""
    assert not files[0].with_suffix(".onnx.data").exists()


def test_run_info_round_trip(files):
    assert run_info(files[0]) == {**INFO, "precision": "fp32"}


def test_int8_is_quantised(files):
    """Every Conv and the Linear read int8 weights, and the file is about a quarter the size."""
    graph = onnx.load(str(files[1])).graph
    int8_weights = {
        node.output[0]
        for node in graph.node
        if node.op_type == "DequantizeLinear"
        and any(init.name == node.input[0] for init in graph.initializer)
    }
    for node in graph.node:
        if node.op_type in ("Conv", "Gemm"):
            assert node.input[1] in int8_weights, node.name
    assert files[1].stat().st_size < 0.3 * files[0].stat().st_size


def test_batchnorm_scales_are_per_channel(files):
    """Each BatchNorm's scale has a step size per channel, not one shared by all channels."""
    graph = onnx.load(str(files[1])).graph
    inits = {init.name: numpy_helper.to_array(init) for init in graph.initializer}
    producers = {node.output[0]: node for node in graph.node}
    norms = [node for node in graph.node if node.op_type == "BatchNormalization"]
    assert norms
    for node in norms:
        dequantise = producers[node.input[1]]
        assert dequantise.op_type == "DequantizeLinear"
        channels = len(inits[dequantise.input[0]])
        assert inits[dequantise.input[1]].shape == (channels,), node.name


def test_int8_embeddings_stay_close(model, files):
    """Quantising changes each embedding's direction a little, not entirely."""
    x = images(16)
    with torch.inference_mode():
        cos = torch.nn.functional.cosine_similarity(model(x), OnnxModel(files[1])(x))
    assert cos.min() > 0.9


def test_calibration_batches():
    """Every photo in one batch, in order; set_range reads only the batches asked for."""
    reader = CalibrationPhotos(FakePhotos(12), np.arange(12), batch_size=4)
    assert len(reader) == 3
    batches = [reader.get_next() for _ in range(4)]
    assert batches[3] is None
    seen = np.concatenate([b["image"] for b in batches[:3]])
    assert np.array_equal(seen, preprocess(FakePhotos(12).images).numpy())
    reader.set_range(1, 2)
    assert reader.get_next()["image"].shape == (4, 3, 112, 112)
    assert reader.get_next() is None
    with pytest.raises(ValueError):
        CalibrationPhotos(FakePhotos(12), np.arange(12), batch_size=5)


def test_evaluate_loads_onnx(files):
    """eval.weights may be an .onnx file, labelled by its metadata."""
    cfg = OmegaConf.create({"eval": {"weights": str(files[1])}})
    assert isinstance(evaluate.load_model(cfg), OnnxModel)
    assert evaluate.trained_with(cfg) == {**INFO, "precision": "int8"}


def test_latency(files):
    result = latency(files[1], threads=1, runs=5, warmup=1)
    assert 0 < result["median ms"] <= result["90th percentile ms"]


def test_chunks_give_the_same_embeddings(files):
    """A batch run in chunks gives each photo the embedding it gets in one call."""
    x = images(10)
    whole = OnnxModel(files[0], chunk=10)(x)
    assert torch.allclose(OnnxModel(files[0], chunk=4)(x), whole, atol=1e-5)


def quantised_weights(path) -> set[str]:
    """The weights in an .onnx file stored as integers, by the name they had in fp32. Biases,
    stored as int32, are left out."""
    return {
        init.name.removesuffix("_quantized")
        for init in onnx.load(str(path)).graph.initializer
        if init.name.endswith(".weight_quantized")
    }


def test_layers_names_every_operation(files):
    """IResNet-18's 49 operations, each with a readable name."""
    names = layers(onnx.load(str(files[0])))
    assert len(names) == 20 + 1 + 9 + 9 + 8 + 1 + 1  # Conv, Gemm, BatchNorm, PReLU, Add, ...
    for name in ["stem.0", "body.0.conv1", "body.2.shortcut.0", "body.7.bn1", "output.3"]:
        assert name in names
    assert "body.0.add" in names and "body.0.maxpool" in names and "body.7.add" in names


def test_keep_fp32_and_only(files, tmp_path):
    """Saved ranges are reused without photos; keep_fp32 leaves named operations' weights in
    fp32, and only quantises nothing else. The same ranges give the same file."""
    out = files[0].parent
    again = tmp_path / "again.onnx"
    quantise(out / "prepared.onnx", again, EDGE, out / "ranges.json")
    assert again.read_bytes() == files[1].read_bytes()

    kept = tmp_path / "kept.onnx"
    quantise(out / "prepared.onnx", kept, EDGE, out / "ranges.json", keep_fp32=["output.3"])
    everything = quantised_weights(files[1])
    assert quantised_weights(kept) == everything - {"output.3.weight"}
    assert run_info(kept) == {**INFO, "precision": "int8", "fp32 layers": ["output.3"]}

    alone = tmp_path / "alone.onnx"
    quantise(out / "prepared.onnx", alone, EDGE, out / "ranges.json", only=["body.0.conv1"])
    assert quantised_weights(alone) == {"body.0.conv1.weight"}

    with pytest.raises(ValueError, match="no operations named"):
        quantise(out / "prepared.onnx", alone, EDGE, out / "ranges.json", keep_fp32=["body.9"])


def test_int16_inputs(files, tmp_path):
    """int16_inputs: the named operation reads its input in 16 bits, and the input's other reader
    (the shortcut) an 8-bit copy; naming both gives both 16 bits. Nothing else leaves 8 bits."""
    out = files[0].parent
    names = layers(onnx.load(str(out / "prepared.onnx")))
    int8, int16 = onnx.TensorProto.INT8, onnx.TensorProto.INT16
    for wide in (["body.0.bn1"], ["body.0.bn1", "body.0.maxpool"]):
        path = tmp_path / "int16.onnx"
        quantise(out / "prepared.onnx", path, EDGE, out / "ranges.json", int16_inputs=wide)
        model = onnx.load(str(path))
        types = {i.name: i.data_type for i in model.graph.initializer}
        width = {  # each dequantised tensor: the integer type it was stored as
            n.output[0]: types[n.input[2]]
            for n in model.graph.node
            if n.op_type == "DequantizeLinear"
        }
        nodes = {n.name: n for n in model.graph.node}
        reads = {op: width[nodes[names[op]].input[0]] for op in ("body.0.bn1", "body.0.maxpool")}
        assert reads == {op: int16 if op in wide else int8 for op in reads}
        stored = [types[n.input[2]] for n in model.graph.node if n.op_type == "QuantizeLinear"]
        # 16 bits: the stem output, and with the shortcut reading it, the shortcut's output too
        assert stored.count(int16) == len(wide)
        assert run_info(path) == {**INFO, "precision": "int8", "int16 inputs": wide}


def test_costs_by_hand(files):
    """Multiply-adds for one photo: output height x width x the weights each output reads."""
    from face_verif_gen.edge_sensitivity import costs

    cost = costs(onnx.load(str(files[0].parent / "prepared.onnx")))
    assert cost["stem.0"]["multiply-adds"] == 112 * 112 * 64 * 3 * 3 * 3
    assert cost["body.0.conv1"]["multiply-adds"] == 112 * 112 * 64 * 64 * 3 * 3
    assert cost["body.0.conv2"]["multiply-adds"] == 56 * 56 * 64 * 64 * 3 * 3  # stride 2
    assert cost["output.3"]["multiply-adds"] == 512 * 7 * 7 * 512
    assert cost["body.0.add"] == {"multiply-adds": 0, "weights": 0}
    assert sum(c["multiply-adds"] for c in cost.values()) == pytest.approx(2.6e9, rel=0.05)


def test_sensitivity_photos_are_unused():
    """Not calibration or check photos, and the same every call."""
    from face_verif_gen.edge import calibration_split
    from face_verif_gen.edge_sensitivity import sensitivity_photos

    ec = OmegaConf.create(
        {
            "calibration_seed": 0,
            "calibration_photos": 300,
            "check_photos": 100,
            "sensitivity_seed": 1,
            "sensitivity_photos": 200,
        }
    )
    chosen = sensitivity_photos(1000, ec)
    assert len(np.unique(chosen)) == 200
    assert not np.isin(chosen, np.concatenate(calibration_split(1000, ec))).any()
    assert np.array_equal(chosen, sensitivity_photos(1000, ec))
