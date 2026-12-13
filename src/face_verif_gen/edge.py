"""A trained model in the form a small device runs: exported to ONNX, quantised to 8-bit integers,
and timed on the CPU.

Writes to out_dir:
  fp32.onnx: the model as trained, in ONNX, checked against PyTorch on training photos;
  int8.onnx: the same model with its weights and the inputs and outputs of each operation stored
    as 8-bit integers (static post-training quantisation), except the operations named in
    cfg.edge.keep_fp32, which stay fp32, and the inputs the operations in cfg.edge.int16_inputs
    read, stored as 16-bit integers;
  ranges.json: each tensor's int8 range, set from the values it takes on
    cfg.edge.calibration_photos training photos;
  edge.json: each file's size, and its time to embed one photo on this CPU.
Either file is then evaluated as a checkpoint is: eval.weights=<out_dir>/int8.onnx.

  uv run python -m face_verif_gen.edge eval.weights=<run>/model.pt out_dir=<run>/edge
"""

import json
import platform
import tempfile
import time
from collections.abc import Sequence
from pathlib import Path

import hydra
import numpy as np
import onnx
import onnxruntime as ort
import torch
from omegaconf import DictConfig, OmegaConf
from onnxruntime.quantization import (
    CalibrationDataReader,
    CalibrationMethod,
    QuantFormat,
    QuantType,
    quantize_static,
)
from onnxruntime.quantization.shape_inference import quant_pre_process

from face_verif_gen import evaluate
from face_verif_gen.data import FaceDataset
from face_verif_gen.model import preprocess
from face_verif_gen.onnx_model import INPUT, OUTPUT, OnnxModel, run_info, set_run_info

IMAGE_SHAPE = (3, 112, 112)


def export(model: torch.nn.Module, path: Path, info: dict) -> None:
    """model, in eval mode, as one ONNX file taking any batch size, with info in its metadata."""
    example = torch.zeros(2, *IMAGE_SHAPE)
    torch.onnx.export(
        model,
        (example,),
        str(path),
        input_names=[INPUT],
        output_names=[OUTPUT],
        dynamic_shapes={"x": {0: torch.export.Dim("batch")}},
        dynamo=True,
        external_data=False,  # under protobuf's 2 GB limit, so weights stay in the one file
    )
    set_run_info(path, info)


def photos(dataset: FaceDataset, indices: np.ndarray) -> torch.Tensor:
    """dataset[indices] as the model's float input, (N, 3, 112, 112) in [-1, 1]."""
    return preprocess(torch.stack([dataset[int(i)][0] for i in indices]))


@torch.inference_mode()
def max_difference(
    model: torch.nn.Module, onnx_path: Path, images: torch.Tensor, batch_size: int = 32
) -> float:
    """The largest difference between any number of the PyTorch and ONNX embeddings of images."""
    onnx_model = OnnxModel(onnx_path)
    return max(float((model(x) - onnx_model(x)).abs().max()) for x in images.split(batch_size))


def cpu_name() -> str:
    for line in Path("/proc/cpuinfo").read_text().splitlines():
        if line.startswith("model name"):
            return line.split(":", 1)[1].strip()
    return platform.processor()


class CalibrationPhotos(CalibrationDataReader):
    """Training photos, in batches, for ONNX Runtime to set each layer's input range from.

    Percentile calibration keeps every calibrated layer output for every photo it has read until
    it builds their histograms: 50 outputs, 35.5 MB a photo for IResNet-18. set_range lets it
    read a few batches at a time and merge their histograms (the CalibStridedMinMax option,
    which despite its name applies to every method).
    """

    def __init__(self, dataset: FaceDataset, indices: np.ndarray, batch_size: int):
        if len(indices) % batch_size:
            raise ValueError(f"{len(indices)} photos don't divide into batches of {batch_size}")
        self.dataset = dataset
        self.batches = np.split(indices, len(indices) // batch_size)
        self.set_range(0, len(self.batches))

    def __len__(self) -> int:
        return len(self.batches)

    def set_range(self, start_index: int, end_index: int) -> None:
        self.next_batches = iter(self.batches[start_index:end_index])

    def get_next(self) -> dict[str, np.ndarray] | None:
        batch = next(self.next_batches, None)
        return None if batch is None else {INPUT: photos(self.dataset, batch).numpy()}


def layers(model: onnx.ModelProto) -> dict[str, str]:
    """Every operation in model, named by where it sits, mapped to its node's name. An operation
    with weights is named by its weights (body.2.conv1, output.3); any other by its block and type
    (body.2.add, stem.prelu)."""
    initializers = {i.name for i in model.graph.initializer}
    names, block = {}, "input"
    for node in model.graph.node:
        weights = [i for i in node.input[1:] if i in initializers and i.endswith(".weight")]
        if weights:
            name = weights[0].removesuffix(".weight")
            parts = name.split(".")
            block = ".".join(parts[:2]) if parts[0] == "body" else parts[0]
        else:
            name = f"{block}.{node.op_type.lower()}"
        if name in names:
            raise ValueError(f"two operations would both be named {name}")
        names[name] = node.name
    return names


def prepare(fp32: Path, prepared: Path) -> None:
    """fp32 as the quantiser takes it: every tensor's shape inferred, the graph simplified."""
    quant_pre_process(str(fp32), str(prepared))


def quantise(
    prepared: Path,
    int8: Path,
    ec: DictConfig,
    ranges: Path,
    reader: CalibrationPhotos | None = None,
    keep_fp32: Sequence[str] = (),
    only: Sequence[str] | None = None,
    int16_inputs: Sequence[str] = (),
) -> None:
    """prepare's output as int8 in QDQ form: each quantised operation's inputs and outputs pass
    through a QuantizeLinear and a DequantizeLinear, which ONNX Runtime fuses into integer kernels
    where it has them. Its metadata is fp32's, with precision int8.

    ranges: a JSON file of each tensor's range. If it doesn't exist, the ranges are set from
    reader's photos and saved there first.
    keep_fp32: operations, named as layers() names them, left in fp32.
    only: if given, the only operations quantised.
    int16_inputs: operations that read their input as 16-bit integers: 65,536 levels over the
      same range instead of 256, so steps 256 times finer. The input is stored in 16 bits, and
      any other operation reading it gets an 8-bit copy, so only the named ones change. ONNX has
      no 16-bit QuantizeLinear before opset 21, so ONNX Runtime then raises the whole model to
      opset 21.
    """
    if not ranges.exists():
        if reader is None:
            raise ValueError(f"{ranges} doesn't exist, and there are no photos to calibrate on")
        if len(reader) % ec.calibration_stride:
            raise ValueError(
                f"{len(reader)} batches don't divide into strides of {ec.calibration_stride}"
            )
    model = onnx.load(str(prepared), load_external_data=False)
    names = layers(model)
    unknown = (set(keep_fp32) | set(only or ()) | set(int16_inputs)) - set(names)
    if unknown:
        raise ValueError(f"no operations named {sorted(unknown)}")
    overrides = sixteen_bit_inputs(model, [names[n] for n in int16_inputs])
    quantize_static(
        str(prepared),
        str(int8),
        reader,
        quant_format=QuantFormat.QDQ,
        per_channel=ec.per_channel,
        activation_type=QuantType.QInt8,
        weight_type=QuantType.QInt8,
        calibrate_method=CalibrationMethod[ec.method],
        nodes_to_quantize=None if only is None else [names[n] for n in only],
        nodes_to_exclude=[names[n] for n in keep_fp32],
        calibration_cache_path=str(ranges),
        extra_options={
            # ONNX Runtime looks for a BatchNorm's channels on axis 1 of its 1-D scale,
            # finds none, and gives all channels' scales one step size; they're on axis 0.
            "QDQOpTypePerChannelSupportToAxis": {"BatchNormalization": 0},
            "CalibStridedMinMax": ec.calibration_stride,
            "TensorQuantOverrides": overrides,
        },
    )
    info = {**run_info(prepared), "precision": "int8"}
    if keep_fp32:
        info["fp32 layers"] = list(keep_fp32)
    if int16_inputs:
        info["int16 inputs"] = list(int16_inputs)
    set_run_info(int8, info)


def sixteen_bit_inputs(model: onnx.ModelProto, nodes: Sequence[str]) -> dict[str, list[dict]]:
    """ONNX Runtime's TensorQuantOverrides storing the first input of each of nodes (node names)
    in 16 bits, converted to 8 bits for every other node that reads it."""
    readers: dict[str, set[str]] = {}
    for node in model.graph.node:
        for tensor in node.input:
            readers.setdefault(tensor, set()).add(node.name)
    by_tensor: dict[str, set[str]] = {}
    for node in model.graph.node:
        if node.name in nodes:
            by_tensor.setdefault(node.input[0], set()).add(node.name)
    overrides = {}
    for tensor, wide in by_tensor.items():
        override = {"quant_type": QuantType.QInt16}
        narrow = readers[tensor] - wide
        if narrow:
            override["convert"] = {"quant_type": QuantType.QInt8, "recv_nodes": narrow}
        overrides[tensor] = [override]
    return overrides


def latency(path: Path, threads: int, runs: int, warmup: int) -> dict:
    """Milliseconds to embed one photo, batch size 1, as a device verifying one face at a time:
    the median and 90th percentile of runs calls, after warmup calls."""
    session = OnnxModel(path, threads).session
    image = {INPUT: np.random.default_rng(0).uniform(-1, 1, (1, *IMAGE_SHAPE)).astype(np.float32)}
    for _ in range(warmup):
        session.run(None, image)
    times = []
    for _ in range(runs):
        start = time.perf_counter()
        session.run(None, image)
        times.append(time.perf_counter() - start)
    median, p90 = np.quantile(np.array(times) * 1000, [0.5, 0.9])
    return {"median ms": float(median), "90th percentile ms": float(p90)}


def calibration_split(n_train: int, ec: DictConfig) -> tuple[np.ndarray, np.ndarray]:
    """Indices of the training photos ranges are set from, and of the different ones fp32.onnx is
    checked on."""
    rng = np.random.default_rng(ec.calibration_seed)
    chosen = rng.choice(n_train, ec.calibration_photos + ec.check_photos, replace=False)
    return chosen[: ec.calibration_photos], chosen[ec.calibration_photos :]


def run(cfg: DictConfig) -> dict:
    ec = cfg.edge
    out = Path(cfg.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    model = evaluate.load_model(cfg).eval()
    info = evaluate.trained_with(cfg)
    files = {"fp32": out / "fp32.onnx", "int8": out / "int8.onnx"}

    train = evaluate.dataset(cfg, "train")
    calibration, check = calibration_split(len(train), ec)

    export(model, files["fp32"], {**info, "precision": "fp32"})
    difference = max_difference(model, files["fp32"], photos(train, check))
    if difference > ec.max_export_difference:
        raise SystemExit(f"fp32.onnx differs from PyTorch by up to {difference:.2e}")
    ranges = out / "ranges.json"
    ranges.unlink(missing_ok=True)  # set again from this export, never from an earlier one
    reader = CalibrationPhotos(train, calibration, ec.batch)
    with tempfile.TemporaryDirectory() as tmp:
        prepared = Path(tmp) / "prepared.onnx"
        prepare(files["fp32"], prepared)
        quantise(
            prepared, files["int8"], ec, ranges, reader, ec.keep_fp32, int16_inputs=ec.int16_inputs
        )

    results = {
        "run": info,
        "settings": OmegaConf.to_container(ec),
        "fp32 export max difference": difference,
        "cpu": cpu_name(),
        "onnxruntime": ort.__version__,
    }
    for name, path in files.items():
        if run_info(path)["precision"] != name:
            raise SystemExit(f"{path}'s metadata doesn't say {name}")
        results[name] = {
            "size MB": path.stat().st_size / 1e6,
            "latency": {
                f"{t} threads": latency(path, t, ec.latency_runs, ec.latency_warmup)
                for t in ec.threads
            },
        }
    (out / "edge.json").write_text(json.dumps(results, indent=1))
    print(table(results))
    return results


def table(results: dict) -> str:
    """Each file's size and latency as Markdown."""
    threads = list(results["fp32"]["latency"])
    lines = [
        "| | Size | " + " | ".join(f"Latency, {t}" for t in threads) + " |",
        "|---" * (len(threads) + 2) + "|",
    ]
    for name in ("fp32", "int8"):
        r = results[name]
        cells = [f"{r['latency'][t]['median ms']:.1f} ms" for t in threads]
        lines.append(f"| {name} | {r['size MB']:.1f} MB | " + " | ".join(cells) + " |")
    difference = results["fp32 export max difference"]
    lines.append(f"\nfp32.onnx differs from PyTorch by up to {difference:.1e}")
    return "\n".join(lines)


@hydra.main(version_base="1.3", config_path="../../configs", config_name="config")
def main(cfg: DictConfig) -> None:
    run(cfg)


if __name__ == "__main__":
    main()
