"""A model exported to ONNX, run by ONNX Runtime on the CPU in place of the PyTorch model.

edge.py writes these files. Each carries in its metadata the training run it came from and its
number format, so evaluate.py labels its results as it labels a checkpoint's.
"""

import json
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch

INPUT = "image"  # (B, 3, 112, 112) float32 in [-1, 1], as model.preprocess gives
OUTPUT = "embedding"  # (B, D) float32, not normalised


def run_info(path: str | Path) -> dict:
    """The run an ONNX file was exported from, and its number format: {"model", "head", "seed",
    "precision"}."""
    model = onnx.load(str(path), load_external_data=False)
    props = {p.key: p.value for p in model.metadata_props}
    if "run" not in props:
        raise ValueError(f"{path} has no run in its metadata: export it with edge.py")
    return json.loads(props["run"])


def set_run_info(path: str | Path, info: dict) -> None:
    model = onnx.load(str(path))
    onnx.helper.set_model_props(model, {"run": json.dumps(info)})
    onnx.save(model, str(path))


class OnnxModel(torch.nn.Module):
    """An ONNX file called like the PyTorch model it was exported from: (B, 3, 112, 112) images
    in [-1, 1] -> (B, D) embeddings, returned on the images' device.

    threads: the CPU threads one call uses; 0 lets ONNX Runtime choose, one per physical core.
    chunk: the most photos run at once. ONNX Runtime keeps a memory pool sized for the largest
    batch it has run, rounded up to a power of two: about 8 GB for 256 photos in int8.
    """

    def __init__(self, path: str | Path, threads: int = 0, chunk: int = 32):
        super().__init__()
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        options.inter_op_num_threads = 1  # the graph is one chain of layers
        self.session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
        self.chunk = chunk

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        images = x.detach().float().cpu().numpy()
        out = [
            self.session.run([OUTPUT], {INPUT: images[start : start + self.chunk]})[0]
            for start in range(0, len(images), self.chunk)
        ]
        return torch.from_numpy(np.concatenate(out)).to(x.device)
