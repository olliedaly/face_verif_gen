"""InsightFace's public MobileFaceNet scored on val by evaluate.py, as this project's models are.

It was trained on WebFace600K, photos of about 600,000 people; this project's models were trained
on 9,072. Its UI tightness and UI share (cluster.py) show whether it also puts unreadable photos of
different people close together. The model is in the buffalo_s pack the face detector comes from,
and is for non-commercial research only.

Writes what evaluate.py writes: embeddings_val.pt and results_val.json.

  uv run python -m face_verif_gen.public_model out_dir=outputs/public_model/eval-val
"""

from pathlib import Path

import hydra
import onnx
from omegaconf import DictConfig

from face_verif_gen import evaluate
from face_verif_gen.onnx_model import INPUT, OUTPUT, set_run_info
from face_verif_gen.pipeline import from_pack

MEMBER = "w600k_mbf.onnx"
SHA256 = "9cc6e4a75f0e2bf0b1aed94578f144d15175f357bdc05e815e5c4a02b319eb4f"
RUN = {"model": "mobilefacenet", "head": "insightface", "seed": None, "precision": "fp32"}


def rename(model: onnx.ModelProto) -> onnx.ModelProto:
    """The model with its input and output named as OnnxModel expects, for batches of any size."""
    graph = model.graph
    names = {graph.input[0].name: INPUT, graph.output[0].name: OUTPUT}
    for node in graph.node:
        node.input[:] = [names.get(name, name) for name in node.input]
        node.output[:] = [names.get(name, name) for name in node.output]
    for value in (graph.input[0], graph.output[0]):
        value.name = names[value.name]
        value.type.tensor_type.shape.dim[0].dim_param = "batch"
    del graph.value_info[:]  # shapes recorded for a batch of one
    return model


def prepare(pc: DictConfig) -> Path:
    """The model's file as OnnxModel reads it, made from the released one, which is downloaded the
    first time."""
    released = from_pack(pc, MEMBER, SHA256)
    renamed = released.with_stem(released.stem + "_renamed")
    onnx.save(rename(onnx.load(str(released))), str(renamed))
    set_run_info(renamed, RUN)
    return renamed


@hydra.main(version_base="1.3", config_path="../../configs", config_name="config")
def main(cfg: DictConfig) -> None:
    cfg.eval.weights = str(prepare(cfg.pipeline))
    evaluate.run(cfg)


if __name__ == "__main__":
    main()
