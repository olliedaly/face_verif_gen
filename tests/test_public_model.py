"""public_model.py's renaming, on a small ONNX graph with InsightFace's input and output names."""

import onnx
import torch
from onnx import TensorProto, helper

from face_verif_gen.onnx_model import OnnxModel, run_info, set_run_info
from face_verif_gen.public_model import RUN, rename


def test_renamed_model_runs_in_onnx_model_at_any_batch_size(tmp_path):
    # As InsightFace's file: input.1 with a free batch size, 516 recorded for a batch of one.
    nodes = [
        helper.make_node("Neg", ["input.1"], ["inside"]),
        helper.make_node("Flatten", ["inside"], ["516"]),
    ]
    given = helper.make_tensor_value_info("input.1", TensorProto.FLOAT, ["None", 3, 2, 2])
    returned = helper.make_tensor_value_info("516", TensorProto.FLOAT, [1, 12])
    inside = helper.make_tensor_value_info("inside", TensorProto.FLOAT, [1, 3, 2, 2])
    graph = helper.make_graph(nodes, "small", [given], [returned], value_info=[inside])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=8)
    path = tmp_path / "small.onnx"
    onnx.save(rename(model), str(path))
    set_run_info(path, RUN)
    x = torch.randn(5, 3, 2, 2)
    torch.testing.assert_close(OnnxModel(path)(x), -x.flatten(1))
    assert run_info(path) == RUN
    dims = onnx.load(str(path)).graph.output[0].type.tensor_type.shape.dim
    assert (dims[0].dim_param, dims[1].dim_value) == ("batch", 12)
