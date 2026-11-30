"""DINOv2Face: i_use_arc_btw's model, ported. Matching the old code exactly was checked once by
hand, as CI has no copy of it: the same random weights and photos, each fed the way its own code
prepares them, gave embeddings at most 2.4e-7 apart."""

import pytest
import torch

from face_verif_gen.model import IMAGENET_MEAN, IMAGENET_STD, DINOv2Face, imagenet_scale, preprocess


def test_imagenet_scale_matches_the_pretraining_statistics():
    images = torch.randint(0, 256, (4, 3, 8, 8), dtype=torch.uint8)
    mean = torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(1, 3, 1, 1)
    expected = (images.float() / 255 - mean) / std
    assert torch.allclose(imagenet_scale(preprocess(images)), expected, atol=1e-6)


@pytest.fixture(scope="module")
def model():
    torch.manual_seed(0)
    return DINOv2Face().eval()


def test_output_shape(model):
    with torch.no_grad():
        out = model(preprocess(torch.randint(0, 256, (2, 3, 112, 112), dtype=torch.uint8)))
    assert out.shape == (2, DINOv2Face.embedding_dim)


def test_state_dict_is_the_old_embedders(model):
    # i_use_arc_btw's FaceEmbedder: a timm backbone and a Linear + BatchNorm neck, nothing else.
    keys = model.state_dict()
    assert {key.split(".")[0] for key in keys} == {"backbone", "neck"}
    assert keys["neck.0.weight"].shape == (384, 384)
    assert keys["backbone.pos_embed"].shape == (1, 1 + 8 * 8, 384)  # class token and 8 x 8 patches
