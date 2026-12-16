"""What 8-bit rounding does to the stem's output in one run, channel by channel: M8's most
sensitive operation, body.0.bn1, reads it.

All 64 channels are stored with one step s, so a value x becomes s x clamp(round(x / s)).
body.0.bn1 then multiplies channel c by factor[c] = gamma[c] / sqrt(variance[c] + eps), so a
rounding error e in channel c becomes factor[c] x e in its output. Measured on the training photos
edge_sensitivity.py uses, for cfg.edge.runs[0], with the steps of two of its int8 models: every
operation at 8 bits, and body.0.bn1 reading 16 bits, the version the web demo runs.

Writes to out_dir: channel_rounding.json (every number), channel_rounding.png (the worst channel of
one photo in 32, 8 and 16 bits) and channel_factors.png (the worst channel's values against the
8-bit levels, and every channel's spread against its factor).

  uv run python -m face_verif_gen.channel_rounding out_dir=outputs/readme
"""

import json
from pathlib import Path

import hydra
import matplotlib
import numpy as np
import onnx
import torch
from omegaconf import DictConfig
from onnx import numpy_helper
from PIL import Image

from face_verif_gen.edge import photos
from face_verif_gen.edge_sensitivity import sensitivity_photos
from face_verif_gen.evaluate import dataset, load_model
from face_verif_gen.model import preprocess
from face_verif_gen.readme_figures import QUIET, SOFTMAX, STYLE, UNREADABLE, heading

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402  after choosing the backend that needs no display

VERSIONS = {8: "edge", 16: "edge-bn1-int16"}  # the bits the stem's output is stored in


def stored(x: torch.Tensor, step: float, bits: int) -> torch.Tensor:
    """x after being stored as signed integers of this many bits, step apart, with 0 at 0."""
    highest = 2 ** (bits - 1) - 1
    return step * torch.round(x / step).clamp(-highest - 1, highest)


def factors(bn: torch.nn.BatchNorm2d) -> torch.Tensor:
    """What a BatchNorm in eval mode multiplies each channel by."""
    return (bn.weight / torch.sqrt(bn.running_var + bn.eps)).detach()


def stem_step(int8: Path) -> float:
    """The step an int8.onnx stores the stem's output with."""
    graph = onnx.load(str(int8)).graph
    values = {i.name: numpy_helper.to_array(i) for i in graph.initializer}
    stem = next(node for node in graph.node if node.op_type == "PRelu").output[0]
    node = next(n for n in graph.node if n.op_type == "QuantizeLinear" and n.input[0] == stem)
    if values[node.input[2]].item() != 0:
        raise ValueError(f"{int8} doesn't store 0 as 0")
    return values[node.input[1]].item()


def measure(x: torch.Tensor, factor: torch.Tensor, steps: dict[int, float]) -> dict:
    """x: the stem's output (photos, channels, height, width)."""
    result = {"channels": []}
    errors = {}
    for bits, step in steps.items():
        error = (stored(x, step, bits) - x) * factor[None, :, None, None]
        errors[bits] = error.double().pow(2).mean((0, 2, 3))
        result[f"{bits}-bit step"] = step
        result[f"{bits}-bit mean squared error in body.0.bn1's output"] = float(errors[bits].mean())
    share = errors[8] / errors[8].sum()
    for c in range(x.shape[1]):
        values = x[:, c].double()
        result["channels"].append(
            {
                "channel": c,
                "mean": float(values.mean()),
                "standard deviation": float(values.std()),
                "lowest": float(values.min()),
                "highest": float(values.max()),
                "factor": float(factor[c]),
                "share of values stored as 0 in 8 bits": float(
                    (stored(x[:, c], steps[8], 8) == 0).double().mean()
                ),
                "share of the 8-bit squared error": float(share[c]),
            }
        )
    result["worst channel"] = int(share.argmax())
    return result


def draw_maps(
    face: np.ndarray, channel: torch.Tensor, number: int, steps: dict[int, float], out: Path
) -> None:
    """face: the photo (height, width, 3). channel: the worst channel's output for it, and number
    which channel that is."""
    fig, axes = plt.subplots(1, 4, figsize=(10, 3.5))
    heading(fig, f"Channel {number} of the network's first layers, before and after rounding")
    axes[0].imshow(face)
    axes[0].set_title("Input photo")
    axes[0].set_xlabel("112 × 112 pixels")
    maps = {
        "Original values, 32 bits": (channel, f"values {channel.min():.3f} to {channel.max():.3f}"),
        "Rounded to 8 bits": (stored(channel, steps[8], 8), f"levels {steps[8]:.3f} apart"),
        "Rounded to 16 bits": (stored(channel, steps[16], 16), f"levels {steps[16]:.4f} apart"),
    }
    for ax, (title, (values, note)) in zip(axes[1:], maps.items(), strict=True):
        drawn = ax.imshow(values.numpy(), cmap="Blues", vmin=0, vmax=float(channel.max()))
        ax.set_title(title)
        ax.set_xlabel(note + (",\nso every value becomes 0" if (values == 0).all() else ""))
    for ax in axes:
        ax.set_xticks([])
        ax.set_yticks([])
        ax.spines[:].set_visible(True)
    fig.tight_layout(rect=(0, 0, 0.91, 0.92))
    box = axes[-1].get_position()
    bar = fig.colorbar(drawn, cax=fig.add_axes((0.92, box.y0, 0.012, box.height)))
    bar.set_ticks([0, 0.02, 0.04])
    bar.set_label("Value at each pixel")
    bar.outline.set_visible(False)
    fig.savefig(out / "channel_rounding.png")
    plt.close(fig)


def draw_factors(x: torch.Tensor, result: dict, out: Path) -> None:
    worst, step = result["worst channel"], result["8-bit step"]
    fig, (left, right) = plt.subplots(1, 2, figsize=(10, 3.9))
    left.hist(x[:, worst].flatten().numpy(), bins=60, color=SOFTMAX, alpha=0.85)
    top = left.get_ylim()[1] * 1.25
    left.set_ylim(0, top)
    for level in (0, step):
        left.axvline(level, color=UNREADABLE, lw=2)
    left.axvline(step / 2, color=QUIET, lw=1.5, ls=(0, (4, 2.7)))
    for at, text in (
        (0, "8-bit level\n0"),
        (step, f"8-bit level\n{step:.3f}"),
        (step / 2, "values left of here\nare stored as 0"),
    ):
        left.text(at + 0.003, top * 0.98, text, va="top", color=QUIET)
    left.set_xlim(-0.01, 0.2)
    left.set_xticks([0, 0.05, 0.1, 0.15, 0.2])
    left.set_yticks([])
    left.spines["left"].set_visible(False)
    left.set_title(f"Channel {worst}'s values on 512 photos")
    left.set_xlabel("Value in the stem's output")

    channels = result["channels"]
    right.axvline(step / 2, color=QUIET, lw=1.5, ls=(0, (4, 2.7)))
    for c in channels:
        colour = UNREADABLE if c["channel"] == worst else SOFTMAX
        right.plot(c["standard deviation"], c["factor"], "o", color=colour, ms=8, mec="white")
    w = channels[worst]
    right.text(w["standard deviation"] * 1.25, w["factor"], f"channel {worst}", va="center")
    right.text(step / 2 * 1.1, 80, "half an\n8-bit step", color=QUIET, va="center")
    right.set_xscale("log")
    right.set_yscale("log")
    right.set_ylim(0.09, 130)
    right.grid(True)
    right.set_title("Each of the 64 channels")
    right.set_xlabel("Standard deviation of the channel's values")
    right.set_ylabel("Factor body.0.bn1 multiplies by")
    for axis in (right.xaxis, right.yaxis):
        axis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    fig.tight_layout(w_pad=3)
    fig.savefig(out / "channel_factors.png")
    plt.close(fig)


@hydra.main(version_base="1.3", config_path="../../configs", config_name="config")
def main(cfg: DictConfig) -> None:
    folder, out = Path(cfg.edge.runs[0]), Path(cfg.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    cfg.eval.weights = str(folder / "checkpoint.pt")
    net = load_model(cfg).eval()
    steps = {bits: stem_step(folder / name / "int8.onnx") for bits, name in VERSIONS.items()}
    train = dataset(cfg, "train")
    images = photos(train, sensitivity_photos(len(train), cfg.edge))
    with torch.inference_mode():
        x = torch.cat([net.stem(batch) for batch in images.split(32)])
        result = measure(x, factors(net.body[0].bn1), steps)
        face = np.asarray(Image.open(cfg.edge.example_photo).convert("RGB"))
        example = net.stem(preprocess(torch.from_numpy(face.copy()).permute(2, 0, 1)[None]))[0]
    (out / "channel_rounding.json").write_text(json.dumps(result, indent=1))
    for c in sorted(result["channels"], key=lambda c: -c["share of the 8-bit squared error"])[:5]:
        print(c)
    print({key: value for key, value in result.items() if key != "channels"})
    plt.rcParams.update(STYLE)
    worst = result["worst channel"]
    draw_maps(face, example[worst], worst, steps, out)
    draw_factors(x, result, out)


if __name__ == "__main__":
    main()
