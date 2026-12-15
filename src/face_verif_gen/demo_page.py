"""Builds the web page that compares two faces from a visitor's camera with the int8 model, and
with the fp32 one if they ask for it, entirely in their browser.

The page itself is the demo folder: index.html, style.css, app.js (the camera and the results),
face.js (pipeline.py's steps in JavaScript) and licences.txt. This module copies it, and adds the
files it downloads, in models/:
  - ort.mjs and ort.wasm: ONNX Runtime Web, from its npm package;
  - detector.onnx, int8.onnx and fp32.onnx: the detector and both models (pipeline.py);
  - settings.json: every file's size, the detector's layout and threshold, the alignment template,
    and for each model its unsure direction, unsure cutoff, thresholds, and the share of val's
    same-person pairs accepted at each threshold.

  uv run python -m face_verif_gen.demo_page out_dir=outputs/demo
writes outputs/demo/site. To open it at http://127.0.0.1:8000, the address of this computer
alone:
  python -m http.server 8000 --bind 127.0.0.1 --directory outputs/demo/site

The public page is put together by .github/workflows/demo.yml, from the demo folder and a GitHub
release holding the files of models/, as models aren't kept in git.
"""

import base64
import hashlib
import json
import shutil
import tarfile
import urllib.request
from pathlib import Path

import hydra
import onnx
from omegaconf import DictConfig

from face_verif_gen.pipeline import (
    ANCHORS,
    DETECTOR_SIZE,
    FACE_SIZE,
    FARS,
    STRIDES,
    alignment_template,
    detector,
    model_settings,
    models,
)

PAGE = Path(__file__).with_name("demo")
RUNTIME = {  # the page's name for each ONNX Runtime Web file, and its place in the npm package
    "ort.mjs": "package/dist/ort.wasm.bundle.min.mjs",
    "ort.wasm": "package/dist/ort-wasm-simd-threaded.wasm",
}


def onnxruntime_web(dc: DictConfig) -> dict[str, bytes]:
    """ONNX Runtime Web's JavaScript and WebAssembly, from its npm package, downloaded the first
    time and checked against npm's sha512."""
    archive = Path(dc.onnxruntime_web_cache) / Path(dc.onnxruntime_web_url).name
    if not archive.exists():
        archive.parent.mkdir(parents=True, exist_ok=True)
        print(f"downloading {dc.onnxruntime_web_url}")
        urllib.request.urlretrieve(dc.onnxruntime_web_url, archive)
    digest = base64.b64encode(hashlib.sha512(archive.read_bytes()).digest()).decode()
    if digest != dc.onnxruntime_web_sha512:
        raise SystemExit(f"{archive} isn't the file expected: delete it and run again")
    with tarfile.open(archive) as tar:
        return {name: tar.extractfile(member).read() for name, member in RUNTIME.items()}


def accepted(results: Path) -> dict[str, float]:
    """The share of val's same-person pairs one model accepts at each threshold, with the unsure
    rule, from the folder holding its results_val.json."""
    found = json.loads((results / "results_val.json").read_text())
    return {far: found[f"unsure rule: TAR at FAR {far}, val threshold"] for far in FARS}


def without_traces(onnx_file: Path) -> bytes:
    """A model's ONNX file without the notes PyTorch's exporter leaves on each part of the graph.
    They include stack traces, which give file paths on the computer that exported it."""
    model = onnx.load(onnx_file)
    graph = model.graph
    values = (*graph.input, *graph.output, *graph.value_info, *graph.initializer)
    for part in (graph, *graph.node, *values):
        part.ClearField("metadata_props")
    return model.SerializeToString()


def build(cfg: DictConfig, site: Path) -> None:
    """Writes the whole page to site, replacing what was there."""
    pc = cfg.pipeline
    files = models(pc)
    data = {
        **onnxruntime_web(pc.demo),
        "detector.onnx": detector(pc).read_bytes(),
        **{f"{form}.onnx": without_traces(onnx_file) for form, (onnx_file, _) in files.items()},
    }
    settings = {
        "made from": {"run": pc.run, "edge": pc.edge},
        "bytes": {name: len(content) for name, content in data.items()},
        "detector": {
            "size": DETECTOR_SIZE,
            "strides": list(STRIDES),
            "anchors": ANCHORS,
            "threshold": pc.detector_threshold,
        },
        "face size": FACE_SIZE,
        "template": alignment_template(cfg).tolist(),
        "models": {
            form: {**model_settings(results), "accepted": accepted(results)}
            for form, (_, results) in files.items()
        },
    }
    if site.exists():
        shutil.rmtree(site)
    shutil.copytree(PAGE, site)
    (site / "models").mkdir()
    for name, content in data.items():
        (site / "models" / name).write_bytes(content)
    (site / "models" / "settings.json").write_text(json.dumps(settings))


@hydra.main(version_base="1.3", config_path="../../configs", config_name="config")
def main(cfg: DictConfig) -> None:
    site = Path(cfg.out_dir) / "site"
    build(cfg, site)
    for path in sorted(site.rglob("*")):
        if path.is_file():
            print(f"{path.stat().st_size / 1e6:8.2f} MB  {path.relative_to(site)}")
    print(f"wrote {site}")


if __name__ == "__main__":
    main()
