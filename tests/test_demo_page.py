"""demo_page.py: the web page that compares two faces in a visitor's browser."""

import functools
import http.server
import json
import queue
import re
import shutil
import subprocess
import tarfile
import threading
from pathlib import Path

import numpy as np
import onnxruntime as ort
import pytest
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf
from PIL import Image

from face_verif_gen import demo_page
from face_verif_gen.benchmarks import load_bin
from face_verif_gen.pipeline import align, detect, embed, models, scene

REPO = Path(__file__).resolve().parents[1]
with initialize_config_dir(config_dir=str(REPO / "configs"), version_base="1.3"):
    CFG = compose(config_name="config")
PC = CFG.pipeline
LFW = REPO / CFG.eval.benchmarks.root / "lfw.bin"
NEEDED = [
    *(path for pair in models(PC).values() for path in pair),
    REPO / PC.detector_cache / PC.detector_member,
    REPO / PC.detector_cache / "template.json",
    REPO / PC.demo.onnxruntime_web_cache / Path(PC.demo.onnxruntime_web_url).name,
]
HAVE_FILES = all(path.exists() for path in NEEDED)
CHROMIUM = shutil.which("chromium") or shutil.which("google-chrome")
MODEL_FILES = {"ort.mjs", "ort.wasm", "detector.onnx", "int8.onnx", "fp32.onnx"}

# Runs face.js on picture.png and sends what it found to the test's server.
CHECK_PAGE = """<!DOCTYPE html><img id="picture" src="picture.png"><script type="module">
import { align, detect, embed, loadModel, loadRuntime } from "./face.js";
const results = {};
try {
  const bytes = async (name) => new Uint8Array(await (await fetch(`models/${name}`)).arrayBuffer());
  const settings = await (await fetch("models/settings.json")).json();
  await loadRuntime(new URL("models/ort.mjs", document.baseURI).href, await bytes("ort.wasm"));
  const source = document.getElementById("picture");
  await source.decode();
  const picture = { source, width: source.naturalWidth, height: source.naturalHeight };
  const detector = await loadModel(await bytes("detector.onnx"));
  const found = await detect(detector, picture, settings.detector);
  const size = settings["face size"];
  const face = align(picture, found.points, settings.template, size);
  Object.assign(results, found);
  results.face = [...face.getContext("2d").getImageData(0, 0, size, size).data];
  for (const form of ["fp32", "int8"]) {
    results[form] = [...await embed(await loadModel(await bytes(`${form}.onnx`)), face)];
  }
} catch (error) {
  results.error = String(error.stack ?? error);
}
await fetch("results", { method: "POST", body: JSON.stringify(results) });
</script>"""


def session(path: Path) -> ort.InferenceSession:
    return ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])


def policy(text: str) -> dict[str, list[str]]:
    """The page's Content-Security-Policy, by directive."""
    found = re.search(r'http-equiv="Content-Security-Policy"\s+content="([^"]+)"', text)
    return {d.split()[0]: d.split()[1:] for d in found.group(1).split(";") if d.strip()}


def test_the_page_may_connect_only_to_its_own_site():
    rules = policy((demo_page.PAGE / "index.html").read_text())
    assert rules["default-src"] == ["'none'"]
    assert rules["connect-src"] == ["'self'"]
    assert rules["script-src"] == ["'self'", "'wasm-unsafe-eval'"]
    assert rules["form-action"] == ["'none'"]
    for sources in rules.values():
        assert not any(s.startswith(("http", "ws", "*")) for s in sources)


def test_the_page_never_uploads():
    # Its own site is the one place it may connect to: every request there only reads a file.
    scripts = "".join(path.read_text() for path in demo_page.PAGE.glob("*.js"))
    fetched = re.findall(r"fetch\(([^)]*)\)", scripts)
    assert fetched == ["`models/${name}`", '"models/settings.json"']
    for other in ("XMLHttpRequest", "sendBeacon", "WebSocket", "EventSource", "RTCPeer"):
        assert other not in scripts


def test_refuses_an_onnxruntime_web_package_that_isnt_the_one_pinned(tmp_path):
    dc = OmegaConf.create(
        {**OmegaConf.to_container(PC.demo), "onnxruntime_web_cache": str(tmp_path)}
    )
    with tarfile.open(tmp_path / Path(dc.onnxruntime_web_url).name, "w:gz"):
        pass
    with pytest.raises(SystemExit, match="isn't the file expected"):
        demo_page.onnxruntime_web(dc)


@pytest.fixture(scope="module")
def site(tmp_path_factory) -> Path:
    if not HAVE_FILES:
        pytest.skip("needs the run's ONNX files, the detector and ONNX Runtime Web")
    folder = tmp_path_factory.mktemp("demo") / "site"
    demo_page.build(CFG, folder)
    return folder


def test_the_site_holds_everything_the_page_downloads(site):
    settings = json.loads((site / "models" / "settings.json").read_text())
    sizes = {p.name: p.stat().st_size for p in (site / "models").iterdir()}
    del sizes["settings.json"]
    assert settings["bytes"] == sizes
    assert set(sizes) == MODEL_FILES
    assert {p.name for p in site.iterdir()} == {p.name for p in demo_page.PAGE.iterdir()} | {
        "models"
    }
    for model in settings["models"].values():
        assert 0 < model["accepted"]["0.0001"] < model["accepted"]["0.001"] < 1


def test_no_published_file_gives_a_path_on_this_computer(site):
    for path in site.rglob("*"):
        if path.is_file():
            content = path.read_bytes()
            for private in (str(Path.home()), str(REPO), "site-packages"):
                assert private.encode() not in content, f"{path.name} holds {private}"


@pytest.mark.parametrize("form", ["fp32", "int8"])
def test_the_published_model_embeds_as_the_original(site, form):
    faces = np.random.default_rng(0).integers(0, 256, (4, 112, 112, 3), dtype=np.uint8)
    faces = [Image.fromarray(face) for face in faces]
    published, original = (
        embed(session(path), faces)
        for path in (site / "models" / f"{form}.onnx", models(PC)[form][0])
    )
    np.testing.assert_array_equal(published, original)


def in_chromium(site: Path, profile: Path) -> dict:
    """What CHECK_PAGE sends back, opened in headless Chromium from a server on this computer."""
    received = queue.Queue()

    class Handler(http.server.SimpleHTTPRequestHandler):
        def do_POST(self):
            received.put(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
            self.send_response(204)
            self.end_headers()

        def log_message(self, *args):
            pass

    handler = functools.partial(Handler, directory=str(site))
    with http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler) as server:
        threading.Thread(target=server.serve_forever, daemon=True).start()
        browser = subprocess.Popen(
            [
                CHROMIUM,
                "--headless=new",
                f"--user-data-dir={profile}",
                "--no-first-run",
                "--disable-background-networking",
                f"http://127.0.0.1:{server.server_port}/check.html",
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        try:
            return received.get(timeout=120)
        finally:
            browser.terminate()
            browser.wait(timeout=30)
            server.shutdown()


@pytest.mark.skipif(not CHROMIUM, reason="needs Chromium")
@pytest.mark.skipif(not LFW.exists(), reason="needs LFW")
def test_the_page_finds_and_embeds_a_face_as_pipeline_does(site, tmp_path):
    photo = load_bin(LFW)[0][0].permute(1, 2, 0).numpy()
    picture, _ = scene(Image.fromarray(photo), np.random.default_rng(0))
    check = tmp_path / "site"
    shutil.copytree(site, check)
    picture.save(check / "picture.png")
    (check / "check.html").write_text(CHECK_PAGE)
    page = in_chromium(check, tmp_path / "profile")
    assert "error" not in page, page["error"]

    score, points = detect(session(site / "models" / "detector.onnx"), picture)
    assert page["score"] == pytest.approx(score, abs=1e-3)
    np.testing.assert_allclose(page["points"], points, atol=0.05)
    template = np.array(json.loads((site / "models" / "settings.json").read_text())["template"])
    face = align(picture, points, template)
    seen = np.array(page["face"], dtype=np.uint8).reshape(112, 112, 4)[:, :, :3]
    assert np.abs(seen.astype(int) - np.asarray(face)).max() <= 2
    for form, lowest in (("fp32", 0.999), ("int8", 0.995)):
        model = session(site / "models" / f"{form}.onnx")
        # The same pixels give the same embedding; the canvas rounds a few pixels differently.
        np.testing.assert_allclose(
            page[form], embed(model, [Image.fromarray(seen)])[0], atol=1e-3, err_msg=form
        )
        assert float(np.dot(page[form], embed(model, [face])[0])) >= lowest, form
