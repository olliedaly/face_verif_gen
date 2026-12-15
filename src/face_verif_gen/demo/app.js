// The demo page: the camera, the two kept faces and the table of results. face.js finds and
// embeds the faces. Nothing is downloaded but settings.json until the visitor starts the camera,
// and fp32.onnx only if they ask for it.
import { align, canvas, detect, dot, embed, loadModel, loadRuntime } from "./face.js";

const FAR_WORDS = { "0.001": "1 in 1,000", "0.0001": "1 in 10,000" };
const FIRST = ["ort.wasm", "detector.onnx", "int8.onnx"]; // what starting downloads, and 77 KB of ort.mjs
const RECENT = 30; // the embedding time shown is the median over the last 30 faces
const CAMERA_ERRORS = {
  NotAllowedError: "The browser didn't allow this page to use the camera. Allow it in the browser's site settings, then try again.",
  NotFoundError: "No camera was found.",
  NotReadableError: "The camera couldn't be opened. Another program may be using it.",
};
const element = (id) => document.getElementById(id);
const pause = (ms = 0) => new Promise((resolve) => setTimeout(resolve, ms)); // lets the page redraw
const megabytes = (bytes) => `${Math.round(bytes / 1e6)} MB`;
const median = (xs) => [...xs].sort((a, b) => a - b)[Math.floor(xs.length / 2)];

const video = element("video");
const marks = element("marks");
const frame = canvas(1, 1);
const frameContext = frame.getContext("2d", { willReadFrequently: true });

let settings;
let detector;
const models = {}; // the loaded models by form: "int8", and "fp32" once asked for
const times = {}; // each form's recent embedding times, in milliseconds
let stream = null; // the camera, while it is on
let live = null; // the face in the latest frame: { points, aligned, embeddings, unsure }
const kept = [null, null];
let arrived = null; // fp32.onnx's bytes, from the end of its download until the loop loads them

function say(message, isError = false) {
  const status = element("status");
  if (status.textContent === message) return; // a screen reader reads out every change
  status.textContent = message;
  status.classList.toggle("error", isError);
}

// The named files' bytes, by name, saying how much has arrived. Their sizes come from
// settings.json: the server may compress a file, so its Content-Length isn't the file's size.
async function download(names) {
  const total = names.reduce((sum, name) => sum + settings.bytes[name], 0);
  let arrivedBytes = 0;
  const files = {};
  for (const name of names) {
    const response = await fetch(`models/${name}`);
    if (!response.ok) throw new Error(`${name}: HTTP ${response.status}`);
    const bytes = new Uint8Array(settings.bytes[name]);
    const reader = response.body.getReader();
    let filled = 0;
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      if (filled + value.length > bytes.length) throw new Error(`${name} isn't the size expected`);
      bytes.set(value, filled);
      filled += value.length;
      arrivedBytes += value.length;
      say(`Downloading the models: ${megabytes(arrivedBytes)} of ${megabytes(total)}`);
    }
    if (filled < bytes.length) throw new Error(`${name} arrived incomplete`);
    files[name] = bytes;
  }
  return files;
}

// --- The camera ---

async function cameras() {
  return (await navigator.mediaDevices.enumerateDevices()).filter((d) => d.kind === "videoinput");
}

// Opens the camera that which asks for, as getUserMedia's video constraints.
async function cameraOn(which) {
  cameraOff();
  stream = await navigator.mediaDevices.getUserMedia({
    audio: false,
    video: { ...which, width: { ideal: 1280 }, height: { ideal: 720 } },
  });
  const track = stream.getVideoTracks()[0];
  track.onended = () => {
    cameraOff();
    say("The camera stopped.", true);
  };
  video.srcObject = stream;
  await video.play();
  // Every camera but a rear one is shown mirrored, as a mirror shows a face; frames are used as
  // filmed.
  element("view").classList.toggle("mirrored", track.getSettings().facingMode !== "environment");
  element("power").textContent = "Stop the camera";
  element("flip").hidden = (await cameras()).length < 2;
  say("");
}

function cameraOff() {
  if (stream) stream.getTracks().forEach((track) => track.stop());
  stream = null;
  video.srcObject = null;
  live = null;
  drawPoints(null);
  element("keep1").disabled = element("keep2").disabled = true;
  element("flip").hidden = true;
  element("power").textContent = "Start the camera";
}

// Opens a camera, the front one unless told, and says what went wrong if it can't. The buttons
// wait meanwhile: a second click would open a second stream, and only the last one can be stopped.
async function tryCamera(which = { facingMode: "user" }) {
  element("power").disabled = element("flip").disabled = true;
  try {
    await cameraOn(which);
  } catch (error) {
    cameraOff();
    say(CAMERA_ERRORS[error.name] ?? `The camera couldn't be opened: ${error.message}`, true);
  }
  element("power").disabled = element("flip").disabled = false;
}

async function nextCamera() {
  const ids = (await cameras()).map((d) => d.deviceId);
  const current = stream.getVideoTracks()[0].getSettings().deviceId;
  await tryCamera({ deviceId: { exact: ids[(ids.indexOf(current) + 1) % ids.length] } });
}

// --- Faces ---

// Adds one model's embedding to a face, and whether it lies near the unsure direction.
async function embedWith(form, face) {
  const begin = performance.now();
  face.embeddings[form] = await embed(models[form], face.aligned);
  const ms = performance.now() - begin;
  const s = settings.models[form];
  face.unsure[form] = dot(face.embeddings[form], s["unsure direction"]) >= s["unsure cutoff"];
  return ms;
}

// The face in a picture, embedded by each loaded model; null if the detector's best guess scores
// under its threshold.
async function find(picture) {
  const { score, points } = await detect(detector, picture, settings.detector);
  if (score < settings.detector.threshold) return null;
  const aligned = align(picture, points, settings.template, settings["face size"]);
  const face = { points, aligned, embeddings: {}, unsure: {} };
  for (const form of Object.keys(models)) {
    times[form].push(await embedWith(form, face));
    if (times[form].length > RECENT) times[form].shift();
  }
  return face;
}

async function addModel(form, bytes) {
  models[form] = await loadModel(bytes);
  times[form] = [];
  for (const face of new Set([...kept, live])) if (face) await embedWith(form, face);
}

// One model's answer for two faces at a threshold, with the unsure rule.
function answer(a, b, form, threshold) {
  if (a.unsure[form] || b.unsure[form]) return "unclear";
  return dot(a.embeddings[form], b.embeddings[form]) >= threshold ? "same" : "different";
}

// --- What the page shows ---

function drawPoints(points) {
  if (marks.width !== frame.width || marks.height !== frame.height) {
    marks.width = frame.width;
    marks.height = frame.height;
  }
  const drawing = marks.getContext("2d");
  drawing.clearRect(0, 0, marks.width, marks.height);
  if (!points) return;
  drawing.fillStyle = "#5ac85a";
  for (const [x, y] of points) {
    drawing.beginPath();
    drawing.arc(x, y, Math.max(3, marks.width / 250), 0, 2 * Math.PI);
    drawing.fill();
  }
}

function cell(tag, text, className = "") {
  const c = document.createElement(tag);
  c.textContent = text;
  c.className = className;
  return c;
}

function showNumbers() {
  const forms = Object.keys(models);
  const [a, b] = kept;
  const cosine = (x, y) => forms.map((f) => (x && y ? dot(x.embeddings[f], y.embeddings[f]).toFixed(3) : "-"));
  const rows = [["Cosine, photo 1 and photo 2", cosine(a, b)]];
  for (const [far, words] of Object.entries(FAR_WORDS)) {
    rows.push([
      `Answer, accepting ${words} pairs of different people`,
      forms.map((f) => (a && b ? answer(a, b, f, settings.models[f].thresholds[far]) : "-")),
    ]);
  }
  rows.push(["Cosine, face in view and photo 1", cosine(live, a)]);
  rows.push(["Time to embed a face", forms.map((f) => (times[f].length ? `${median(times[f]).toFixed(0)} ms` : "-"))]);
  const head = document.createElement("thead");
  head.insertRow().append(cell("th", ""), ...forms.map((f) => cell("th", f)));
  const body = document.createElement("tbody");
  for (const [label, values] of rows) {
    body.insertRow().append(cell("th", label), ...values.map((v) => cell("td", v, v)));
  }
  element("numbers").replaceChildren(head, body);
}

function keep(slot) {
  kept[slot] = live;
  element(`photo${slot + 1}`).getContext("2d").drawImage(live.aligned, 0, 0);
}

// One frame at a time: find the face, embed it, show the numbers. It waits while the camera is
// off or the page is in a hidden tab. A model downloaded later is loaded here, between frames, so
// that no frame is using the models meanwhile.
async function loop() {
  for (;;) {
    if (arrived) {
      const bytes = arrived;
      arrived = null;
      say("Loading the fp32 model…");
      await pause();
      try {
        await addModel("fp32", bytes);
        say("");
      } catch (error) {
        say(`The fp32 model couldn't be loaded: ${error.message}`, true);
      }
      showNumbers();
    }
    const { videoWidth: width, videoHeight: height } = video;
    if (!stream || document.hidden || video.readyState < 2 || !width) {
      await pause(50);
      continue;
    }
    if (frame.width !== width || frame.height !== height) {
      frame.width = width;
      frame.height = height;
    }
    frameContext.drawImage(video, 0, 0, width, height);
    const begin = performance.now();
    const found = await find({ source: frame, width, height });
    if (stream) {
      live = found;
      drawPoints(live && live.points);
      element("keep1").disabled = element("keep2").disabled = !live;
      const ms = (performance.now() - begin).toFixed(0);
      element("speed").textContent = live
        ? `Each frame takes ${ms} ms on this device: finding the face, then embedding it.`
        : "No face found. Face the camera, in good light.";
    }
    showNumbers();
    await pause();
  }
}

// --- Buttons ---

element("start").onclick = async () => {
  element("start").disabled = true;
  try {
    const files = await download(FIRST);
    say("Loading the models…");
    await pause();
    await loadRuntime(new URL("models/ort.mjs", document.baseURI).href, files["ort.wasm"]);
    detector = await loadModel(files["detector.onnx"]);
    await addModel("int8", files["int8.onnx"]);
  } catch (error) {
    say(`The models couldn't be loaded: ${error.message}`, true);
    element("start").disabled = false;
    return;
  }
  element("intro").hidden = true;
  element("check").hidden = element("reading").hidden = false;
  showNumbers();
  say("Waiting for the camera. The browser may ask you to allow it.");
  await tryCamera();
  loop().catch((error) => {
    cameraOff();
    element("power").disabled = true;
    say(`The page stopped: ${error.message}. Reload it to start again.`, true);
  });
};

element("add").onclick = async () => {
  element("add").disabled = true;
  try {
    arrived = (await download(["fp32.onnx"]))["fp32.onnx"];
    element("add").hidden = true;
  } catch (error) {
    say(`The fp32 model couldn't be downloaded: ${error.message}`, true);
    element("add").disabled = false;
  }
};

element("keep1").onclick = () => keep(0);
element("keep2").onclick = () => keep(1);
element("power").onclick = () => (stream ? cameraOff() : tryCamera());
element("flip").onclick = nextCamera;

// --- Opening the page ---

try {
  const response = await fetch("models/settings.json");
  if (!response.ok) throw new Error(`HTTP ${response.status}`);
  settings = await response.json();
  const size = megabytes(FIRST.reduce((sum, name) => sum + settings.bytes[name], 0));
  element("start").textContent = `Download the models (${size}) and start the camera`;
  element("add").textContent = `Compare with the fp32 model (${megabytes(settings.bytes["fp32.onnx"])} download)`;
  element("accepted").textContent = Object.keys(FAR_WORDS)
    .map((far) => `${Math.round(100 * settings.models.int8.accepted[far])}%`)
    .join(" and ");
  if (navigator.mediaDevices) {
    element("start").disabled = false;
    say("");
  } else {
    say("This browser doesn't give web pages the camera.", true);
  }
} catch (error) {
  say(`The page couldn't load its settings: ${error.message}`, true);
}
