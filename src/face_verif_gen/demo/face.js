// From a picture to an embedding in the browser: pipeline.py's steps, pixel conventions included.
// The models run on the CPU with ONNX Runtime Web (WebAssembly).
//
// A picture is { source, width, height }, where source is anything a canvas can draw.

let ort;

// Starts ONNX Runtime Web from its JavaScript module's URL and its WebAssembly's bytes.
export async function loadRuntime(url, wasm) {
  ort = await import(url);
  ort.env.wasm.wasmBinary = wasm;
  // More threads need a cross-origin isolated page, set by headers GitHub Pages doesn't send.
  ort.env.wasm.numThreads = 1;
}

export function loadModel(bytes) {
  return ort.InferenceSession.create(bytes, { executionProviders: ["wasm"] });
}

export function canvas(width, height) {
  const c = document.createElement("canvas");
  c.width = width;
  c.height = height;
  return c;
}

// source moved by matrix [[a, b, x], [c, d, y]], from source to output coordinates, onto a
// black width x height canvas. Bilinear, pixel centres at k + 0.5: as pipeline.warp.
function warp(source, matrix, width, height) {
  const out = canvas(width, height);
  const ctx = out.getContext("2d", { willReadFrequently: true });
  ctx.fillStyle = "#000";
  ctx.fillRect(0, 0, width, height);
  ctx.imageSmoothingEnabled = true;
  ctx.imageSmoothingQuality = "low";
  const [[a, b, x], [c, d, y]] = matrix;
  ctx.setTransform(a, c, b, d, x, y);
  ctx.drawImage(source, 0, 0);
  return out;
}

// The picture at half the width and height, each pixel the mean of a 2 x 2 block: pipeline.halve.
function halve({ source, width, height }) {
  const w = Math.floor(width / 2);
  const h = Math.floor(height / 2);
  const out = canvas(w, h);
  const ctx = out.getContext("2d");
  ctx.imageSmoothingEnabled = true;
  ctx.imageSmoothingQuality = "low";
  ctx.drawImage(source, 0, 0, 2 * w, 2 * h, 0, 0, w, h);
  return { source: out, width: w, height: h };
}

// A canvas's pixels as a (1, 3, height, width) tensor, each value f(pixel).
function tensor(c, f) {
  const { width, height } = c;
  const rgba = c.getContext("2d", { willReadFrequently: true }).getImageData(0, 0, width, height).data;
  const n = width * height;
  const values = new Float32Array(3 * n);
  for (let i = 0; i < n; i++) {
    for (let k = 0; k < 3; k++) values[k * n + i] = f(rgba[4 * i + k]);
  }
  return new ort.Tensor("float32", values, [1, 3, height, width]);
}

// The most confident face in the picture: { score, points }, its five points in the picture's
// pixel coordinates, as pipeline.detect. layout is settings.json's "detector".
export async function detect(detector, picture, layout) {
  const { size, strides, anchors } = layout;
  let factor = 1;
  while (Math.max(picture.width, picture.height) > 2 * size) {
    picture = halve(picture);
    factor /= 2;
  }
  const scale = size / Math.max(picture.width, picture.height);
  const square = warp(picture.source, [[scale, 0, 0], [0, scale, 0]], size, size);
  const out = await detector.run({ [detector.inputNames[0]]: tensor(square, (p) => (p - 127.5) / 128) });
  const outputs = detector.outputNames.map((name) => out[name].data);
  let best = { score: -1, points: [] };
  strides.forEach((stride, k) => {
    const scores = outputs[k];
    let i = 0;
    for (let j = 1; j < scores.length; j++) if (scores[j] > scores[i]) i = j;
    if (scores[i] <= best.score) return;
    const cells = size / stride;
    const cell = Math.floor(i / anchors);
    const x = (cell % cells) * stride;
    const y = Math.floor(cell / cells) * stride;
    const offsets = outputs[k + 2 * strides.length];
    const points = [0, 1, 2, 3, 4].map((p) => [
      x + offsets[10 * i + 2 * p] * stride,
      y + offsets[10 * i + 2 * p + 1] * stride,
    ]);
    best = { score: scores[i], points };
  });
  const back = factor * scale;
  return { score: best.score, points: best.points.map(([x, y]) => [x / back, y / back]) };
}

// The rotation, single scale and shift moving points source closest to target, least squares,
// as [[a, -b, x], [b, a, y]]: pipeline.similarity.
function similarity(source, target) {
  const mean = (ps) => [0, 1].map((k) => ps.reduce((sum, p) => sum + p[k], 0) / ps.length);
  const [sx, sy] = mean(source);
  const [tx, ty] = mean(target);
  let spread = 0;
  let a = 0;
  let b = 0;
  source.forEach(([px, py], i) => {
    const [u, v] = [px - sx, py - sy];
    const [p, q] = [target[i][0] - tx, target[i][1] - ty];
    spread += u * u + v * v;
    a += u * p + v * q;
    b += u * q - v * p;
  });
  a /= spread;
  b /= spread;
  return [
    [a, -b, tx - (a * sx - b * sy)],
    [b, a, ty - (b * sx + a * sy)],
  ];
}

// The size x size face whose five points are points in the picture, moved as near the template
// as a rotation, scale and shift can, as a canvas: pipeline.align.
export function align(picture, points, template, size) {
  const m = similarity(points, template);
  let scale = Math.hypot(m[0][0], m[1][0]);
  while (scale < 0.5 && Math.min(picture.width, picture.height) >= 2) {
    picture = halve(picture);
    for (const row of m) {
      row[0] *= 2;
      row[1] *= 2;
    }
    scale *= 2;
  }
  return warp(picture.source, m, size, size);
}

// An aligned face's embedding by one model, unit length: pipeline.embed.
export async function embed(model, face) {
  const out = await model.run({ [model.inputNames[0]]: tensor(face, (p) => p / 127.5 - 1) });
  const e = out[model.outputNames[0]].data;
  const norm = Math.hypot(...e);
  return Float32Array.from(e, (v) => v / norm);
}

export function dot(a, b) {
  let sum = 0;
  for (let i = 0; i < a.length; i++) sum += a[i] * b[i];
  return sum;
}
