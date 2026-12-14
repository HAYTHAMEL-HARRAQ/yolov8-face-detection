// Pre- and post-processing for the YOLOv8 face model, in plain JavaScript.
// Mirrors facedet/ops.py so the browser demo returns the same boxes as Python.

export const PAD = 114; // grey Ultralytics pads with

// Where the image goes inside the model input: long side = size, short side
// padded to a multiple of `stride` (32 for YOLOv8), centred.
export function letterboxParams(width, height, size = 640, stride = 32) {
  const ratio = Math.min(size / height, size / width);
  const newW = Math.round(width * ratio);
  const newH = Math.round(height * ratio);
  let padX = size - newW;
  let padY = size - newH;
  if (stride) { padX %= stride; padY %= stride; }
  padX /= 2; padY /= 2;
  const round = (v) => Math.round(v) || 0; // avoid -0 for zero padding
  const left = round(padX - 0.1), right = round(padX + 0.1);
  const top = round(padY - 0.1), bottom = round(padY + 0.1);
  return { ratio, newW, newH, left, top, inW: newW + left + right, inH: newH + top + bottom };
}

// RGBA pixels (canvas ImageData layout) -> Float32 CHW RGB in [0, 1].
export function toTensorData(rgba, width, height) {
  const plane = width * height;
  const out = new Float32Array(3 * plane);
  for (let i = 0, p = 0; p < plane; i += 4, p++) {
    out[p] = rgba[i] / 255;
    out[plane + p] = rgba[i + 1] / 255;
    out[2 * plane + p] = rgba[i + 2] / 255;
  }
  return out;
}

function iou(a, b) {
  const w = Math.max(0, Math.min(a[2], b[2]) - Math.max(a[0], b[0]));
  const h = Math.max(0, Math.min(a[3], b[3]) - Math.max(a[1], b[1]));
  const inter = w * h;
  const union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter;
  return inter / Math.max(union, 1e-9);
}

// Greedy NMS. `dets` are {box: [x1,y1,x2,y2], score}. Returns the kept ones, best first.
export function nms(dets, iouThreshold) {
  const sorted = [...dets].sort((a, b) => b.score - a.score);
  const keep = [];
  for (const d of sorted) {
    if (keep.every((k) => iou(k.box, d.box) <= iouThreshold)) keep.push(d);
  }
  return keep;
}

// Raw output (1, 4 + nc, A), channel-major -> detections in model-input pixels.
export function decode(data, dims, conf = 0.35, iouThreshold = 0.5, maxDet = 300) {
  const channels = dims[1], anchors = dims[2];
  const dets = [];
  for (let a = 0; a < anchors; a++) {
    let score = 0;
    for (let c = 4; c < channels; c++) score = Math.max(score, data[c * anchors + a]);
    if (score < conf) continue;
    const cx = data[a], cy = data[anchors + a], w = data[2 * anchors + a], h = data[3 * anchors + a];
    dets.push({ box: [cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], score });
  }
  return nms(dets, iouThreshold).slice(0, maxDet);
}

// Undo the letterbox and clip to the original image.
export function toImageFaces(dets, lb, width, height) {
  const clip = (v, max) => Math.min(Math.max(v, 0), max);
  return dets.map(({ box, score }) => ({
    x1: clip((box[0] - lb.left) / lb.ratio, width),
    y1: clip((box[1] - lb.top) / lb.ratio, height),
    x2: clip((box[2] - lb.left) / lb.ratio, width),
    y2: clip((box[3] - lb.top) / lb.ratio, height),
    confidence: score,
  }));
}
