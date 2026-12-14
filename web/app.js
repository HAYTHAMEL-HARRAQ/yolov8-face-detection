// Browser demo: the model runs locally with onnxruntime-web (WebGPU when the
// browser has it, WebAssembly otherwise). Nothing is uploaded anywhere.
import * as ort from "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/ort.webgpu.min.mjs";
import { PAD, letterboxParams, toTensorData, decode, toImageFaces } from "./facedet.js";

const MODEL_URL = "models/face_yolov8n.onnx";
const SIZE = 640; // the size the model was trained at; smaller inputs add false positives

const $ = (id) => document.getElementById(id);
const canvas = $("canvas"), ctx = canvas.getContext("2d"), video = $("video");
const input = document.createElement("canvas");
const inputCtx = input.getContext("2d", { willReadFrequently: true });
const state = { mode: "box", conf: 0.35, tab: "image", img: null, faces: [], streaming: false, stream: null, session: null, backend: "" };

function setStatus(msg, isError = false) { $("status").textContent = msg; $("status").classList.toggle("err", isError); }
function setStats(count, ms) { $("count").textContent = count ?? "–"; $("ms").textContent = ms == null ? "–" : Math.round(ms); }

async function fetchModel() {
  const res = await fetch(MODEL_URL);
  if (!res.ok) throw new Error(`model download failed (${res.status})`);
  const total = +res.headers.get("content-length") || 0;
  const reader = res.body.getReader();
  const chunks = [];
  let loaded = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value);
    loaded += value.length;
    $("progress").style.width = total ? `${(100 * loaded) / total}%` : "50%";
  }
  const bytes = new Uint8Array(loaded);
  let offset = 0;
  for (const c of chunks) { bytes.set(c, offset); offset += c.length; }
  return bytes;
}

async function createSession(bytes) {
  const candidates = "gpu" in navigator ? ["webgpu", "wasm"] : ["wasm"];
  for (const ep of candidates) {
    try {
      const session = await ort.InferenceSession.create(bytes, { executionProviders: [ep], graphOptimizationLevel: "all" });
      const warm = new ort.Tensor("float32", new Float32Array(3 * SIZE * SIZE).fill(PAD / 255), [1, 3, SIZE, SIZE]);
      await session.run({ [session.inputNames[0]]: warm });
      return { session, backend: ep === "webgpu" ? "WebGPU" : "WebAssembly" };
    } catch (e) {
      console.warn(`${ep} unavailable, trying the next backend`, e);
    }
  }
  throw new Error("this browser cannot run the model");
}

async function init() {
  try {
    setStatus("Downloading the model (12 MB, once)…");
    const bytes = await fetchModel();
    setStatus("Starting the model…");
    const { session, backend } = await createSession(bytes);
    state.session = session; state.backend = backend;
    $("loader").classList.add("hidden");
    $("backend").textContent = backend;
    document.querySelectorAll("[data-needs-model]").forEach((el) => (el.disabled = false));
    setStatus(`Ready. Running on ${backend}.`);
    if (state.img) runOnImage(); // an image picked while the model was loading
  } catch (e) {
    setStatus(`Could not load the model: ${e.message}`, true);
  }
}

// Letterbox a drawable (image, video) into the input canvas and run the model.
async function detect(source, width, height) {
  const lb = letterboxParams(width, height, SIZE, 32);
  input.width = lb.inW; input.height = lb.inH;
  inputCtx.fillStyle = `rgb(${PAD},${PAD},${PAD})`;
  inputCtx.fillRect(0, 0, lb.inW, lb.inH);
  inputCtx.drawImage(source, lb.left, lb.top, lb.newW, lb.newH);
  const rgba = inputCtx.getImageData(0, 0, lb.inW, lb.inH).data;
  const tensor = new ort.Tensor("float32", toTensorData(rgba, lb.inW, lb.inH), [1, 3, lb.inH, lb.inW]);
  const t0 = performance.now();
  const out = await state.session.run({ [state.session.inputNames[0]]: tensor });
  const o = out[state.session.outputNames[0]];
  const data = o.data instanceof Float32Array ? o.data : await o.getData();
  const faces = toImageFaces(decode(data, o.dims, state.conf, 0.5), lb, width, height);
  return { faces, ms: performance.now() - t0 };
}

// Draw the source with the faces rendered on top.
function paint(source, w, h, faces) {
  canvas.width = w; canvas.height = h;
  ctx.drawImage(source, 0, 0, w, h);
  const lw = Math.max(2, Math.round(Math.min(w, h) / 300));
  for (const f of faces) {
    const x = f.x1, y = f.y1, fw = f.x2 - f.x1, fh = f.y2 - f.y1;
    if (fw < 2 || fh < 2) continue;
    if (state.mode === "box") {
      ctx.strokeStyle = "#50c878"; ctx.lineWidth = lw; ctx.strokeRect(x, y, fw, fh);
      const label = f.confidence.toFixed(2);
      ctx.font = `${Math.max(12, lw * 6)}px system-ui`;
      const tw = ctx.measureText(label).width + 8, th = Math.max(16, lw * 8);
      ctx.fillStyle = "#50c878"; ctx.fillRect(x, Math.max(0, y - th), tw, th);
      ctx.fillStyle = "#0b2415"; ctx.fillText(label, x + 4, Math.max(th - 4, y - 4));
    } else {
      ctx.save(); ctx.beginPath(); ctx.rect(x, y, fw, fh); ctx.clip();
      if (state.mode === "blur") {
        ctx.filter = `blur(${Math.max(6, Math.round(Math.max(fw, fh) / 8))}px)`;
        ctx.drawImage(source, 0, 0, w, h);
      } else {
        const n = 8, tmp = document.createElement("canvas"); tmp.width = n; tmp.height = n;
        tmp.getContext("2d").drawImage(canvas, x, y, fw, fh, 0, 0, n, n);
        ctx.imageSmoothingEnabled = false; ctx.drawImage(tmp, 0, 0, n, n, x, y, fw, fh);
      }
      ctx.restore();
    }
  }
}

function redrawImage() { if (state.img) paint(state.img, state.img.naturalWidth, state.img.naturalHeight, state.faces); }

async function runOnImage() {
  if (!state.img || !state.session) return;
  setStatus("Detecting…");
  try {
    const { faces, ms } = await detect(state.img, state.img.naturalWidth, state.img.naturalHeight);
    state.faces = faces;
    setStats(faces.length, ms);
    redrawImage();
    setStatus(`${state.img.naturalWidth}×${state.img.naturalHeight}px · ${state.backend}`);
    $("download").disabled = false;
  } catch (e) { setStatus(`Detection failed: ${e.message}`, true); }
}

function loadFile(file) {
  if (!file || !file.type.startsWith("image/")) { setStatus("That file is not an image.", true); return; }
  const img = new Image();
  img.onload = () => { state.img = img; $("drop").classList.add("hidden"); canvas.classList.remove("hidden"); runOnImage(); };
  img.onerror = () => setStatus("The browser could not open that image.", true);
  img.src = URL.createObjectURL(file);
}

async function camLoop() {
  let frames = 0, t0 = performance.now();
  while (state.streaming) {
    const vw = video.videoWidth, vh = video.videoHeight;
    if (!vw) { await new Promise((r) => setTimeout(r, 50)); continue; }
    try {
      const { faces, ms } = await detect(video, vw, vh);
      if (!state.streaming) break;
      paint(video, vw, vh, faces);
      setStats(faces.length, ms);
      frames++;
      const dt = (performance.now() - t0) / 1000;
      if (dt > 1) { $("fps").textContent = (frames / dt).toFixed(1); frames = 0; t0 = performance.now(); }
    } catch (e) { setStatus(`Detection failed: ${e.message}`, true); await new Promise((r) => setTimeout(r, 500)); }
    await new Promise((r) => requestAnimationFrame(r));
  }
}

async function startCam() {
  try {
    state.stream = await navigator.mediaDevices.getUserMedia({ video: { width: 1280, height: 720, facingMode: "user" }, audio: false });
  } catch (e) { setStatus("Camera not available (it needs your permission and an HTTPS page).", true); return; }
  video.srcObject = state.stream; await video.play();
  state.streaming = true; $("camtoggle").textContent = "Stop webcam";
  $("drop").classList.add("hidden"); canvas.classList.remove("hidden"); setStatus(`Live · ${state.backend}`);
  camLoop();
}

function stopCam() {
  state.streaming = false;
  state.stream?.getTracks().forEach((t) => t.stop()); state.stream = null;
  $("camtoggle").textContent = "Start webcam"; $("fps").textContent = "–";
  if (state.session) setStatus(`Ready. Running on ${state.backend}.`);
}

document.querySelectorAll("[data-tab]").forEach((btn) => (btn.onclick = () => {
  state.tab = btn.dataset.tab;
  document.querySelectorAll("[data-tab]").forEach((b) => b.setAttribute("aria-selected", b === btn));
  $("image-actions").classList.toggle("hidden", state.tab !== "image");
  $("webcam-actions").classList.toggle("hidden", state.tab !== "webcam");
  if (state.tab === "image") {
    stopCam();
    if (state.img) runOnImage(); else { canvas.classList.add("hidden"); $("drop").classList.remove("hidden"); setStats(null, null); }
  } else { $("drop").classList.add("hidden"); canvas.classList.add("hidden"); setStats(null, null); }
}));
document.querySelectorAll("[data-mode]").forEach((btn) => (btn.onclick = () => {
  state.mode = btn.dataset.mode;
  document.querySelectorAll("[data-mode]").forEach((b) => b.setAttribute("aria-pressed", b === btn));
  if (state.tab === "image") redrawImage();
}));
$("conf").oninput = (e) => { $("confv").textContent = (+e.target.value).toFixed(2); };
$("conf").onchange = (e) => { state.conf = +e.target.value; if (state.tab === "image") runOnImage(); };
$("pick").onclick = $("drop").onclick = () => $("file").click();
$("file").onchange = (e) => loadFile(e.target.files[0]);
$("camtoggle").onclick = () => (state.streaming ? stopCam() : startCam());
$("download").onclick = () => canvas.toBlob((b) => {
  const a = document.createElement("a"); a.href = URL.createObjectURL(b); a.download = `faces-${state.mode}.png`; a.click();
});
const stage = $("stage");
stage.addEventListener("dragover", (e) => { e.preventDefault(); $("drop").classList.add("over"); });
stage.addEventListener("dragleave", () => $("drop").classList.remove("over"));
stage.addEventListener("drop", (e) => { e.preventDefault(); $("drop").classList.remove("over"); if (state.tab === "image") loadFile(e.dataTransfer.files[0]); });

init();
