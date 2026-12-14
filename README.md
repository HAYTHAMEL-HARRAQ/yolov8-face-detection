# Face detection with YOLOv8n

A small, fast face detector: YOLOv8n fine-tuned on a face dataset, then
served without PyTorch through ONNX Runtime and a pre/post-processing
pipeline written in NumPy. It comes with a REST API, a browser demo
(image upload and live webcam), a CLI for images and video, and a privacy
mode that blurs or pixelates every face it finds.

![Boxes, blur and pixelate modes](docs/samples/modes.jpg)

- **3.0 M parameters, 8.1 GFLOPs**, about **20 ms per image on a 4-core CPU** (measured below).
- **Same answers as the original checkpoint**: the ONNX pipeline returned identical boxes on all 203 test images.
- **Runs anywhere Python runs**: the runtime needs `onnxruntime`, `opencv` and `numpy`. PyTorch is optional.

## Browser demo (no server)

`web/` is a static version of the demo: the same ONNX model runs inside the
browser with [ONNX Runtime Web](https://onnxruntime.ai/docs/tutorials/web/)
(WebGPU when available, WebAssembly otherwise), so photos and webcam frames
never leave the device. The pre/post-processing in `web/facedet.js` mirrors
`facedet/ops.py` and returns the same boxes as the Python pipeline.

```bash
make web          # builds public/ and serves it on http://127.0.0.1:8080
```

### Deploy on Vercel

The repo root has a `vercel.json`, so the import needs no settings:

1. On vercel.com, choose **Add New > Project** and import `yolov8-face-detection` from GitHub.
2. Leave **Root Directory** as `./`. The framework preset, build command and
   output directory come from `vercel.json` (it copies `web/` and the ONNX
   model into `public/`, nothing is installed).
3. Click **Deploy**. Every push to `main` redeploys.

The webcam needs HTTPS, which the Vercel URL provides.

## Quick start (Python)

```bash
git clone https://github.com/HAYTHAMEL-HARRAQ/yolov8-face-detection && cd yolov8-face-detection
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt && pip install -e .

facedet serve                     # open http://127.0.0.1:8000
```

The page lets you drop an image or start your webcam, switch between boxes,
blur and pixelate, and move the confidence threshold. Images are processed in
memory and never written to disk.

## Usage

### CLI

```bash
facedet detect photo.jpg                          # prints the count and timing
facedet detect photos/ --out results/ --mode blur # renders every image in a folder
facedet detect photo.jpg --json --conf 0.5        # boxes as JSON
facedet video clip.mp4 --out clip_blurred.mp4 --mode pixelate
facedet video 0 --show                            # webcam 0 in a window, q to quit
facedet bench                                     # latency on this machine
```

`python -m facedet ...` works too without installing the command.

### REST API

| Method | Path | Returns |
|---|---|---|
| `POST` | `/api/detect` | JSON: `count`, `faces` (x1, y1, x2, y2, confidence), `image` size, `inference_ms` |
| `POST` | `/api/annotate?mode=box\|blur\|pixelate` | the rendered JPEG, face count in `X-Face-Count` |
| `GET` | `/health` | backend and model in use |
| `GET` | `/docs` | interactive OpenAPI docs |

Both `POST` routes take a multipart field `image` and optional `conf` and `iou` query parameters.

```bash
curl -F image=@photo.jpg "http://127.0.0.1:8000/api/detect?conf=0.4"
curl -F image=@photo.jpg "http://127.0.0.1:8000/api/annotate?mode=blur" -o blurred.jpg
```

Uploads are capped at 10 MB, images larger than 4096 px are downscaled for
detection and the boxes mapped back, and cross-origin calls are off unless you
list origins in `FACEDET_CORS_ORIGINS`.

### Python

```python
import cv2
from facedet import FaceDetector
from facedet.visualize import render

detector = FaceDetector(conf=0.35)            # ONNX backend by default
image = cv2.imread("photo.jpg")
faces = detector.detect(image)                # [Face(x1, y1, x2, y2, confidence), ...]
cv2.imwrite("blurred.jpg", render(image, faces, "blur"))
```

### Docker

```bash
docker build -t facedet .
docker run --rm -p 8000:8000 facedet
```

The image holds only the ONNX model and the runtime dependencies, runs as a
non-root user and has a health check.

## Results

### Training

Logged by Ultralytics during training and stored in the checkpoint
(`python scripts/training_report.py` extracts it). The scores are on the
training dataset's own validation split, for the epoch the weights come from.

| Base model | Epochs | Image size | Precision | Recall | mAP@0.5 | mAP@0.5:0.95 |
|---|---|---|---|---|---|---|
| YOLOv8n (COCO) | 50 | 640 | 0.957 | 0.865 | 0.939 | 0.698 |

![Training curves](docs/training_curves.png)

### Measured in this repo

Every number here comes from a script in `scripts/`, with the raw output in `docs/results/`.

**ONNX pipeline vs the original checkpoint** (`scripts/parity.py`). 203
images (three photos plus the 200 LFW crops below), confidence 0.35: both
backends found the same 71 faces, with a mean box IoU of 1.000 and a mean
confidence difference of 0.0000. The NumPy letterbox, decoding and NMS
reproduce Ultralytics exactly.

**CPU latency** (`scripts/benchmark.py`), end to end (resize, model, NMS),
median of 100 runs on a shared 4-core Intel Xeon @ 2.30 GHz cloud VM:

| Input | ONNX Runtime | PyTorch (Ultralytics) |
|---|---|---|
| 640x480 | 22.1 ms | 29.7 ms |
| 1280x720 | 20.3 ms | 23.8 ms |
| 1920x1080 | 20.5 ms | 26.9 ms |

Larger frames are not slower because every image is resized so its long side
is 640 and padded only to a multiple of 32, so a 16:9 frame runs at 640x384.
Expect these numbers to move by several ms from run to run on a shared machine.

**No false alarms on non-faces.** The detector finds nothing on the cat and
coffee photos (`docs/samples/examples.jpg`) and stays silent on 99 of the 100
non-face crops below at the default threshold.

![Example detections](docs/samples/examples.jpg)

**Sanity check on tiny frontal crops** (`scripts/eval_lfw_subset.py`).
scikit-image ships 100 face crops from LFW and 100 non-face crops, all 25x25
grey pixels. Each is upscaled to 150 px and placed on a 300 px canvas.

| | Detection rate | False alarm rate |
|---|---|---|
| YOLOv8n-face, threshold 0.35 | 66% | 1% |
| YOLOv8n-face, threshold matched to the cascade's false alarms | 79% | 2% |
| LBP frontal-face cascade (classical baseline) | 96% | 2% |

ROC AUC for the model is 0.978. The classical cascade wins this test, and
that is the expected result: these crops are tiny, blurry, grey and cut tight
around the eyes and mouth, which is exactly what frontal cascades are trained
on, while YOLO learned faces with hair, ears and context in full photos. The
test says the model is weak on very low resolution, tightly cropped faces.
It says nothing about crowded scenes, profiles or occlusion, which is where a
CNN detector is meant to beat a cascade. That needs WIDER FACE.

### WIDER FACE (not run yet)

The script is ready but I could not download the dataset where this repo was
built. With the validation images and annotations from the
[official page](http://shuoyang1213.me/WIDERFACE/):

```bash
pip install -r requirements-torch.txt
python scripts/eval_widerface.py --root /path/to/widerface --min-size 10
```

It reports precision, recall, mAP@0.5 and mAP@0.5:0.95 with Ultralytics'
validator. This is COCO-style AP, not the official Easy / Medium / Hard
protocol, so compare it with other runs of this script rather than with paper tables.

## How it works

```
image (BGR) ─► letterbox: long side 640, pad to multiple of 32 (grey 114)
            ─► RGB, CHW, /255 ─► ONNX model ─► (1, 5, anchors): cx, cy, w, h, score
            ─► score ≥ conf ─► xywh → xyxy ─► NMS (IoU 0.5) ─► undo letterbox ─► faces
```

- `facedet/ops.py`: letterbox, decoding, NMS and box rescaling in NumPy, unit tested.
- `facedet/detector.py`: `FaceDetector`, with the `onnx` backend (default) and the `torch` backend that runs the original Ultralytics checkpoint as the reference.
- `facedet/visualize.py`: boxes, blur and pixelate.
- `facedet/api.py` and `facedet/static/index.html`: FastAPI service and the browser demo. The webcam view sends one downscaled frame at a time and draws the result on the live video.
- `facedet/cli.py`: `detect`, `video`, `serve`, `bench`, `export`.

The ONNX model is exported with dynamic height and width, which is what lets
non-square frames skip the padding. To re-export after retraining:
`facedet export --weights models/face_yolov8n.pt`.

## Project layout

```
facedet/          package: detector, ops, visualize, api, cli, static/index.html
web/              static browser demo (ONNX Runtime Web), deployed by vercel.json
models/           face_yolov8n.pt (Ultralytics checkpoint), face_yolov8n.onnx (exported)
scripts/          benchmark, parity, LFW check, WIDER FACE eval, training report, samples
tests/            49 Python tests: ops, detector, API, CLI, eval parsing, ONNX/PyTorch parity
                  (+ 4 JavaScript tests in web/facedet.test.mjs)
docs/             training curves, sample outputs, results/*.json
```

```bash
make test        # pytest and the JS tests (the parity test needs ultralytics)
make bench       # latency table
make samples     # re-render docs/samples
```

## Limitations

- Very small, low-resolution faces and crops cut tight to the face are often missed (see the LFW check).
- One class only: it finds faces, it does not recognise who they are.
- The accuracy figures above come from the training dataset's own validation split. A WIDER FACE run is the honest next step.

## License and credits

The model is fine-tuned from [Ultralytics YOLOv8n](https://github.com/ultralytics/ultralytics),
which is licensed under AGPL-3.0, so this project is AGPL-3.0 as well (see `LICENSE`).
Training data: a face detection dataset from Roboflow Universe (version 7).
Sample photos come from scikit-image's test data: the astronaut (NASA, public
domain) and the camera, cat and coffee photos (CC0).
