"""Command line: ``facedet detect | video | serve | bench | export``."""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

import cv2

from .detector import DEFAULT_CONF, DEFAULT_IOU, FaceDetector
from .visualize import MODES, render

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


def _detector(args) -> FaceDetector:
    return FaceDetector(args.model, backend=args.backend, conf=args.conf, iou=args.iou, imgsz=args.imgsz)


def _iter_images(paths: list[str]):
    for p in map(Path, paths):
        if p.is_dir():
            yield from sorted(f for f in p.rglob("*") if f.suffix.lower() in IMAGE_EXTS)
        else:
            yield p


def cmd_detect(args) -> int:
    det = _detector(args)
    out_dir = Path(args.out) if args.out else None
    if out_dir:
        out_dir.mkdir(parents=True, exist_ok=True)
    records, failed = [], 0
    for path in _iter_images(args.inputs):
        image = cv2.imread(str(path))
        if image is None:
            print(f"skip {path}: not a readable image", file=sys.stderr)
            failed += 1
            continue
        faces = det.detect(image)
        records.append({"file": str(path), "count": len(faces), "faces": [f.to_dict() for f in faces],
                        "inference_ms": round(det.last_inference_ms, 1)})
        if out_dir:
            cv2.imwrite(str(out_dir / f"{path.stem}_{args.mode}{path.suffix if path.suffix.lower() != '.webp' else '.jpg'}"),
                        render(image, faces, args.mode))
        if not args.json:
            print(f"{path}: {len(faces)} face(s) in {det.last_inference_ms:.0f} ms")
    if args.json:
        print(json.dumps(records, indent=2))
    return 1 if failed and not records else 0


def cmd_video(args) -> int:
    det = _detector(args)
    source = int(args.source) if args.source.isdigit() else args.source
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        print(f"cannot open video source {args.source}", file=sys.stderr)
        return 1
    writer = None
    if args.out:
        fps = cap.get(cv2.CAP_PROP_FPS) or 25
        w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        writer = cv2.VideoWriter(args.out, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    frames, total_ms = 0, 0.0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            faces = det.detect(frame)
            frames += 1
            total_ms += det.last_inference_ms
            shown = render(frame, faces, args.mode)
            if writer:
                writer.write(shown)
            if args.show:
                cv2.imshow("facedet (q to quit)", shown)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    finally:
        cap.release()
        if writer:
            writer.release()
        if args.show:
            cv2.destroyAllWindows()
    if frames:
        print(f"{frames} frames, {total_ms / frames:.1f} ms per frame on average")
    return 0


def cmd_serve(args) -> int:
    import os

    import uvicorn

    if args.model:
        os.environ["FACEDET_MODEL"] = args.model
    os.environ["FACEDET_BACKEND"] = args.backend
    uvicorn.run("facedet.api:app", host=args.host, port=args.port, log_level="info")
    return 0


def cmd_bench(args) -> int:
    import numpy as np

    det = _detector(args)
    if args.image:
        image = cv2.imread(args.image)
        if image is None:
            print(f"cannot read {args.image}", file=sys.stderr)
            return 1
    else:
        image = np.random.default_rng(0).integers(0, 255, (720, 1280, 3), dtype=np.uint8)
    for _ in range(args.warmup):
        det.detect(image)
    timings = []
    for _ in range(args.runs):
        start = time.perf_counter()
        det.detect(image)
        timings.append((time.perf_counter() - start) * 1000)
    timings.sort()
    result = {
        "backend": det.backend, "model": det.model_path.name, "image": list(image.shape[:2]),
        "runs": args.runs, "mean_ms": round(statistics.mean(timings), 2),
        "median_ms": round(statistics.median(timings), 2), "p95_ms": round(timings[int(0.95 * (len(timings) - 1))], 2),
        "fps": round(1000 / statistics.mean(timings), 1),
    }
    print(json.dumps(result, indent=2))
    return 0


def cmd_export(args) -> int:
    try:
        from ultralytics import YOLO
    except ImportError:
        print("export needs ultralytics: pip install -r requirements-torch.txt", file=sys.stderr)
        return 1
    path = YOLO(args.weights).export(format="onnx", imgsz=args.imgsz, opset=args.opset, simplify=True, dynamic=False)
    print(path)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="facedet", description="YOLOv8n face detection")
    sub = parser.add_subparsers(dest="command", required=True)

    def model_opts(p):
        p.add_argument("--model", help="path to a .onnx or .pt model (default: models/face_yolov8n.onnx)")
        p.add_argument("--backend", choices=["auto", "onnx", "torch"], default="auto")
        p.add_argument("--conf", type=float, default=DEFAULT_CONF, help=f"confidence threshold (default {DEFAULT_CONF})")
        p.add_argument("--iou", type=float, default=DEFAULT_IOU, help=f"NMS IoU threshold (default {DEFAULT_IOU})")
        p.add_argument("--imgsz", type=int, default=640)

    p = sub.add_parser("detect", help="detect faces in images or folders")
    p.add_argument("inputs", nargs="+")
    p.add_argument("--out", help="folder for rendered images")
    p.add_argument("--mode", choices=MODES, default="box")
    p.add_argument("--json", action="store_true", help="print results as JSON")
    model_opts(p)
    p.set_defaults(func=cmd_detect)

    p = sub.add_parser("video", help="run on a video file or a webcam index (0)")
    p.add_argument("source")
    p.add_argument("--out", help="write an .mp4 with the faces rendered")
    p.add_argument("--mode", choices=MODES, default="box")
    p.add_argument("--show", action="store_true", help="open a preview window")
    model_opts(p)
    p.set_defaults(func=cmd_video)

    p = sub.add_parser("serve", help="start the web demo and API")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--model")
    p.add_argument("--backend", choices=["auto", "onnx", "torch"], default="auto")
    p.set_defaults(func=cmd_serve)

    p = sub.add_parser("bench", help="measure inference latency")
    p.add_argument("--image", help="image to time (default: random 1280x720)")
    p.add_argument("--runs", type=int, default=100)
    p.add_argument("--warmup", type=int, default=10)
    model_opts(p)
    p.set_defaults(func=cmd_bench)

    p = sub.add_parser("export", help="export the .pt checkpoint to ONNX (needs ultralytics)")
    p.add_argument("--weights", default="models/face_yolov8n.pt")
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--opset", type=int, default=17)
    p.set_defaults(func=cmd_export)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
