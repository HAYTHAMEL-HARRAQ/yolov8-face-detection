"""Evaluate on the WIDER FACE validation set (3,226 images, ~39k faces).

Download from the official page (http://shuoyang1213.me/WIDERFACE/):
  * WIDER_val.zip            -> WIDER_val/images/<event>/<file>.jpg
  * wider_face_split.zip     -> wider_face_split/wider_face_val_bbx_gt.txt

Then:

    python scripts/eval_widerface.py --root /data/widerface
    python scripts/eval_widerface.py --root /data/widerface --min-size 10 --limit 500

The script converts the ground truth to YOLO labels (images are symlinked, not
copied) and runs Ultralytics' validator, so the numbers are COCO-style
precision, recall, mAP@0.5 and mAP@0.5:0.95 for the single "face" class.

This is not the official WIDER FACE protocol (Easy / Medium / Hard AP with
"ignore" regions): faces below --min-size are dropped from the ground truth
instead of being ignored, and very small faces make the numbers look worse
than in papers that use the official MATLAB/Python evaluator.
Needs ultralytics: pip install -r requirements-torch.txt
"""

from __future__ import annotations

import argparse
import tempfile
from pathlib import Path

from _common import ROOT, save_json


def parse_gt(path: Path, min_size: float = 0.0, skip_invalid: bool = True) -> dict[str, list[tuple[float, ...]]]:
    """wider_face_val_bbx_gt.txt -> {relative image path: [(x, y, w, h), ...]}.

    Each record is a file name, a face count, then one line per face:
    x y w h blur expression illumination invalid occlusion pose.
    Images with no faces still carry one all-zero line.
    """
    lines = [ln.strip() for ln in path.read_text().splitlines()]
    out, i = {}, 0
    while i < len(lines):
        name = lines[i]
        if not name:
            i += 1
            continue
        count = int(lines[i + 1])
        rows = lines[i + 2 : i + 2 + max(count, 1)]
        boxes = []
        for row in rows[:count]:
            vals = [float(v) for v in row.split()[:10]]
            x, y, w, h = vals[:4]
            invalid = len(vals) > 7 and vals[7] == 1
            if w <= 0 or h <= 0 or (skip_invalid and invalid) or min(w, h) < min_size:
                continue
            boxes.append((x, y, w, h))
        out[name] = boxes
        i += 2 + max(count, 1)
    return out


def to_yolo_labels(boxes, width: int, height: int) -> str:
    rows = []
    for x, y, w, h in boxes:
        x2, y2 = min(x + w, width), min(y + h, height)
        x, y = max(x, 0), max(y, 0)
        if x2 <= x or y2 <= y:
            continue
        cx, cy = (x + x2) / 2 / width, (y + y2) / 2 / height
        rows.append(f"0 {cx:.6f} {cy:.6f} {(x2 - x) / width:.6f} {(y2 - y) / height:.6f}")
    return "\n".join(rows)


def build_dataset(root: Path, work: Path, min_size: float, limit: int | None) -> tuple[Path, int, int]:
    from PIL import Image

    gt = parse_gt(root / "wider_face_split" / "wider_face_val_bbx_gt.txt", min_size)
    images_dir, labels_dir = work / "images" / "val", work / "labels" / "val"
    images_dir.mkdir(parents=True)
    labels_dir.mkdir(parents=True)
    n_images = n_faces = 0
    for rel, boxes in sorted(gt.items())[:limit]:
        src = root / "WIDER_val" / "images" / rel
        if not src.exists():
            continue
        stem = rel.replace("/", "__").rsplit(".", 1)[0]
        (images_dir / f"{stem}.jpg").symlink_to(src.resolve())
        with Image.open(src) as im:
            w, h = im.size
        (labels_dir / f"{stem}.txt").write_text(to_yolo_labels(boxes, w, h))
        n_images, n_faces = n_images + 1, n_faces + len(boxes)
    yaml = work / "widerface.yaml"
    yaml.write_text(f"path: {work}\ntrain: images/val\nval: images/val\nnames:\n  0: face\n")
    return yaml, n_images, n_faces


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--root", required=True, type=Path, help="folder holding WIDER_val/ and wider_face_split/")
    ap.add_argument("--model", default=str(ROOT / "models" / "face_yolov8n.pt"))
    ap.add_argument("--min-size", type=float, default=0, help="drop ground-truth faces smaller than this (px)")
    ap.add_argument("--limit", type=int, help="only the first N images (sorted by path)")
    ap.add_argument("--imgsz", type=int, default=640)
    args = ap.parse_args()

    from ultralytics import YOLO

    with tempfile.TemporaryDirectory() as tmp:
        yaml, n_images, n_faces = build_dataset(args.root, Path(tmp), args.min_size, args.limit)
        if not n_images:
            raise SystemExit(f"no WIDER FACE images found under {args.root}")
        metrics = YOLO(args.model, task="detect").val(
            data=str(yaml), imgsz=args.imgsz, batch=16, conf=0.001, iou=0.6, plots=False, verbose=False
        )
        box = metrics.box
        save_json(f"widerface_val_min{int(args.min_size)}.json", {
            "dataset": "WIDER FACE validation",
            "images": n_images,
            "faces": n_faces,
            "min_face_size_px": args.min_size,
            "imgsz": args.imgsz,
            "precision": round(float(box.mp), 4),
            "recall": round(float(box.mr), 4),
            "mAP50": round(float(box.map50), 4),
            "mAP50_95": round(float(box.map), 4),
            "protocol": "Ultralytics val (COCO-style AP), not the official Easy/Medium/Hard evaluator",
        })


if __name__ == "__main__":
    main()
