"""Pre- and post-processing for a YOLOv8 detection head, in plain NumPy.

The exported ONNX graph takes a (1, 3, H, W) float image (H, W multiples of 32) in [0, 1] and
returns (1, 4 + num_classes, num_anchors): box centre x, centre y, width and
height in input pixels, followed by one sigmoid score per class. Everything
around that graph lives here: letterboxing, decoding, NMS and mapping boxes
back to the original image.
"""

from __future__ import annotations

import cv2
import numpy as np

PAD_COLOR = (114, 114, 114)  # the grey Ultralytics pads with during training


def letterbox(
    image: np.ndarray,
    size: int = 640,
    stride: int | None = None,
    color: tuple[int, int, int] = PAD_COLOR,
) -> tuple[np.ndarray, float, tuple[float, float]]:
    """Resize keeping the aspect ratio so the long side is `size`, then pad.

    With ``stride=None`` the result is a full `size` x `size` square (needed by
    fixed-shape models). With a stride (32 for YOLOv8) the short side is only
    padded up to the next multiple of it, so a 16:9 frame becomes 640x384
    instead of 640x640: same accuracy, about 40% less compute.

    Returns the padded image, the scale factor applied and the (x, y) padding
    added on the left and top, which `scale_boxes` needs to undo the mapping.
    """
    h, w = image.shape[:2]
    ratio = min(size / h, size / w)
    new_w, new_h = round(w * ratio), round(h * ratio)
    pad_x, pad_y = size - new_w, size - new_h
    if stride:
        pad_x, pad_y = pad_x % stride, pad_y % stride
    pad_x, pad_y = pad_x / 2, pad_y / 2

    if (w, h) != (new_w, new_h):
        image = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

    top, bottom = round(pad_y - 0.1), round(pad_y + 0.1)
    left, right = round(pad_x - 0.1), round(pad_x + 0.1)
    padded = cv2.copyMakeBorder(image, top, bottom, left, right, cv2.BORDER_CONSTANT, value=color)
    return padded, ratio, (left, top)


def to_input_tensor(
    image_bgr: np.ndarray, size: int = 640, stride: int | None = None
) -> tuple[np.ndarray, float, tuple[float, float]]:
    """BGR uint8 image -> (1, 3, H, W) float32 RGB tensor in [0, 1]."""
    padded, ratio, pad = letterbox(image_bgr, size, stride)
    tensor = padded[:, :, ::-1].transpose(2, 0, 1)  # BGR->RGB, HWC->CHW
    tensor = np.ascontiguousarray(tensor, dtype=np.float32) / 255.0
    return tensor[None], ratio, pad


def xywh_to_xyxy(boxes: np.ndarray) -> np.ndarray:
    out = np.empty_like(boxes)
    half_w, half_h = boxes[:, 2] / 2, boxes[:, 3] / 2
    out[:, 0] = boxes[:, 0] - half_w
    out[:, 1] = boxes[:, 1] - half_h
    out[:, 2] = boxes[:, 0] + half_w
    out[:, 3] = boxes[:, 1] + half_h
    return out


def box_iou(box: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    """IoU of one xyxy box against an (N, 4) array of xyxy boxes."""
    x1 = np.maximum(box[0], boxes[:, 0])
    y1 = np.maximum(box[1], boxes[:, 1])
    x2 = np.minimum(box[2], boxes[:, 2])
    y2 = np.minimum(box[3], boxes[:, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area = (box[2] - box[0]) * (box[3] - box[1])
    areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    return inter / np.maximum(area + areas - inter, 1e-9)


def nms(boxes: np.ndarray, scores: np.ndarray, iou_threshold: float) -> np.ndarray:
    """Greedy non-maximum suppression. Returns kept indices, best score first."""
    order = np.argsort(-scores, kind="stable")
    keep: list[int] = []
    while order.size:
        best, rest = order[0], order[1:]
        keep.append(int(best))
        if not rest.size:
            break
        order = rest[box_iou(boxes[best], boxes[rest]) <= iou_threshold]
    return np.asarray(keep, dtype=np.int64)


def decode(
    output: np.ndarray, conf_threshold: float, iou_threshold: float, max_det: int = 300
) -> tuple[np.ndarray, np.ndarray]:
    """Raw head output (1, 4 + nc, A) -> xyxy boxes and scores in input pixels.

    The model has a single class, so the class score is the confidence.
    For several classes this takes the best class per anchor.
    """
    pred = output[0].T  # (A, 4 + nc)
    scores = pred[:, 4:].max(axis=1)
    mask = scores >= conf_threshold
    if not mask.any():
        return np.zeros((0, 4), np.float32), np.zeros((0,), np.float32)

    boxes = xywh_to_xyxy(pred[mask, :4])
    scores = scores[mask]
    keep = nms(boxes, scores, iou_threshold)[:max_det]
    return boxes[keep], scores[keep]


def scale_boxes(
    boxes: np.ndarray, ratio: float, pad: tuple[float, float], image_shape: tuple[int, int]
) -> np.ndarray:
    """Undo the letterbox: input-pixel boxes -> original-image boxes, clipped."""
    out = boxes.copy()
    out[:, [0, 2]] -= pad[0]
    out[:, [1, 3]] -= pad[1]
    out /= ratio
    h, w = image_shape[:2]
    out[:, [0, 2]] = out[:, [0, 2]].clip(0, w)
    out[:, [1, 3]] = out[:, [1, 3]].clip(0, h)
    return out
