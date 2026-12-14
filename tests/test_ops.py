import numpy as np
import pytest

from facedet import ops


@pytest.mark.parametrize("h,w", [(480, 640), (720, 1280), (1000, 300), (640, 640), (37, 91)])
def test_letterbox_square(h, w):
    img = np.zeros((h, w, 3), np.uint8)
    out, ratio, (px, py) = ops.letterbox(img, 640)
    assert out.shape == (640, 640, 3)
    assert ratio == pytest.approx(min(640 / h, 640 / w))
    assert px >= 0 and py >= 0


@pytest.mark.parametrize("h,w,expected", [(720, 1280, (384, 640)), (480, 640, (480, 640)), (1080, 810, (640, 480))])
def test_letterbox_stride_pads_to_multiple_of_32(h, w, expected):
    out, _, _ = ops.letterbox(np.zeros((h, w, 3), np.uint8), 640, stride=32)
    assert out.shape[:2] == expected
    assert out.shape[0] % 32 == 0 and out.shape[1] % 32 == 0


def test_input_tensor_layout():
    img = np.zeros((100, 200, 3), np.uint8)
    img[..., 2] = 255  # pure red in BGR
    tensor, _, _ = ops.to_input_tensor(img, 640, stride=32)
    assert tensor.dtype == np.float32 and tensor.shape == (1, 3, 320, 640)
    assert tensor[0, 0].max() == pytest.approx(1.0)  # channel 0 is R after the swap
    assert tensor.max() <= 1.0


@pytest.mark.parametrize("stride", [None, 32])
def test_scale_boxes_inverts_letterbox(stride):
    h, w = 720, 1280
    _, ratio, pad = ops.letterbox(np.zeros((h, w, 3), np.uint8), 640, stride)
    original = np.array([[100.0, 50.0, 400.0, 300.0], [0.0, 0.0, 1280.0, 720.0]])
    in_model = original * ratio
    in_model[:, [0, 2]] += pad[0]
    in_model[:, [1, 3]] += pad[1]
    np.testing.assert_allclose(ops.scale_boxes(in_model, ratio, pad, (h, w)), original, atol=1e-6)


def test_scale_boxes_clips_to_image():
    boxes = np.array([[-10.0, -10.0, 700.0, 700.0]])
    out = ops.scale_boxes(boxes, 1.0, (0, 0), (600, 650))
    assert out.tolist() == [[0.0, 0.0, 650.0, 600.0]]


def test_xywh_to_xyxy():
    np.testing.assert_allclose(ops.xywh_to_xyxy(np.array([[50.0, 40.0, 20.0, 10.0]])), [[40, 35, 60, 45]])


def test_box_iou():
    box = np.array([0, 0, 10, 10.0])
    others = np.array([[0, 0, 10, 10], [5, 0, 15, 10], [20, 20, 30, 30.0]])
    np.testing.assert_allclose(ops.box_iou(box, others), [1.0, 1 / 3, 0.0])


def test_nms_keeps_best_and_separate_boxes():
    boxes = np.array([[0, 0, 10, 10], [1, 1, 11, 11], [50, 50, 60, 60], [0, 0, 10, 10.5]], float)
    scores = np.array([0.6, 0.9, 0.5, 0.3])
    keep = ops.nms(boxes, scores, 0.5)
    assert keep.tolist() == [1, 2]


def test_nms_empty():
    assert ops.nms(np.zeros((0, 4)), np.zeros(0), 0.5).size == 0


def test_decode_thresholds_and_nms():
    # 4 anchors: two overlapping faces, one weak, one separate
    raw = np.array([
        [100, 102, 300, 400],  # cx
        [100, 101, 300, 400],  # cy
        [40, 40, 50, 10],      # w
        [40, 40, 50, 10],      # h
        [0.9, 0.8, 0.7, 0.1],  # score
    ], np.float32)[None]
    boxes, scores = ops.decode(raw, conf_threshold=0.25, iou_threshold=0.5)
    assert scores.tolist() == pytest.approx([0.9, 0.7])
    np.testing.assert_allclose(boxes[0], [80, 80, 120, 120])


def test_decode_nothing_above_threshold():
    raw = np.zeros((1, 5, 10), np.float32)
    boxes, scores = ops.decode(raw, 0.25, 0.5)
    assert boxes.shape == (0, 4) and scores.shape == (0,)
