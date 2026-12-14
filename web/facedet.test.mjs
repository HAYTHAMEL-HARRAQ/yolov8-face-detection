// node --test web/
import test from "node:test";
import assert from "node:assert/strict";
import { letterboxParams, toTensorData, nms, decode, toImageFaces } from "./facedet.js";

test("letterbox pads to a multiple of 32 like the Python pipeline", () => {
  assert.deepEqual([letterboxParams(1280, 720).inW, letterboxParams(1280, 720).inH], [640, 384]);
  assert.deepEqual([letterboxParams(810, 1080).inW, letterboxParams(810, 1080).inH], [480, 640]);
  const sq = letterboxParams(1280, 720, 640, 0);
  assert.deepEqual([sq.inW, sq.inH, sq.top, sq.left], [640, 640, 140, 0]);
});

test("tensor is CHW RGB in [0, 1]", () => {
  const rgba = new Uint8ClampedArray([255, 0, 0, 255, 0, 255, 0, 255]);
  assert.deepEqual(Array.from(toTensorData(rgba, 2, 1)), [1, 0, 0, 1, 0, 0]);
});

test("nms keeps the best box and separate boxes", () => {
  const kept = nms([
    { box: [0, 0, 10, 10], score: 0.6 },
    { box: [1, 1, 11, 11], score: 0.9 },
    { box: [50, 50, 60, 60], score: 0.5 },
  ], 0.5);
  assert.deepEqual(kept.map((d) => d.score), [0.9, 0.5]);
});

test("decode thresholds, suppresses overlaps and maps back to the image", () => {
  // 4 anchors, channel-major: cx, cy, w, h, score
  const data = Float32Array.from([
    100, 102, 300, 400,
    100, 101, 300, 400,
    40, 40, 50, 10,
    40, 40, 50, 10,
    0.9, 0.8, 0.7, 0.1,
  ]);
  const dets = decode(data, [1, 5, 4], 0.25, 0.5);
  assert.equal(dets.length, 2);
  assert.ok(Math.abs(dets[0].score - 0.9) < 1e-6);
  const lb = { ratio: 0.5, left: 0, top: 20 };
  const [face] = toImageFaces(dets, lb, 1000, 1000);
  assert.deepEqual([face.x1, face.y1, face.x2, face.y2], [160, 120, 240, 200]);
});
