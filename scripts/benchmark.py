"""CPU latency of both backends, end to end (letterbox + model + NMS).

    python scripts/benchmark.py            # onnx, plus torch if ultralytics is installed
"""

import os
import platform
import statistics
import time

import numpy as np

from _common import save_json
from facedet import FaceDetector

SIZES = {"640x480": (480, 640), "1280x720": (720, 1280), "1920x1080": (1080, 1920)}
WARMUP, RUNS = 10, 100


def cpu_name() -> str:
    try:
        for line in open("/proc/cpuinfo"):
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


def time_backend(backend: str) -> dict:
    det = FaceDetector(backend=backend)
    rng = np.random.default_rng(0)
    out = {}
    for name, (h, w) in SIZES.items():
        image = rng.integers(0, 255, (h, w, 3), dtype=np.uint8)
        for _ in range(WARMUP):
            det.detect(image)
        t = []
        for _ in range(RUNS):
            start = time.perf_counter()
            det.detect(image)
            t.append((time.perf_counter() - start) * 1000)
        t.sort()
        out[name] = {"median_ms": round(statistics.median(t), 1), "p95_ms": round(t[int(0.95 * (RUNS - 1))], 1),
                     "fps": round(1000 / statistics.mean(t), 1)}
    return out


def main() -> None:
    results = {"cpu": cpu_name(), "logical_cores": os.cpu_count(), "runs": RUNS, "backends": {}}
    results["backends"]["onnx"] = time_backend("onnx")
    try:
        import ultralytics  # noqa: F401
        results["backends"]["torch"] = time_backend("torch")
    except ImportError:
        print("ultralytics not installed: skipping the torch backend")
    save_json("speed_cpu.json", results)


if __name__ == "__main__":
    main()
