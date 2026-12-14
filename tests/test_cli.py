import json

import cv2

from facedet.cli import main


def test_detect_json_and_render(tmp_path, astronaut, coffee, capsys):
    cv2.imwrite(str(tmp_path / "astro.png"), astronaut)
    cv2.imwrite(str(tmp_path / "coffee.jpg"), coffee)
    (tmp_path / "notes.txt").write_text("not an image")
    out = tmp_path / "out"

    assert main(["detect", str(tmp_path), "--json", "--out", str(out), "--mode", "pixelate"]) == 0
    records = {r["file"].split("/")[-1]: r for r in json.loads(capsys.readouterr().out)}
    assert records["astro.png"]["count"] == 1
    assert records["coffee.jpg"]["count"] == 0
    assert (out / "astro_pixelate.png").exists()


def test_bench_runs(capsys):
    assert main(["bench", "--runs", "3", "--warmup", "1"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["backend"] == "onnx" and result["median_ms"] > 0
