from eval_widerface import parse_gt, to_yolo_labels


def test_parse_wider_gt(tmp_path):
    gt = tmp_path / "gt.txt"
    gt.write_text(
        "0--Parade/a.jpg\n3\n"
        "10 20 30 40 0 0 0 0 0 0\n"
        "5 5 4 4 2 0 0 0 0 0\n"      # tiny face
        "50 50 20 20 0 0 0 1 0 0\n"  # marked invalid
        "1--Handshaking/b.jpg\n0\n0 0 0 0 0 0 0 0 0 0\n"
        "2--Demo/c.jpg\n1\n100 100 0 10 0 0 0 0 0 0\n"  # zero width
    )
    out = parse_gt(gt, min_size=10)
    assert out == {"0--Parade/a.jpg": [(10, 20, 30, 40)], "1--Handshaking/b.jpg": [], "2--Demo/c.jpg": []}
    assert len(parse_gt(gt)["0--Parade/a.jpg"]) == 2
    assert len(parse_gt(gt, skip_invalid=False)["0--Parade/a.jpg"]) == 3


def test_yolo_labels_are_normalised_and_clipped():
    rows = to_yolo_labels([(0, 0, 50, 100), (90, 90, 20, 20)], width=100, height=200).splitlines()
    assert rows[0] == "0 0.250000 0.250000 0.500000 0.500000"
    assert rows[1] == "0 0.950000 0.500000 0.100000 0.100000"  # clipped to the right edge
