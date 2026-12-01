import csv

from tools.holdout import mirror, remap
from tools.merge_unknown import merge

HDR = ["image_id", "class_name", "score", "xmin", "ymin", "xmax", "ymax"]


def test_remap_only_held_classes():
    assert remap("3 0.5 0.5 0.1 0.1\n7 0.2 0.2 0.1 0.1\n", {3}) == "50 0.5 0.5 0.1 0.1\n7 0.2 0.2 0.1 0.1\n"
    assert remap("", {3}) == ""


def test_mirror_links_image_and_rewrites_label(tmp_path):
    src = tmp_path / "round1" / "dataset_A"
    (src / "images").mkdir(parents=True)
    (src / "labels").mkdir()
    (src / "images" / "t1.tif").write_bytes(b"img")
    (src / "labels" / "t1.txt").write_text("2 0.5 0.5 0.1 0.1\n")
    out = tmp_path / "ho"
    dst = mirror(src / "images" / "t1.tif", out, {2}, set())
    assert dst == out / "dataset_A" / "images" / "t1.tif" and dst.read_bytes() == b"img"
    assert (out / "dataset_A" / "labels" / "t1.txt").read_text() == "50 0.5 0.5 0.1 0.1\n"


def _csv(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(HDR)
        w.writerows(rows)


def test_merge_takes_known_from_one_unknown_from_other(tmp_path):
    k, u = tmp_path / "k.csv", tmp_path / "u.csv"
    _csv(k, [["t", "car", 0.9, 0, 0, 10, 10], ["t", "unknown", 0.8, 50, 50, 60, 60]])
    _csv(u, [["t", "car", 0.99, 20, 20, 30, 30], ["t", "unknown", 0.5, 0, 0, 10, 10], ["t", "unknown", 0.4, 70, 70, 80, 80]])
    rows = merge(k, u)
    got = sorted((r["label"], r["box"][0]) for r in rows)
    # known car kept, the u-file car and the k-file unknown ignored, the overlapping unknown loses the conflict
    assert got == [("car", 0.0), ("unknown", 70.0)]
