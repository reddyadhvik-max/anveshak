from tools.holdout import mirror, remap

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
