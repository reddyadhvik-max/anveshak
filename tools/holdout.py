"""Copy of a dataset yaml where some known classes are relabelled to the unknown slot (50), so a fine-tune learns
what "an object that isn't one of my classes" looks like (held-out-class training, ORE/OW-DETR style). Tried on 1 Dec
(HO1, A4 + 12 epochs): best proxy U-F1 0.091 vs 0.122 for A4, so it was not used. Kept as a documented negative result.

  python -m tools.holdout --data D:/data/round1/yolo/data_A.yaml --classes 22 16 11 6 3 2 --out D:/data/round1_ho

Images are hard-linked (same drive, no admin, no extra space); labels are rewritten. Repeated list lines (RFS) are kept.
"""
import argparse
import os
import shutil
from pathlib import Path

from anveshak.patch import UNK_SLOT


def remap(text, held):
    out = []
    for line in text.splitlines():
        p = line.split()
        if p and int(p[0]) in held:
            p[0] = str(UNK_SLOT)
        if p:
            out.append(" ".join(p))
    return "\n".join(out) + ("\n" if out else "")


def mirror(img, out, held, done):
    """img: .../<ds>/images/<t>.tif -> out/<ds>/images/<t>.tif (hard link) + out/<ds>/labels/<t>.txt (remapped)."""
    img = Path(img)
    dst = out / img.parent.parent.name / "images" / img.name
    if dst not in done:
        dst.parent.mkdir(parents=True, exist_ok=True)
        if not dst.exists():
            try:
                os.link(img, dst)
            except OSError:  # other drive or no hard-link support
                shutil.copy2(img, dst)
        src_lbl = img.parent.parent / "labels" / (img.stem + ".txt")
        lbl = dst.parent.parent / "labels" / (img.stem + ".txt")
        lbl.parent.mkdir(parents=True, exist_ok=True)
        lbl.write_text(remap(src_lbl.read_text(), held) if src_lbl.exists() else "")
        done.add(dst)
    return dst


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, type=Path)
    ap.add_argument("--classes", required=True, nargs="+", type=int, help="known class ids to relabel as unknown")
    ap.add_argument("--out", required=True, type=Path)
    a = ap.parse_args()
    held, out = set(a.classes), a.out.expanduser().resolve()
    assert UNK_SLOT not in held
    lines, done = a.data.read_text().splitlines(), set()
    new = []
    for line in lines:
        k, _, v = line.partition(":")
        if k in ("train", "val") and v.strip().endswith(".txt"):
            lst = Path(v.strip())
            imgs = [mirror(p, out, held, done) for p in lst.read_text().split()]
            dst = out / "yolo" / lst.name
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_text("".join(f"{p}\n" for p in imgs))
            line = f"{k}: {dst}"
        elif k == "path":
            line = f"path: {out / 'yolo'}"
        new.append(line)
    yml = out / "yolo" / f"{a.data.stem}_ho.yaml"
    yml.write_text("\n".join(new) + "\n")
    print(f"{len(done)} tiles, held-out classes {sorted(held)} -> slot {UNK_SLOT}; wrote {yml}")


if __name__ == "__main__":
    main()
