"""Known rows from one CSV, unknown rows from another, then the conflict rule and the usual CSV writer.
Lets the strongest known-class model and the best unknown model each do one job (stronger bases absorb unknowns).

  python tools/merge_unknown.py --known runs/eval/k_raw.csv --unknown runs/eval/u_raw.csv --tiles T.csv --out merged.csv

Inputs should be written with infer.py --raw, so no conflict decisions were taken before the merge.
"""
import argparse
import csv

from tools.make_csv import validate, write_csv
from tools.oe_score import UNKNOWN, apply_conflict_rule


def read(path, keep_unknown):
    for r in csv.DictReader(open(path, encoding="utf-8")):
        if (r["class_name"] == UNKNOWN) == keep_unknown:
            yield r


def merge(known_csv, unknown_csv):
    rows = []
    for r in [*read(known_csv, False), *read(unknown_csv, True)]:
        rows.append({"tile": r["image_id"], "label": r["class_name"], "score": float(r["score"]),
                     "box": [float(r[k]) for k in ("xmin", "ymin", "xmax", "ymax")], "row": len(rows)})
    return apply_conflict_rule(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--known", required=True)
    ap.add_argument("--unknown", required=True)
    ap.add_argument("--tiles", required=True, help="tiles.csv (tile_id,width,height)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--validator")
    ap.add_argument("--classes", nargs="*", default=[])
    a = ap.parse_args()
    sizes = {r["tile_id"]: (float(r["width"]), float(r["height"])) for r in csv.DictReader(open(a.tiles, encoding="utf-8"))}
    rows = merge(a.known, a.unknown)
    n = write_csv(((r["tile"], r["label"], r["score"], *r["box"]) for r in rows), a.out, sizes)
    print(f"wrote {n} rows to {a.out}")
    if a.validator:
        validate(a.out, a.validator, a.tiles, a.classes)


if __name__ == "__main__":
    main()
