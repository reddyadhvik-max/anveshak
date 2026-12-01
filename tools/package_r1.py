"""Build the Round 1 submission zip: predictions CSV, checkpoint + config, code (with .git), docs PDFs, SHA256SUMS.
Re-run after every permanent change; it overwrites the zip.

  python -m tools.package_r1 --csv runs/submissions/r1_final3_g025.csv --weights runs/B_final3/weights/last.pt \
      --out %USERPROFILE%/Desktop/Anveshak_R1_submission.zip
"""
import argparse
import hashlib
import subprocess
import zipfile
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
DOCS = ["docs/submission/Anveshak_R1_deck.pdf", "docs/pdf/SUBMISSION_R1.pdf", "docs/pdf/METRICS_REPORT.pdf"]
CONFIGS = ["configs/postproc.yaml", "configs/yolo11-p2.yaml"]


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True, type=Path)
    ap.add_argument("--weights", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    a = ap.parse_args()
    dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=REPO, capture_output=True, text=True).stdout
    if dirty.strip():
        raise SystemExit(f"commit first, the code in the zip must match a commit:\n{dirty}")
    head = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=REPO, capture_output=True, text=True).stdout.strip()

    top = {"predictions_round1.csv": a.csv, "checkpoint/r1_final.pt": a.weights}
    top |= {f"checkpoint/{Path(c).name}": REPO / c for c in CONFIGS}
    top |= {Path(d).name: REPO / d for d in DOCS}
    for name, p in top.items():
        if not Path(p).is_file():
            raise SystemExit(f"missing {name}: {p}")
    sums = "".join(f"{sha256(p)}  {name}\n" for name, p in top.items())

    files = subprocess.run(["git", "ls-files"], cwd=REPO, capture_output=True, text=True).stdout.split()
    files += [str(p.relative_to(REPO)) for p in (REPO / ".git").rglob("*") if p.is_file()]
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(a.out, "w", zipfile.ZIP_DEFLATED) as z:
        for name, p in top.items():
            z.write(p, name)
        z.writestr("SHA256SUMS.txt", sums)
        z.writestr("VERSION.txt", f"code commit {head}\ncsv {a.csv.name}\nweights {a.weights}\n")
        for f in files:
            z.write(REPO / f, f"code/{f}")
    print(f"wrote {a.out} ({a.out.stat().st_size / 1e6:.1f} MB), code commit {head}, {len(files)} code files")
    print(sums, end="")


if __name__ == "__main__":
    main()
