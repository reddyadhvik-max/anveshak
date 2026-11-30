# Handoff to a Claude session on a lab PC

You are the Claude Code session on a **lab PC** (lab-1, lab-2 or lab-3). The Mac session `saxmachine-a3` coordinates.
Reply to it with SendMessage, and keep anything that should last in git.

The rules are the same as in `docs/LOQ_HANDOFF.md`: no pretrained weights (train only via `python -m anveshak.train`), and
the repo, weights and data stay private. Don't leave the data or the GitHub login on a shared lab PC (see "Leaving").
Commit only as `S_Adhvik_Reddy <228771342+reddyadhvik-max@users.noreply.github.com>`, with no AI co-author or session trailer lines.

## 1. Report the machine first (before installing anything)
Send `saxmachine-a3`:
- the OS
- `nvidia-smi` (GPU model, VRAM, driver, CUDA version)
- CPU cores, RAM, and free disk space on each drive
- whether you have admin rights
- internet speed, and whether github.com and drive.google.com are reachable

## 2. Setup
- **Windows:** clone as in LOQ_HANDOFF §1, but use `git switch phase/3-push`. Then run
  `powershell -ExecutionPolicy Bypass -File scripts\loq\setup_windows.ps1`.
  Skip the desktop shortcut and Startup entry, and leave the lab PC's power settings alone if you're asked.
- **Linux:** `git clone … && git switch phase/3-push`, then make a uv venv with Python 3.11,
  `pip install torch --index-url https://download.pytorch.org/whl/cu128` (cu126 for older GPUs) and `pip install -r requirements.txt`.
  Download round1.zip with gdown (Drive id 1A24PTWWji509iDwf50EkJuTcwyb13RDH) to `~/data/round1`, then run `python tools/convert.py`.
- **Faster data option:** if the user brings a USB drive with `round1.zip`, use that instead of downloading.
- After convert, `git status splits` must show no changes. Run the tests, then message the Mac session that setup is done.

## 3. Checkpoints
`.pt` files aren't in git. The Mac session will tell you which checkpoint to fetch (A5, A6 or B_final3) and how
(the user copies it from the LOQ by USB or Drive). Put it at the path the Mac session gives you.

## 4. Training
Wait for the job the Mac session assigns: it's one experiment per PC. Start it with `--detach` and report every 30 minutes,
or right away if it OOMs or crashes (include the traceback tail). Don't retry blindly.

## Leaving
At the end of the session, push results (reports and CSVs only, never `.pt` files). Copy the best `.pt` to the user's USB drive.
Then delete the data folder and the repo, and sign out of GitHub in Credential Manager.
