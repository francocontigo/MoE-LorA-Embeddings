"""Run one run.py command on a Kaggle GPU kernel.

Kaggle runner (script kernel, GPU and internet on, the cache dataset
attached): clones the repo at COMMIT, restores cache/ from the dataset,
runs one run.py command under a wall-clock budget and always leaves the
changed cache files, the adapters and runs/*.json in
/kaggle/working/out, also when the command fails or runs out of budget.
Teacher scores are committed to sqlite every 2048 pairs, so the next run
resumes where this one stopped.

COMMIT is the repo commit the numbers will point to, COMMAND the
arguments after "uv run python", and BUDGET_S the wall-clock budget,
which stops and saves well before the 12 h session limit. All three are
edited by hand per kernel.

The cache source is the attached dataset (the input directory holding
*.sqlite). It is copied because /kaggle/input is read-only and sqlite
must write, and the copies of the read-only input files are made
writable.

Out of budget, the command gets SIGINT: python unwinds with
KeyboardInterrupt and sqlite drops the open transaction. This path has
not run for real yet; every run so far ended on its own. The process
group is then killed (uv and the python under it) so nothing may still
write the cache. The final nvidia-smi runs without check, since a
failure there must not lose the output.

Only cache files this run wrote or changed, and any journal, are copied
out. Each sqlite file gets a read-only integrity check: a hot journal is
reported here and recovered where both files are opened. The repo clone
is removed because everything left in /kaggle/working becomes the kernel
output, and exit code 124 (out of budget) counts as success, being a
normal, resumable stop.
"""

import glob
import os
import shutil
import signal
import sqlite3
import subprocess
import sys

COMMIT = "REPLACE_COMMIT"
COMMAND = ["run.py", "REPLACE_COMMAND"]
BUDGET_S = 3 * 3600
REPO, OUT = "/kaggle/working/repo", "/kaggle/working/out"


def sh(*args, **kw):
    """Print and run a command, raising on a non-zero exit."""
    print("+", *args, flush=True)
    return subprocess.run(args, check=True, **kw)


sh(
    "git",
    "clone",
    "-q",
    "https://github.com/francocontigo/MoE-LorA-Embeddings",
    REPO,
)
sh("git", "checkout", "-q", COMMIT, cwd=REPO)
src = [
    p
    for p in glob.glob("/kaggle/input/**/", recursive=True)
    if glob.glob(p + "*.sqlite")
][0]
shutil.copytree(src, f"{REPO}/cache")
sh("chmod", "-R", "u+w", f"{REPO}/cache")
before = {
    p: os.path.getmtime(p)
    for p in glob.glob(f"{REPO}/cache/**", recursive=True)
}
sh("pip", "install", "-q", "uv")
sh("uv", "sync", "--frozen", cwd=REPO)
sh("nvidia-smi")
GPU_MEM = [
    "nvidia-smi",
    "--query-gpu=memory.used,memory.total",
    "--format=csv",
]
sh(*GPU_MEM)

proc = subprocess.Popen(
    ["uv", "run", "python", *COMMAND],
    cwd=REPO,
    start_new_session=True,
    env={**os.environ, "PYTHONUNBUFFERED": "1"},
)
try:
    code = proc.wait(timeout=BUDGET_S)
except subprocess.TimeoutExpired:
    os.killpg(proc.pid, signal.SIGINT)
    try:
        proc.wait(timeout=120)
    except subprocess.TimeoutExpired:
        pass
    code = 124
try:
    os.killpg(proc.pid, signal.SIGKILL)
except ProcessLookupError:
    pass
proc.wait()
print("command exit code:", code, flush=True)
subprocess.run(GPU_MEM)

os.makedirs(f"{OUT}/cache", exist_ok=True)
for p in glob.glob(f"{REPO}/cache/**", recursive=True):
    if os.path.isfile(p) and (
        before.get(p) != os.path.getmtime(p)
        or p.endswith(("-journal", "-wal"))
    ):
        if p.endswith(".sqlite"):
            try:
                print(
                    p,
                    "integrity_check:",
                    sqlite3.connect(f"file:{p}?mode=ro", uri=True)
                    .execute("PRAGMA integrity_check")
                    .fetchall(),
                    flush=True,
                )
            except sqlite3.Error as e:
                print(p, "integrity_check failed:", e, flush=True)
        dst = os.path.join(OUT, os.path.relpath(p, REPO))
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        shutil.copy2(p, dst)
shutil.copytree(f"{REPO}/runs", f"{OUT}/runs")
shutil.rmtree(REPO)
print(sorted(glob.glob(f"{OUT}/**", recursive=True)), flush=True)
sys.exit(0 if code in (0, 124) else code)
