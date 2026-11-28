"""Kaggle runner (script kernel, GPU and internet on, the cache dataset attached): clones the repo
at COMMIT, restores cache/ from the dataset, runs one run.py command under a wall-clock budget
and always leaves the changed cache files, the adapters and runs/*.json in /kaggle/working/out,
also when the command fails or runs out of budget. Teacher scores are committed to sqlite every
2048 pairs, so the next run resumes where this one stopped."""
import glob
import os
import shutil
import signal
import subprocess
import sys

COMMIT = "REPLACE_COMMIT"  # the repo commit the numbers will point to
COMMAND = ["run.py", "REPLACE_COMMAND"]  # arguments after "uv run python"
BUDGET_S = 3 * 3600  # stop and save well before the 12 h session limit
REPO, OUT = "/kaggle/working/repo", "/kaggle/working/out"


def sh(*args, **kw):
    print("+", *args, flush=True)
    return subprocess.run(args, check=True, **kw)


sh("git", "clone", "-q", "https://github.com/francocontigo/MoE-LorA-Embeddings", REPO)
sh("git", "checkout", "-q", COMMIT, cwd=REPO)
src = [p for p in glob.glob("/kaggle/input/**/", recursive=True) if glob.glob(p + "*.sqlite")][0]  # the attached cache dataset
shutil.copytree(src, f"{REPO}/cache")  # /kaggle/input is read-only and sqlite must write
sh("chmod", "-R", "u+w", f"{REPO}/cache")  # copies of read-only input files
before = {p: os.path.getmtime(p) for p in glob.glob(f"{REPO}/cache/**", recursive=True)}
sh("pip", "install", "-q", "uv")
sh("uv", "sync", "--frozen", cwd=REPO)
sh("nvidia-smi")

proc = subprocess.Popen(["uv", "run", "python", *COMMAND], cwd=REPO, start_new_session=True,
                        env={**os.environ, "PYTHONUNBUFFERED": "1"})
try:
    code = proc.wait(timeout=BUDGET_S)
except subprocess.TimeoutExpired:
    # ponytail: this out-of-budget path has not run for real yet; every run so far ended on its own
    os.killpg(proc.pid, signal.SIGKILL)  # uv and the python under it: nothing may still write the cache
    proc.wait()
    code = 124
print("command exit code:", code, flush=True)

os.makedirs(f"{OUT}/cache", exist_ok=True)
for p in glob.glob(f"{REPO}/cache/**", recursive=True):  # only what this run wrote or changed
    if os.path.isfile(p) and before.get(p) != os.path.getmtime(p):
        dst = os.path.join(OUT, os.path.relpath(p, REPO))
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        shutil.copy2(p, dst)
shutil.copytree(f"{REPO}/runs", f"{OUT}/runs")
shutil.rmtree(REPO)  # everything left in /kaggle/working becomes the kernel output
print(sorted(glob.glob(f"{OUT}/**", recursive=True)), flush=True)
sys.exit(0 if code in (0, 124) else code)  # out of budget is a normal, resumable stop
