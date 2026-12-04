"""Run the reference benchmarks of a commit of this checkout on one Modal H200, in Halo's Hopper image.

    modal run tools/modal_run.py --cmd "show inkling2-mini-sft-lora-1gpu"
    modal run tools/modal_run.py --ref 85b2d5569cf6 --cmd "run <row> --repeats 3 --out /vol/results/noise"

The image's own Halo at /workspace is never what runs: a bare clone of the checkout is mounted, ``--ref`` (default HEAD) is
cloned to /repo, and compare.py runs there, so only committed code is measured. ``--argv`` runs another program in
/repo instead of compare.py (a test, a profile), split as a shell would but started without one.
"""

import os
import shlex
import subprocess
import tempfile
from pathlib import Path

import modal

# The legacy Image Builder installs Modal's own aiohttp and typing_extensions over the image's, which breaks s3fs.
os.environ.setdefault("MODAL_IMAGE_BUILDER_VERSION", "2025.06")

BASE_COMMIT = "85b2d5569cf63d621ebe72243f0675e353854675"
MIN_DRIVER = 580
REPO = "/repo"
COMPARE = ["python", "scripts/benchmarks/reference/compare.py"]


def snapshot_git_dir() -> str:
    """A bare clone of this checkout's repository in a temporary directory: the live .git changes under a commit or a
    fetch while Modal uploads it, which fails the image build."""
    snapshot = tempfile.mkdtemp(prefix="halo-git-")
    subprocess.run(
        ["git", "clone", "-q", "--bare", "--no-hardlinks", str(Path(__file__).parents[1]), snapshot], check=True
    )
    return snapshot


image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper")
    .entrypoint([])
    .env(
        {
            "HF_HOME": "/vol/hf",
            "REF_ROOT": "/vol/results/root",
            "REF_BASE": BASE_COMMIT,
            "PYTHONPATH": REPO,
            "GIT_CONFIG_COUNT": "1",
            "GIT_CONFIG_KEY_0": "safe.directory",
            "GIT_CONFIG_VALUE_0": "*",
        }
    )
    .add_local_dir(snapshot_git_dir() if modal.is_local() else "/src.git", "/src.git")
)
app = modal.App("halo-reference", image=image)
results = modal.Volume.from_name("halo-results", create_if_missing=True, version=2)
hf_cache = modal.Volume.from_name("halo-hf-cache", create_if_missing=True, version=2)


@app.function(
    gpu="H200",
    volumes={"/vol/hf": hf_cache, "/vol/results": results},
    timeout=3 * 3600,
    retries=modal.Retries(max_retries=3, initial_delay=5.0),
)
def run_in_checkout(commit: str, argv: list[str]) -> int:
    query = ["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"]
    subprocess.run(query, check=True)
    name, driver = subprocess.run(query, capture_output=True, text=True, check=True).stdout.strip().split(", ")
    if int(driver.split(".")[0]) < MIN_DRIVER or "H200" not in name:
        raise SystemExit(f"need one H200 on NVIDIA driver R{MIN_DRIVER}+ (CUDA 13.2), got {name} on {driver}")
    subprocess.run(["rm", "-rf", REPO], check=True)
    subprocess.run(["git", "clone", "-q", "--no-hardlinks", "/src.git", REPO], check=True)
    subprocess.run(["git", "checkout", "-q", "--detach", commit], cwd=REPO, check=True)
    subprocess.run(["git", "log", "-1", "--oneline"], cwd=REPO, check=True)
    try:
        return subprocess.run(argv, cwd=REPO).returncode
    finally:
        results.commit()


@app.local_entrypoint()
def main(cmd: str = "", argv: str = "", ref: str = "HEAD") -> None:
    if bool(cmd) == bool(argv):
        raise SystemExit("pass exactly one of --cmd (compare.py arguments) or --argv (a program and its arguments)")
    commit = subprocess.run(["git", "rev-parse", f"{ref}^{{commit}}"], capture_output=True, text=True, check=True)
    if code := run_in_checkout.remote(commit.stdout.strip(), shlex.split(argv) or COMPARE + shlex.split(cmd)):
        raise SystemExit(code)
