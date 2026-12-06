"""Run the reference benchmarks of a commit of this checkout on one Modal GPU, in Halo's image for it: an H200 unless
``MODAL_RUN_GPU`` names another type (H100, B200, B300).

    modal run tools/modal_run.py --cmd "show inkling2-mini-sft-lora-1gpu"
    modal run tools/modal_run.py --ref 85b2d5569cf6 --cmd "run <row> --repeats 3 --out /vol/results/noise"
    modal run --detach tools/modal_run.py --detach --cmd "run <row> --repeats 3 --out /vol/results/row"

The image's own Halo at /workspace is never what runs: a git bundle of the checkout is mounted, ``--ref`` (default HEAD) is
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
# Read again inside the container, where the image's environment carries it.
GPU = os.environ.get("MODAL_RUN_GPU", "H200")
IMAGE_TAG = "blackwell" if GPU.startswith("B") else "hopper"
REPO = "/repo"
BUNDLE = "/checkout.bundle"
COMPARE = ["python", "scripts/benchmarks/reference/compare.py"]


def bundle_checkout() -> str:
    """Every ref of this checkout's repository as one git bundle in a temporary directory: the live .git changes under
    a commit or a fetch while Modal uploads it, and an upload of a bare clone drops its empty refs directories."""
    bundle = str(Path(tempfile.mkdtemp(prefix="halo-git-")) / "checkout.bundle")
    subprocess.run(["git", "bundle", "create", "-q", bundle, "--all"], cwd=Path(__file__).parent, check=True)
    return bundle


image = (
    modal.Image.from_registry(f"public.ecr.aws/whitecircle/halo:{IMAGE_TAG}")
    .entrypoint([])
    .env(
        {
            "MODAL_RUN_GPU": GPU,
            "HF_HOME": "/vol/hf",
            "REF_ROOT": "/vol/results/root",
            "REF_BASE": BASE_COMMIT,
            "PYTHONPATH": REPO,
            "GIT_CONFIG_COUNT": "1",
            "GIT_CONFIG_KEY_0": "safe.directory",
            "GIT_CONFIG_VALUE_0": "*",
        }
    )
    .add_local_file(bundle_checkout() if modal.is_local() else BUNDLE, BUNDLE)
)
app = modal.App("halo-reference", image=image)
results = modal.Volume.from_name("halo-results", create_if_missing=True, version=2)
hf_cache = modal.Volume.from_name("halo-hf-cache", create_if_missing=True, version=2)


@app.function(
    gpu=GPU,
    volumes={"/vol/hf": hf_cache, "/vol/results": results},
    # A full row is one run in one container: a restarted one reads back none of the launches made before it.
    timeout=10 * 3600,
    retries=modal.Retries(max_retries=1, initial_delay=5.0),
)
def run_in_checkout(commit: str, argv: list[str]) -> int:
    query = ["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"]
    subprocess.run(query, check=True)
    name, driver = subprocess.run(query, capture_output=True, text=True, check=True).stdout.strip().split(", ")
    if int(driver.split(".")[0]) < MIN_DRIVER or GPU not in name:
        raise SystemExit(f"need one {GPU} on NVIDIA driver R{MIN_DRIVER}+ (CUDA 13.2), got {name} on {driver}")
    subprocess.run(["rm", "-rf", REPO], check=True)
    subprocess.run(["git", "clone", "-q", BUNDLE, REPO], check=True)
    subprocess.run(["git", "checkout", "-q", "--detach", commit], cwd=REPO, check=True)
    subprocess.run(["git", "log", "-1", "--oneline"], cwd=REPO, check=True)
    try:
        return subprocess.run(argv, cwd=REPO).returncode
    finally:
        results.commit()


@app.local_entrypoint()
def main(cmd: str = "", argv: str = "", ref: str = "HEAD", detach: bool = False) -> None:
    if bool(cmd) == bool(argv):
        raise SystemExit("pass exactly one of --cmd (compare.py arguments) or --argv (a program and its arguments)")
    commit = subprocess.run(["git", "rev-parse", f"{ref}^{{commit}}"], capture_output=True, text=True, check=True)
    args = (commit.stdout.strip(), shlex.split(argv) or COMPARE + shlex.split(cmd))
    if detach:
        # A spawned call outlives this client; a `.remote()` call is cancelled when the client loses its connection.
        call = run_in_checkout.spawn(*args)
        raise SystemExit(f"started {call.object_id}: follow it with `modal app logs`, results are on halo-results")
    if code := run_in_checkout.remote(*args):
        raise SystemExit(code)
