"""Agent-memory jobs on one Modal GPU (an H200 unless AM_GPU names another): LoRA SFT in Halo's image, the writer on vLLM
for the eval and for sampling, the reader's server check. Code runs at --ref from a bundle cloned to /repo.

    modal run tools/agent_memory_modal.py --cmd sft --config examples/sft/ministral3/ministral3-8b-memory-lora.yaml
    modal run --detach tools/agent_memory_modal.py --detach --cmd serve-eval --adapter checkpoints/<run>/checkpoint-200
"""

# ruff: noqa: T201 - a command-line tool: printing is its interface.
import json
import os
import shlex
import shutil
import subprocess
import tempfile
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path
from typing import NoReturn

import modal

# The legacy Image Builder installs Modal's own aiohttp and typing_extensions over the image's, which breaks s3fs.
os.environ.setdefault("MODAL_IMAGE_BUILDER_VERSION", "2025.06")

# Read again inside the container, where the image's environment carries it.
GPU = os.environ.get("AM_GPU", "H200")
HALO_TAG = "blackwell" if GPU.startswith("B") else "hopper"
WRITER = "mistralai/Ministral-3-8B-Instruct-2512-BF16"
READER = "Qwen/Qwen4-35B-A3B-FP8"
ADAPTER_NAME = "memory"
REPO = "/repo"
BUNDLE = "/checkout.bundle"
AM = Path("/vol/am")
HF = "/vol/hf"
SERVER = "http://127.0.0.1:8000"
# The HF route renders with the release's chat_template.jinja, as the trainer does, and maps PEFT's key names. It
# applies no llama-4 query scale, which starts at position 16,384, so the window stops there.
WRITER_SERVE = [
    "vllm", "serve", WRITER,
    "--config-format", "hf", "--load-format", "hf", "--tokenizer-mode", "hf",
    "--max-model-len", "16384",
]  # fmt: skip
# The H200 recipe of recipes.vllm.ai/Qwen/Qwen4-35B-A3B, text only, without MTP and with a 32k window.
READER_SERVE = [
    "vllm", "serve", READER,
    "--trust-remote-code", "--enable-prefix-caching", "--tensor-parallel-size", "1",
    "--max-model-len", "32768", "--disable-flashinfer-autotune",
    "--kv-cache-dtype", "nvfp4", "--attention-config.indexer_kv_dtype", "fp8",
    "--reasoning-parser", "qwen4", "--language-model-only",
]  # fmt: skip


def bundle_checkout() -> tuple[str, str]:
    """Every ref of this checkout's repository as one git bundle in a temporary directory, and the HEAD commit the
    bundle holds: the live .git changes under a commit or a fetch while Modal uploads it."""
    here = Path(__file__).parent
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=here, capture_output=True, text=True, check=True).stdout
    bundle = str(Path(tempfile.mkdtemp(prefix="am-git-")) / "checkout.bundle")
    subprocess.run(["git", "bundle", "create", "-q", bundle, "--all"], cwd=here, check=True)
    return bundle, head.strip()


CHECKOUT_ENV = {"GIT_CONFIG_COUNT": "1", "GIT_CONFIG_KEY_0": "safe.directory", "GIT_CONFIG_VALUE_0": "*"}
# HEAD is read when the bundle is made: a commit made while the images build would be missing from the bundle.
bundle_path, bundled_head = bundle_checkout() if modal.is_local() else (BUNDLE, "")
modal_install = f"python3 -m pip install --no-cache-dir 'modal=={modal.__version__}'"
# Modal reads the image's Python version through `python`; the vLLM images name their interpreter only `python3`.
link_python = 'command -v python || ln -s "$(command -v python3)" /usr/local/bin/python'

halo_image = (
    # Pinned to the release base_commit is on: the moving tag follows the competition branch to 1.3.1.
    modal.Image.from_registry(f"public.ecr.aws/whitecircle/halo:{HALO_TAG}-1.3.0")
    .entrypoint([])
    .env(
        {
            **CHECKOUT_ENV,
            "AM_GPU": GPU,
            "PYTHONPATH": REPO,
            "HF_HOME": HF,
            "HALO_DATA_ROOT": str(AM),
            "TMPDIR": str(AM / "tmp"),
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        }
    )
    .add_local_file(bundle_path, BUNDLE)
)
# Halo's sitecustomize comes first on the image's PYTHONPATH, so Modal's own never runs and its startup misses
# grpclib unless the client is installed into the image (human-docs/modal.md, "Serving with vLLM").
vllm_image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0")
    .entrypoint([])
    .run_commands(link_python, modal_install)
    .env({**CHECKOUT_ENV, "AM_GPU": GPU, "HF_HOME": HF, "VLLM_SERVER_DEV_MODE": "0"})
    .add_local_file(bundle_path, BUNDLE)
)
reader_image = (
    modal.Image.from_registry("vllm/vllm-openai:qwen4")
    .entrypoint([])
    .run_commands(
        link_python,
        modal_install + " --break-system-packages",
        "command -v git || (apt-get update -q && apt-get install -y -q git)",
    )
    .env({**CHECKOUT_ENV, "AM_GPU": GPU, "HF_HOME": HF, "VLLM_USE_RUST_FRONTEND": "1"})
    .add_local_file(bundle_path, BUNDLE)
)

# The full-cuda tag of llama.cpp build 13186, the first build checked to convert ministral3; the tag itself moves.
LLAMA_IMAGE = "ghcr.io/ggml-org/llama.cpp@sha256:951c6e9a2c8a1dc141700faa81be035e054198c07d57a1954af53ccf0e1728c0"
LLAMA_CONTEXT = 16384
LLAMA_SLOTS = 16
llama_image = (
    modal.Image.from_registry(LLAMA_IMAGE)
    .entrypoint([])
    .run_commands(
        link_python,
        modal_install + " --break-system-packages",
        "command -v git || (apt-get update -q && apt-get install -y -q git)",
    )
    .env({**CHECKOUT_ENV, "AM_GPU": GPU, "HF_HOME": HF})
    .add_local_file(bundle_path, BUNDLE)
)

# mistral.rs 0.9.5's CUDA 13 build for Hopper, pinned to the release tag.
MISTRALRS_IMAGE = "ghcr.io/ericlbuehler/mistral.rs:cuda130-sm90-0.9.5"
mistralrs_image = (
    modal.Image.from_registry(MISTRALRS_IMAGE, add_python="3.12")
    .entrypoint([])
    .apt_install("git")
    .pip_install("huggingface_hub", "jinja2", "transformers==4.57.6")
    .env({**CHECKOUT_ENV, "AM_GPU": GPU, "HF_HOME": HF})
    .add_local_file(bundle_path, BUNDLE)
)

app = modal.App("agent-memory")
am_volume = modal.Volume.from_name("agent-memory", create_if_missing=True, version=2)
hf_volume = modal.Volume.from_name("halo-hf-cache", create_if_missing=True, version=2)
volumes = {str(AM): am_volume, HF: hf_volume}
keys = modal.Secret.from_name("agent-memory-keys")


def on_volume(path: str) -> Path:
    """A path on the agent-memory volume, given relative to its root or as an absolute path under it."""
    # The mount point is itself a link, so both sides resolve before the containment check.
    resolved = (AM / path).resolve()
    if not resolved.is_relative_to(AM.resolve()):
        raise SystemExit(f"{path} is not on the agent-memory volume ({AM})")
    return resolved


def prepare(commit: str | None) -> float:
    """Print the GPU, make the volume's scratch folders and, given a commit, clone it to /repo. Returns the start time."""
    start = time.monotonic()
    if shutil.which("nvidia-smi"):
        query = ["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"]
        print("gpu:", subprocess.run(query, capture_output=True, text=True, check=True).stdout.strip(), flush=True)
    for sub in ("tmp", "checkpoints", "results", "runs"):
        (AM / sub).mkdir(parents=True, exist_ok=True)
    if commit:
        subprocess.run(["rm", "-rf", REPO], check=True)
        subprocess.run(["git", "clone", "-q", BUNDLE, REPO], check=True)
        subprocess.run(["git", "checkout", "-q", "--detach", commit], cwd=REPO, check=True)
        subprocess.run(["git", "log", "-1", "--oneline"], cwd=REPO, check=True)
    return start


def report_wall(start: float) -> None:
    print(f"wall time in the function: {time.monotonic() - start:.0f} s", flush=True)


def post_json(path: str, payload: dict, timeout: float = 1800) -> dict:
    request = urllib.request.Request(
        SERVER + path, data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read())


class Server:
    """A model server on port 8000, started on enter and stopped on exit; enter returns once /health answers 200."""

    def __init__(self, argv: list[str], startup_timeout: float = 3600):
        self.argv = argv
        self.startup_timeout = startup_timeout
        self.log = Path(tempfile.mkdtemp()) / "vllm.log"

    def __enter__(self) -> "Server":
        print("serving:", shlex.join(self.argv), flush=True)
        start = time.monotonic()
        self.process = subprocess.Popen(self.argv, stdout=self.log.open("w"), stderr=subprocess.STDOUT)
        while time.monotonic() - start < self.startup_timeout:
            if self.process.poll() is not None:
                self.fail(f"the server exited with {self.process.returncode} before it was healthy")
            try:
                with urllib.request.urlopen(SERVER + "/health", timeout=5) as response:
                    if response.status == 200:
                        print(f"healthy after {time.monotonic() - start:.0f} s", flush=True)
                        return self
            except (urllib.error.URLError, ConnectionError, TimeoutError):
                pass
            time.sleep(5)
        return self.fail(f"the server is not healthy after {self.startup_timeout:.0f} s")

    def fail(self, message: str) -> NoReturn:
        self.stop()
        print("".join(self.log.read_text(errors="replace").splitlines(keepends=True)[-80:]), flush=True)
        raise SystemExit(message)

    def stop(self) -> None:
        if self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=60)
            except subprocess.TimeoutExpired:
                self.process.kill()

    def __exit__(self, exc_type: object, *exc: object) -> None:
        self.stop()
        if exc_type is not None:
            print("".join(self.log.read_text(errors="replace").splitlines(keepends=True)[-80:]), flush=True)


def writer_server(adapter: str, base: str = "") -> Server:
    """The writer's vLLM server: the release, or ``base`` (a merged checkpoint on the volume) in its place, with
    ``adapter`` served beside it as ``ADAPTER_NAME``. An adapter trained over a merged checkpoint needs that base."""
    argv = list(WRITER_SERVE)
    if base:
        argv[argv.index(WRITER)] = str(on_volume(base))
    if adapter:
        path = on_volume(adapter)
        if not (path / "adapter_config.json").is_file():
            raise SystemExit(f"{path} holds no adapter_config.json")
        argv += ["--enable-lora", "--max-lora-rank", "64", "--lora-modules", f"{ADAPTER_NAME}={path}"]
    return Server(argv)


def chat_once(model: str, messages: list[dict], **params: object) -> tuple[str, float]:
    start = time.monotonic()
    reply = post_json("/v1/chat/completions", {"model": model, "messages": messages, **params})
    return reply["choices"][0]["message"]["content"], time.monotonic() - start


TRAIN_SCRIPTS = {"sft": "scripts/training/sft.py", "grpo": "scripts/training/grpo/offline.py"}


@app.function(image=halo_image, gpu=GPU, volumes=volumes, memory=65536, timeout=24 * 3600)
def train(commit: str, method: str, config_text: str, data: str, name: str, overrides: list[str]) -> int:
    import yaml  # type: ignore[import-untyped]  # noqa: PLC0415 - in the Halo image only

    start = prepare(commit)
    config = yaml.safe_load(config_text)
    config["dataset"] = [str(on_volume(data))]
    config["output_dir"] = str(AM / "checkpoints" / name)
    run_dir = AM / "runs" / name
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
    argv = ["python", TRAIN_SCRIPTS[method], str(run_dir / "config.yaml"), "--report_to=none", *overrides]
    print("running:", shlex.join(argv), flush=True)
    try:
        return subprocess.run(argv, cwd=REPO).returncode
    finally:
        am_volume.commit()
        report_wall(start)


@app.function(image=halo_image, gpu=GPU, volumes=volumes, secrets=[keys], memory=65536, timeout=24 * 3600)
def shell(commit: str, argv: list[str]) -> int:
    start = prepare(commit)
    try:
        return subprocess.run(argv, cwd=REPO).returncode
    finally:
        am_volume.commit()
        report_wall(start)


@app.function(image=halo_image, volumes=volumes, secrets=[keys], cpu=4, memory=16384, timeout=24 * 3600)
def cpu_shell(commit: str, argv: list[str]) -> int:
    """``shell`` without a GPU, for work that only calls services: scoring, White Circle, data preparation."""
    start = prepare(commit)
    try:
        return subprocess.run(argv, cwd=REPO).returncode
    finally:
        am_volume.commit()
        report_wall(start)


@app.function(image=vllm_image, gpu=GPU, volumes=volumes, secrets=[keys], memory=65536, timeout=12 * 3600)
def vllm_shell(commit: str, argv: list[str]) -> int:
    """``shell`` in the vLLM image, for a command that starts its own server, such as the published eval script."""
    start = prepare(commit)
    try:
        return subprocess.run(argv, cwd=REPO).returncode
    finally:
        am_volume.commit()
        report_wall(start)


@app.function(image=vllm_image, gpu=GPU, volumes=volumes, secrets=[keys], memory=65536, timeout=12 * 3600)
def serve_eval(
    commit: str, adapter: str, base: str, eval_args: list[str], module: str = "agent_memory.evaluate"
) -> int:
    start = prepare(commit)
    if "--out" not in eval_args:
        label = Path(adapter).name if adapter else "base"
        stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
        eval_args = [*eval_args, "--out", str(AM / "results" / f"eval-{label}-{stamp}.json")]
    argv = ["python", "-m", module, "--writer-url", f"{SERVER}/v1"]
    served_base = str(on_volume(base)) if base else WRITER
    argv += ["--writer-model", ADAPTER_NAME if adapter else served_base, *eval_args]
    try:
        with writer_server(adapter, base):
            print("running:", shlex.join(argv), flush=True)
            return subprocess.run(argv, cwd=f"{REPO}/packages/agent-memory").returncode
    finally:
        am_volume.commit()
        report_wall(start)


@app.function(image=llama_image, gpu=GPU, volumes=volumes, cpu=8, memory=98304, timeout=4 * 3600)
def gguf(base: str, out: str, quants: list[str]) -> int:
    """Convert ``base``, a merged checkpoint on the volume, to a bf16 GGUF in ``out`` and quantize it to each of
    ``quants`` (llama-quantize type names), with llama.cpp's own converter and quantizer."""
    start = prepare(None)
    source, target = on_volume(base), on_volume(out)
    target.mkdir(parents=True, exist_ok=True)
    full = target / "model-bf16.gguf"
    try:
        staged = stage_release_tokenizer(source)
        convert = ["python3", "/app/convert_hf_to_gguf.py", str(staged), "--outtype", "bf16", "--outfile", str(full)]
        subprocess.run(convert, check=True)
        for quant in quants:
            subprocess.run(["/app/llama-quantize", str(full), str(target / f"model-{quant}.gguf"), quant], check=True)
        for path in sorted(target.glob("*.gguf")):
            print(f"{path.name}: {path.stat().st_size / 2**30:.2f} GiB", flush=True)
        return 0
    finally:
        am_volume.commit()
        report_wall(start)


def stage_release_tokenizer(source: Path) -> Path:
    """``source`` linked file by file into a scratch folder, with the release's tokenizer_config.json in place of its
    own. The trainer saves the config under tokenizer class ``TokenizersBackend``, which the converter's pinned
    transformers cannot load; the release names the same tokenizer ``LlamaTokenizerFast``. Fails unless
    tokenizer.json and the chat template match the release's byte for byte, so only the class name changes."""
    from huggingface_hub import hf_hub_download  # noqa: PLC0415 - in the llama.cpp image only, not on the client

    for name in ("tokenizer.json", "chat_template.jinja"):
        if (source / name).read_bytes() != Path(hf_hub_download(WRITER, name)).read_bytes():
            raise SystemExit(f"{source / name} differs from the release's: its tokenizer config cannot stand in")
    staged = Path(tempfile.mkdtemp(prefix="gguf-src-"))
    for path in source.iterdir():
        if path.name != "tokenizer_config.json":
            (staged / path.name).symlink_to(path)
    (staged / "tokenizer_config.json").symlink_to(hf_hub_download(WRITER, "tokenizer_config.json"))
    return staged


def check_template(model: str, prompts: Path, count: int = 8) -> None:
    """Fail unless llama-server feeds the model the same token IDs for ``count`` writer prompts as vLLM did: the
    release's HF chat template, tokenized without added specials. llama-server drops the template's leading BOS from
    the rendered text and adds it back when it tokenizes, so the texts differ by ``<s>`` and only the IDs compare.
    ``stage_release_tokenizer`` holds the trained checkpoint's tokenizer.json and template to the release's."""
    from transformers import AutoTokenizer  # noqa: PLC0415 - in the llama.cpp image only, not on the client

    tokenizer = AutoTokenizer.from_pretrained(WRITER)
    rows = [json.loads(line) for line in prompts.read_text().splitlines()[:count]]
    for row in rows:
        want = tokenizer.apply_chat_template(row["prompt"], tokenize=False, add_generation_prompt=True)
        got = post_json("/apply-template", {"model": model, "messages": row["prompt"]})["prompt"]
        served = post_json("/tokenize", {"content": got, "add_special": True, "parse_special": True})["tokens"]
        measured = tokenizer(want, add_special_tokens=False)["input_ids"]
        if served != measured:
            at = next((i for i, (a, b) in enumerate(zip(served, measured, strict=False)) if a != b), None)
            at = min(len(served), len(measured)) if at is None else at
            raise SystemExit(
                f"llama-server feeds {row['item_id']} different tokens from vLLM's at token {at} (lengths "
                f"{len(served)} and {len(measured)}): {served[max(0, at - 5) : at + 5]} against "
                f"{measured[max(0, at - 5) : at + 5]}"
            )
    print(f"template check: {len(rows)} prompts tokenize as vLLM's did, token for token", flush=True)


def llama_serve_argv(path: Path) -> list[str]:
    """llama-server for one GGUF on port 8000, every layer on the GPU, with the eval's concurrency in slots of the
    window the vLLM runs used."""
    return [
        "/app/llama-server", "-m", str(path), "--host", "127.0.0.1", "--port", "8000", "--jinja", "-ngl", "999",
        "-c", str(LLAMA_CONTEXT * LLAMA_SLOTS), "-np", str(LLAMA_SLOTS), "-fa", "on",
    ]  # fmt: skip


@app.function(image=llama_image, gpu=GPU, volumes=volumes, secrets=[keys], memory=65536, timeout=12 * 3600)
def gguf_eval(commit: str, model: str, prompts: str, eval_args: list[str]) -> int:
    """``serve_eval`` with the writer a GGUF file served by llama-server, after ``check_template`` passes."""
    start = prepare(commit)
    path = on_volume(model)
    run = ["python", "-m", "agent_memory.evaluate", "--writer-url", f"{SERVER}/v1", "--writer-model", path.name]
    try:
        with Server(llama_serve_argv(path)):
            check_template(path.name, on_volume(prompts))
            print("running:", shlex.join(run + eval_args), flush=True)
            return subprocess.run(run + eval_args, cwd=f"{REPO}/packages/agent-memory").returncode
    finally:
        am_volume.commit()
        report_wall(start)


def post_when_ready(path: str, payload: dict, wait: float = 600) -> dict:
    """``post_json``, retried while the server answers 503, as mistral.rs does until its model has loaded."""
    deadline = time.monotonic() + wait
    while True:
        try:
            return post_json(path, payload)
        except urllib.error.HTTPError as error:
            body = error.read()[:500]
            if error.code != 503 or time.monotonic() > deadline:
                raise SystemExit(f"{path} answered {error.code}: {body!r}") from error
            print(f"{path} answered 503, retrying: {body!r}", flush=True)
            time.sleep(15)


def check_prompt_lengths(model: str, prompts: Path, count: int = 8) -> None:
    """Fail unless the server counts as many prompt tokens for ``count`` writer prompts as the release's HF template
    gives, the input vLLM fed the model. mistral.rs has no tokenize endpoint, so the count stands in for the IDs."""
    from transformers import AutoTokenizer  # noqa: PLC0415 - in the mistral.rs image only, not on the client

    release = AutoTokenizer.from_pretrained(WRITER)
    rows = [json.loads(line) for line in prompts.read_text().splitlines()[:count]]
    for row in rows:
        text = release.apply_chat_template(row["prompt"], tokenize=False, add_generation_prompt=True)
        want = len(release(text, add_special_tokens=False)["input_ids"])
        reply = post_when_ready("/v1/chat/completions", {"model": model, "messages": row["prompt"], "max_tokens": 1})
        if reply["usage"]["prompt_tokens"] != want:
            raise SystemExit(
                f"the server counts {reply['usage']['prompt_tokens']} prompt tokens for {row['item_id']}, vLLM {want}"
            )
    print(f"length check: {len(rows)} prompts have as many tokens as vLLM's", flush=True)


@app.function(image=mistralrs_image, gpu=GPU, volumes=volumes, secrets=[keys], memory=65536, timeout=4 * 3600)
def mistralrs_eval(commit: str, model: str, prompts: str, eval_args: list[str]) -> int:
    """``serve_eval`` with the writer a GGUF file served by mistral.rs, with the release's tokenizer.json and chat
    template, which the trained checkpoint's equal byte for byte, after ``check_prompt_lengths`` passes."""
    from huggingface_hub import hf_hub_download  # noqa: PLC0415 - in the mistral.rs image only, not on the client

    start = prepare(commit)
    path = on_volume(model)
    serve = ["mistralrs", "serve", "--host", "127.0.0.1", "--port", "8000", "--max-seqs", "16"]
    # Left to plan memory itself, mistral.rs gives the KV cache all but no room for the ~9 GiB prefill workspace a
    # writer prompt needs, and refuses every request with 503; the cache is sized for the slots instead.
    serve += ["--max-model-len", str(LLAMA_CONTEXT), "--kv-cache", f"{LLAMA_CONTEXT * LLAMA_SLOTS}tokens"]
    serve += ["-m", str(path.parent), "-f", path.name]
    serve += ["-t", hf_hub_download(WRITER, "tokenizer.json"), "-c", hf_hub_download(WRITER, "chat_template.jinja")]
    try:
        with Server(serve):
            with urllib.request.urlopen(SERVER + "/v1/models", timeout=60) as response:
                name = json.loads(response.read())["data"][0]["id"]
            print("served model id:", name, flush=True)
            check_prompt_lengths(name, on_volume(prompts))
            run = ["python", "-m", "agent_memory.evaluate", "--writer-url", f"{SERVER}/v1", "--writer-model", name]
            print("running:", shlex.join(run + eval_args), flush=True)
            return subprocess.run(run + eval_args, cwd=f"{REPO}/packages/agent-memory").returncode
    finally:
        am_volume.commit()
        report_wall(start)


@app.function(image=vllm_image, gpu=GPU, volumes=volumes, memory=65536, timeout=3600)
def serve_check(adapter: str) -> int:
    start = prepare(None)
    messages = [
        {"role": "system", "content": "You keep a project's memory notes. Answer in one sentence."},
        {"role": "user", "content": "The CI runner moved from port 8121 to 9310 today. What should the note say?"},
    ]
    with writer_server(adapter):
        for model in [WRITER] + ([ADAPTER_NAME] if adapter else []):
            answer, seconds = chat_once(model, messages, max_tokens=128, temperature=0.0)
            print(f"[{model}] {seconds:.2f} s: {answer!r}", flush=True)
    report_wall(start)
    return 0


@app.function(image=vllm_image, gpu=GPU, volumes=volumes, memory=65536, timeout=12 * 3600)
def sample(adapter: str, base: str, prompts: str, out: str, n: int, temperature: float, max_tokens: int) -> int:
    start = prepare(None)
    rows = [json.loads(line) for line in on_volume(prompts).read_text().splitlines() if line.strip()]
    model = ADAPTER_NAME if adapter else (str(on_volume(base)) if base else WRITER)

    def complete(row: dict) -> dict:
        payload = {"model": model, "messages": row["prompt"], "n": n, "temperature": temperature}
        payload["max_tokens"] = max_tokens
        for attempt in range(3):
            try:
                reply = post_json("/v1/chat/completions", payload)
                break
            except (urllib.error.URLError, ConnectionError, TimeoutError) as error:
                if attempt == 2:
                    raise RuntimeError(f"item {row['item_id']}: {error}") from error
                time.sleep(10)
        return {
            "item_id": row["item_id"],
            "completions": [choice["message"]["content"] for choice in reply["choices"]],
            "finish_reasons": [choice["finish_reason"] for choice in reply["choices"]],
            # The server reports one count for all n completions of a request.
            "completion_tokens": reply["usage"]["completion_tokens"],
        }

    with writer_server(adapter, base), ThreadPoolExecutor(max_workers=64) as pool:
        results = list(pool.map(complete, rows))
    target = on_volume(out)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("".join(json.dumps(row) + "\n" for row in results))
    am_volume.commit()
    tokens = sum(row["completion_tokens"] for row in results)
    print(f"wrote {len(results)} rows x {n} completions, {tokens} completion tokens, to {target}", flush=True)
    report_wall(start)
    return 0


@app.function(image=reader_image, gpu=GPU, volumes=volumes, memory=98304, timeout=3600)
def reader_serve_check() -> int:
    start = prepare(None)
    questions = [
        "Memory: '- CI port: 9310 (session 4, previously 8121)'. What is the CI port now? Reply with the value only.",
        "Memory: '- deploy bucket: amber-falcon-77'. Which host runs the database? If memory does not hold it, "
        "reply exactly NOT_IN_MEMORY.",
        "Reply with the single word: ready.",
    ]
    params = {"max_tokens": 64, "temperature": 0.0, "reasoning_effort": "none"}
    params["chat_template_kwargs"] = {"enable_thinking": False}
    with Server(READER_SERVE):
        for question in questions:
            answer, seconds = chat_once(READER, [{"role": "user", "content": question}], **params)
            print(f"{seconds:.2f} s: {answer!r}", flush=True)
    report_wall(start)
    return 0


@app.function(image=reader_image, gpu=GPU, volumes=volumes, secrets=[keys], memory=98304, timeout=24 * 3600)
def reader_shell(commit: str, argv: list[str]) -> int:
    """``shell`` beside a local Qwen4 reader on port 8000, for scoring without a router's upstream rate limits."""
    start = prepare(commit)
    try:
        with Server(READER_SERVE):
            print("running:", shlex.join(argv), flush=True)
            return subprocess.run(argv, cwd=REPO).returncode
    finally:
        am_volume.commit()
        report_wall(start)


@app.local_entrypoint()
def main(
    cmd: str,
    ref: str = "HEAD",
    detach: bool = False,
    config: str = "",
    data: str = "data/sft/train.jsonl",
    name: str = "",
    overrides: str = "",
    adapter: str = "",
    base: str = "",
    eval_args: str = "",
    prompts: str = "",
    out: str = "",
    n: int = 8,
    temperature: float = 1.0,
    max_tokens: int = 2048,
    argv: str = "",
    module: str = "agent_memory.evaluate",
    quants: str = "Q8_0,Q4_K_M",
) -> None:
    root = Path(__file__).resolve().parent.parent
    commit = (
        bundled_head
        if ref == "HEAD"
        else subprocess.run(
            ["git", "rev-parse", f"{ref}^{{commit}}"], cwd=root, capture_output=True, text=True, check=True
        ).stdout.strip()
    )
    calls: dict[str, tuple] = {
        # The config is read from the working tree, so a recipe can change without a commit; the code runs at --ref.
        **{
            method: (train, commit, method, (root / config).read_text() if config else "", data,
                     name or Path(config).stem, shlex.split(overrides))
            for method in TRAIN_SCRIPTS
        },
        "shell": (shell, commit, shlex.split(argv)),
        "cpu-shell": (cpu_shell, commit, shlex.split(argv)),
        "vllm-shell": (vllm_shell, commit, shlex.split(argv)),
        "serve-eval": (serve_eval, commit, adapter, base, shlex.split(eval_args), module),
        "serve-check": (serve_check, adapter),
        "gguf": (gguf, base, out, quants.split(",")),
        "gguf-eval": (gguf_eval, commit, base, prompts, shlex.split(eval_args)),
        "mistralrs-eval": (mistralrs_eval, commit, base, prompts, shlex.split(eval_args)),
        "sample": (sample, adapter, base, prompts, out, n, temperature, max_tokens),
        "reader-serve-check": (reader_serve_check,),
        "reader-shell": (reader_shell, commit, shlex.split(argv)),
    }  # fmt: skip
    if cmd not in calls:
        raise SystemExit(f"unknown --cmd {cmd!r}: one of {', '.join(calls)}")
    function, *args = calls[cmd]
    if detach:
        # A spawned call outlives this client; a `.remote()` call is cancelled when the client loses its connection.
        handle = function.spawn(*args)
        raise SystemExit(f"started {handle.object_id}: follow it with `modal app logs agent-memory`")
    start = time.monotonic()
    code = function.remote(*args)
    print(f"{cmd}: client wall time {time.monotonic() - start:.0f} s on {GPU}")
    if code:
        raise SystemExit(code)
