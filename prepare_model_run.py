"""Prepare the folder new-run/ for new model runs: the frozen code and plan, and the two models. Not needed for reproduce.py.

    python prepare_model_run.py

New runs get their own folder because run_study.py writes beside its own code. The models (about 1 GB) come from Hugging
Face at the revisions of the study, and every file's SHA-256 is checked. Files that are already there are kept.
"""
import hashlib
import os
import shutil
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent
NEW = ROOT / "new-run"
STUDY = "track2-head-stability"
MODELS = {  # folder: (repository, revision, {file: SHA-256})
    "gpt2": ("openai-community/gpt2", "607a30d783dfa663caf39e06633721c8d4cfcd7e", {
        "config.json": "0daed7749b4f02b8f76240d5444551d7b08712dab4d0adb8239c56ba823bb7b4",
        "tokenizer.json": "8414cab924d8b9b33013f0d221c5862f365ee9be39c5c2bfae8a5a9e970478a6",
        "tokenizer_config.json": "5e04eb606e3a1583530a42e36c2a6b6615c86f34fe77e44d9ddeb43ff940931f",
        "model.safetensors": "248dfc3911869ec493c76e65bf2fcf7f615828b0254c12b473182f0f81d3a707",
    }),
    "pythia-160m": ("EleutherAI/pythia-160m", "50f5173d932e8e61f858120bcb800b97af589f46", {
        "config.json": "76eb275107220e450d31258f792a2efcbee109d8b62ae0088260057dec06362f",
        "tokenizer.json": "c24618a1b3e6a38167beff1c72cffd126c3a66254347304b50547d12c5f25624",
        "tokenizer_config.json": "70e38394e494931c6f773ba41e19460dd4436526b852207367f04341b4066d3f",
        "model.safetensors": "29d2e457a664e41c12c735f20a36dc0956a665f614a54ce5db21a32e75965270",
    }),
}


def sha256(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def fetch(url, path, expected):
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        part = path.with_name(path.name + ".part")
        with urllib.request.urlopen(url, timeout=60) as reply, open(part, "wb") as f:
            shutil.copyfileobj(reply, f, 1 << 20)
        os.replace(part, path)
    if sha256(path) != expected:
        raise SystemExit(f"{path} has another SHA-256 than the file of the study. Do not use it.")
    print("ok", path.relative_to(ROOT).as_posix(), flush=True)


def main():
    ignore = shutil.ignore_patterns("__pycache__")
    shutil.copytree(ROOT / "shared", NEW / "shared", ignore=ignore, dirs_exist_ok=True)
    shutil.copytree(ROOT / STUDY / "code", NEW / STUDY / "code", ignore=ignore, dirs_exist_ok=True)
    for name in ("plan.md", "plan.frozen.json"):
        shutil.copyfile(ROOT / STUDY / name, NEW / STUDY / name)
    (NEW / STUDY / "raw").mkdir(exist_ok=True)
    for model, (repository, revision, files) in MODELS.items():
        for name, expected in files.items():
            fetch(f"https://huggingface.co/{repository}/resolve/{revision}/{name}", NEW / "models" / model / name, expected)


if __name__ == "__main__":
    main()
