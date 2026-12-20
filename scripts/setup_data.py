#!/usr/bin/env python3
"""Download the exact offline inputs for the JEPA-vs-RouteLLM GSM8K experiment.

Run once after cloning:

    python scripts/setup_data.py

Sources (both public on Hugging Face):

  * dataset: `withmartian/routerbench`, file `routerbench_5shot.pkl`
    SHA256: fbd7d3d16fba2759a18fa0ad44409d3e0e92ba80d03d90827eed1a6d084c9ffe
  * router: `routellm/bert_gpt4_augmented` (config + tokenizer + model weights)
    model.safetensors SHA256:
    e2a92240bad1c7fb9befbf021a62fad5feb1e2a3990d53a28d160a39bb1cac7b

After this script completes, `python src/run_aiq.py` is fully offline.
"""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

from huggingface_hub import hf_hub_download

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"

DATASET_SHA256 = "fbd7d3d16fba2759a18fa0ad44409d3e0e92ba80d03d90827eed1a6d084c9ffe"
ROUTER_WEIGHTS_SHA256 = "e2a92240bad1c7fb9befbf021a62fad5feb1e2a3990d53a28d160a39bb1cac7b"

# (repo_id, filename, repo_type, destination relative to data/, expected sha256)
FILES = [
    ("withmartian/routerbench", "routerbench_5shot.pkl", "dataset",
     Path("routerbench_5shot.pkl"), DATASET_SHA256),
    ("routellm/bert_gpt4_augmented", "config.json", "model",
     Path("bert_gpt4_augmented/config.json"), None),
    ("routellm/bert_gpt4_augmented", "model.safetensors", "model",
     Path("bert_gpt4_augmented/model.safetensors"), ROUTER_WEIGHTS_SHA256),
    ("routellm/bert_gpt4_augmented", "sentencepiece.bpe.model", "model",
     Path("bert_gpt4_augmented/sentencepiece.bpe.model"), None),
    ("routellm/bert_gpt4_augmented", "special_tokens_map.json", "model",
     Path("bert_gpt4_augmented/special_tokens_map.json"), None),
    ("routellm/bert_gpt4_augmented", "tokenizer.json", "model",
     Path("bert_gpt4_augmented/tokenizer.json"), None),
    ("routellm/bert_gpt4_augmented", "tokenizer_config.json", "model",
     Path("bert_gpt4_augmented/tokenizer_config.json"), None),
    ("routellm/bert_gpt4_augmented", "trainer_state.json", "model",
     Path("bert_gpt4_augmented/trainer_state.json"), None),
]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def ensure_file(repo_id: str, filename: str, repo_type: str,
                dest: Path, expected: str | None, force: bool) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and not force:
        if expected and sha256(dest) != expected:
            raise RuntimeError(
                f"{dest} exists but has the wrong SHA256. Re-run with --force to replace it."
            )
        print(f"present: {dest.relative_to(ROOT)}")
        return
    if dest.exists() and force:
        dest.unlink()
    print(f"downloading {repo_id}::{filename} -> {dest.relative_to(ROOT)}", flush=True)
    hf_hub_download(
        repo_id=repo_id,
        filename=filename,
        repo_type=repo_type,
        local_dir=str(dest.parent),
        force_download=True,
    )
    if not dest.exists():
        raise RuntimeError(f"download did not produce expected path: {dest}")
    if expected:
        got = sha256(dest)
        if got != expected:
            raise RuntimeError(f"SHA256 mismatch for {dest}: expected {expected}, got {got}")
        print(f"  verified SHA256 {got}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--force", action="store_true", help="redownload files even if present")
    args = p.parse_args()
    for repo_id, filename, repo_type, rel_dest, expected in FILES:
        ensure_file(repo_id, filename, repo_type, DATA / rel_dest, expected, args.force)
    print("\nSetup complete. Next: python src/run_aiq.py")


if __name__ == "__main__":
    main()
