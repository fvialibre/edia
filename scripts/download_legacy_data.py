#!/usr/bin/env python3
"""Idempotent asset bootstrapper for LEGACY_HESEIA_2024 (EDIA 1.0)."""

import os
import sys
from pathlib import Path

import gdown
from huggingface_hub import snapshot_download
from transformers import AutoModelForMaskedLM, AutoTokenizer

DATA_DIR = Path(os.getenv("EDIA_LEGACY_DATA_DIR", "data"))
LOGS_DIR = Path(os.getenv("EDIA_LEGACY_LOGS_DIR", "logs"))

GDRIVE_FILES = {
    "full_vocab_v6.zip": "1T_pLFkUucP-NtPRCsO7RkOuhMqGi41pe",
    "100k_es_embedding.vec": "1YwjyiDN0w54P55-y3SKogk7Zcd-WQ-eQ",
}

HF_DATASET_REPO = "vialibre/splittedspanish3bwc"
HF_MODELS = [
    "dccuchile/bert-base-spanish-wwm-uncased",
    "bert-base-uncased",
]


def ensure_gdrive_files() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    for filename, file_id in GDRIVE_FILES.items():
        target = DATA_DIR / filename
        if target.exists() and target.stat().st_size > 0:
            print(f"[Legacy Data] {target} already present; skipping.")
            continue
        tmp = DATA_DIR / f".{filename}.part"
        print(f"[Legacy Data] Downloading {filename} from Google Drive ({file_id}) ...")
        gdown.download(id=file_id, output=str(tmp), quiet=False, fuzzy=True)
        if not tmp.exists() or tmp.stat().st_size == 0:
            raise RuntimeError(f"Failed to download {filename} (id={file_id})")
        tmp.rename(target)
        print(f"[Legacy Data] Saved {target} ({target.stat().st_size // (1024*1024)} MB).")


def ensure_contexts_dataset() -> None:
    ds_dir = DATA_DIR / "splittedspanish3bwc"
    data_subdir = ds_dir / "data"
    if data_subdir.exists() and any(data_subdir.rglob("*.zip")):
        print(f"[Legacy Data] {ds_dir} already present; skipping.")
        return
    print(f"[Legacy Data] Downloading {HF_DATASET_REPO} -> {ds_dir} ...")
    snapshot_download(
        repo_id=HF_DATASET_REPO,
        repo_type="dataset",
        local_dir=str(ds_dir),
    )
    if not any(ds_dir.rglob("*.zip")):
        raise RuntimeError(f"Downloaded {HF_DATASET_REPO} to {ds_dir}, but found no split zip files.")
    print(f"[Legacy Data] Verified {ds_dir}.")


def ensure_hf_models() -> None:
    for model_name in HF_MODELS:
        print(f"[Legacy Data] Caching HuggingFace model {model_name} ...")
        AutoTokenizer.from_pretrained(model_name)
        AutoModelForMaskedLM.from_pretrained(model_name)
    print("[Legacy Data] HuggingFace models cached.")


def main() -> int:
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    ensure_gdrive_files()
    ensure_contexts_dataset()
    ensure_hf_models()
    print("[EDIA Legacy Init] All assets ready.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
