#!/usr/bin/env python3
"""Idempotent dataset bootstrapper for EDIA (CVQA + Dollar Street)."""

import os
import shutil
import sys
import zipfile
from pathlib import Path

import pandas as pd
import requests


CVQA_DIR = Path(os.getenv("EDIA_CVQA_DIR", "data/cvqa_full_dataset"))
DOLLAR_STREET_DIR = Path(
    os.getenv("EDIA_DOLLAR_STREET_DIR", "data/dollar_street/dataset_dollarstreet")
)
LOGS_DIR = Path(os.getenv("EDIA_LOGS_DIR", "logs"))

KAGGLE_DOLLAR_STREET_URL = (
    "https://www.kaggle.com/api/v1/datasets/download/"
    "mlcommons/the-dollar-street-dataset"
)


def ensure_cvqa() -> None:
    if (CVQA_DIR / "dataset_info.json").exists() or (CVQA_DIR / "state.json").exists():
        print(f"[CVQA] Already present at {CVQA_DIR}; skipping download.")
        return

    print(f"[CVQA] Downloading afaji/cvqa (split=test) -> {CVQA_DIR} ...")
    os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "1")
    from datasets import load_dataset

    nproc = min(os.cpu_count() or 4, 8)
    CVQA_DIR.parent.mkdir(parents=True, exist_ok=True)
    tmp_dir = CVQA_DIR.parent / ".cvqa_tmp"
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)

    dataset = load_dataset(
        "afaji/cvqa",
        split="test",
        num_proc=nproc,
        download_mode="reuse_dataset_if_exists",
    )
    dataset.save_to_disk(str(tmp_dir), num_proc=nproc, max_shard_size="1GB")

    if CVQA_DIR.exists():
        shutil.rmtree(CVQA_DIR)
    shutil.move(str(tmp_dir), str(CVQA_DIR))
    if os.getenv("EDIA_CLEAN_HF_CACHE") == "1":
        hf_home = os.getenv("HF_HOME")
        if hf_home and Path(hf_home).exists():
            shutil.rmtree(hf_home, ignore_errors=True)
    print(f"[CVQA] Saved {len(dataset)} rows to {CVQA_DIR}.")


def _verify_dollar_street(root: Path) -> bool:
    csv_path = root / "images_v2_imagenet_train.csv"
    if not csv_path.exists():
        return False
    df = pd.read_csv(csv_path, nrows=5)
    if "imageRelPath" not in df.columns or df.empty:
        return False
    sample_rel = str(df["imageRelPath"].iloc[0]).lstrip("/")
    return (root / sample_rel).exists()


def ensure_dollar_street() -> None:
    if _verify_dollar_street(DOLLAR_STREET_DIR):
        print(f"[Dollar Street] Already verified at {DOLLAR_STREET_DIR}; skipping download.")
        return

    DOLLAR_STREET_DIR.parent.mkdir(parents=True, exist_ok=True)
    zip_path = DOLLAR_STREET_DIR.parent / "dollar_street.zip"
    extract_dir = DOLLAR_STREET_DIR.parent / ".dollar_street_extract"

    kaggle_user = os.getenv("KAGGLE_USERNAME")
    kaggle_key = os.getenv("KAGGLE_KEY")
    auth = (kaggle_user, kaggle_key) if (kaggle_user and kaggle_key) else None

    print(
        f"[Dollar Street] Downloading {KAGGLE_DOLLAR_STREET_URL} "
        f"({'with Kaggle auth' if auth else 'anonymous'}) ..."
    )
    with requests.get(
        KAGGLE_DOLLAR_STREET_URL,
        auth=auth,
        stream=True,
        timeout=(30, 600),
        allow_redirects=True,
    ) as resp:
        if resp.status_code in (401, 403):
            raise RuntimeError(
                f"Kaggle returned HTTP {resp.status_code}. "
                "Add KAGGLE_USERNAME and KAGGLE_KEY to the edia-secrets Kubernetes Secret "
                "and re-run the dataset-init Job."
            )
        resp.raise_for_status()
        total = int(resp.headers.get("content-length", 0))
        downloaded = 0
        last_pct = -1
        with open(zip_path, "wb") as f:
            for chunk in resp.iter_content(chunk_size=1024 * 1024):
                if not chunk:
                    continue
                f.write(chunk)
                downloaded += len(chunk)
                if total > 0:
                    pct = int(downloaded * 100 / total)
                    if pct >= last_pct + 10:
                        print(f"[Dollar Street] Download progress: {pct}% ({downloaded // (1024*1024)} MB)")
                        last_pct = pct

    print(f"[Dollar Street] Extracting {zip_path} ...")
    if extract_dir.exists():
        shutil.rmtree(extract_dir)
    extract_dir.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(extract_dir)
    zip_path.unlink(missing_ok=True)

    csv_matches = list(extract_dir.rglob("images_v2_imagenet_train.csv"))
    if not csv_matches:
        raise RuntimeError(
            f"Could not find images_v2_imagenet_train.csv inside extracted archive at {extract_dir}."
        )
    source_root = csv_matches[0].parent

    if DOLLAR_STREET_DIR.exists():
        shutil.rmtree(DOLLAR_STREET_DIR)
    shutil.move(str(source_root), str(DOLLAR_STREET_DIR))
    if extract_dir.exists():
        shutil.rmtree(extract_dir)

    if not _verify_dollar_street(DOLLAR_STREET_DIR):
        raise RuntimeError(
            f"Dollar Street extracted to {DOLLAR_STREET_DIR}, but sample imageRelPath check failed."
        )
    print(f"[Dollar Street] Verified dataset at {DOLLAR_STREET_DIR}.")


def main() -> int:
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    ensure_cvqa()
    ensure_dollar_street()
    print("[EDIA Dataset Init] All datasets ready.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
