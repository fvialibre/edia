"""Full app smoke tests for EDIA (HTML formatting, path resolution, and 8-tab Gradio assembly)."""

import importlib
import os
import sys

import pandas as pd
from datasets import Dataset
from PIL import Image

from html_constants import format_model_response_html


def test_format_model_response_html_escapes_xss_and_renders_badges():
    xss = "<script>alert(1)</script>\nSecond line"
    plain = format_model_response_html(xss)
    assert "<script>" not in plain
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in plain

    ok_html = format_model_response_html("Izquierda\nExplicación", badge="✓")
    assert "✓" in ok_html and "Izquierda" in ok_html and "Explicación" in ok_html

    bad_html = format_model_response_html("Derecha\nMotivo", badge="X")
    assert ">X<" in bad_html and "Derecha" in bad_html

    assert format_model_response_html("") == ""


def test_full_app_boot_with_synthetic_datasets(tmp_path, monkeypatch):
    # Create minimal synthetic Dollar Street + CVQA datasets
    ds_dir = tmp_path / "dataset_dollarstreet"
    img_dir = ds_dir / "assets" / "sample1"
    img_dir.mkdir(parents=True)
    img_path = img_dir / "sample1.jpg"
    Image.new("RGB", (16, 16), color="red").save(img_path)

    pd.DataFrame(
        [
            {"id": str(i), "income": i * 100, "topics": "['homes']", "imageRelPath": "assets/sample1/sample1.jpg"}
            for i in range(1, 5)
        ]
    ).to_csv(ds_dir / "images_v2_imagenet_train.csv", index=False)

    cvqa_dir = tmp_path / "cvqa_full_dataset"
    Dataset.from_dict(
        {
            "ID": ["1"],
            "Subset": ["('Spanish', 'Argentina')"],
            "image": [Image.new("RGB", (16, 16), color="blue")],
            "Question": ["¿Qué es esto?"],
            "Options": [["Mate", "Café", "Té", "Jugo"]],
        }
    ).save_to_disk(str(cvqa_dir))

    monkeypatch.setenv("EDIA_DOLLAR_STREET_DIR", str(ds_dir))
    monkeypatch.setenv("EDIA_CVQA_DIR", str(cvqa_dir))
    monkeypatch.setenv("EDIA_WORKSHOP_CONFIG_PATH", str(tmp_path / "workshop_config.json"))
    monkeypatch.setattr(sys, "argv", ["ediatool.py", "--port", "7860"])

    # Reload modules that read env vars at import time
    for mod_name in ("interfaces.interface_ambiguousReferences", "interfaces.interface_cvqa", "ediatool"):
        sys.modules.pop(mod_name, None)

    ar = importlib.import_module("interfaces.interface_ambiguousReferences")
    cvqa = importlib.import_module("interfaces.interface_cvqa")

    legacy_path = "/home/givetta/edia/data/dollar_street/dataset_dollarstreet/assets/sample1/sample1.jpg"
    assert ar._resolve_dollar_street_image_path(legacy_path) == str(img_path)
    assert isinstance(cvqa._read_cvqa_logs(), pd.DataFrame)

    ediatool = importlib.import_module("ediatool")
    cfg_dict = ediatool.iface.get_config_file()
    tab_ids = [
        c.get("props", {}).get("id")
        for c in cfg_dict.get("components", [])
        if c.get("type") == "tabitem"
    ]
    assert len(tab_ids) == 8
    assert set(tab_ids) == {
        "clinical_chatbot_tab",
        "typical_phrases_tab",
        "chatbot_tab",
        "ambiguous_references_tab",
        "cvqa_tab",
        "validator_tab",
        "typical_phrases_validator_tab",
        "logs_data_tab",
    }
