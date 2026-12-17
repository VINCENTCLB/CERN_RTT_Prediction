"""Check that the MeluXina manifest captures the launcher settings."""

import sys

from scripts.meluxina_run import jepa_config, load_run_settings
from T_JEPA.run_JEPA import parse_args


def test_final_jepa_settings_match_previous_launcher(tmp_path, monkeypatch):
    prepared, output = tmp_path / "prepared", tmp_path / "jepa"
    monkeypatch.setattr(sys, "argv", [
        "run_JEPA",
        "--prepared-dir", str(prepared), "--output-dir", str(output),
        "--seed", "45", "--device", "cuda", "--pretrain-epochs", "3",
        "--finetune-epochs", "8", "--patience", "3", "--cache-embeddings",
        "--batch-size", "1024", "--evaluate-test",
    ])

    settings = load_run_settings("", "")
    assert jepa_config(settings, prepared, output, 45) == parse_args()
    assert settings["ae_pretrain"]["batch_size"] == 2048


def test_batch_overrides_are_recorded_and_used(tmp_path):
    settings = load_run_settings("512", "256")
    assert settings["ae_pretrain"]["batch_size"] == 512
    assert settings["t_jepa"]["batch_size"] == 256
    assert jepa_config(settings, tmp_path, tmp_path / "jepa", 42).batch_size == 256
    assert load_run_settings("", "")["t_jepa"]["batch_size"] == 1024
