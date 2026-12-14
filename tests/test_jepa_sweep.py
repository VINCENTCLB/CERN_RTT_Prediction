"""Regression checks for validating many runs against one prepared split."""

import json
import shutil
from statistics import mean, stdev

import pandas as pd
import pytest
from test_jepa_best_checkpoint_eval import _write_synthetic_prepared_cache
from test_jepa_pipeline_runner import _create_tiny_dataset

from T_JEPA.run_JEPA import JepaExperimentConfig, JepaPipelineRunner
from T_JEPA.sweep import run_sweep


def test_sweep_rejects_targets_from_another_preparation(tmp_path):
    dataset = _create_tiny_dataset(tmp_path)
    caches = []
    for name in ("first", "second"):
        config = JepaExperimentConfig(
            output_dir=tmp_path / name, dataset_dir=dataset, sample_train_rows=1,
            sample_val_rows=1, sample_hash_threshold=1000, device="cpu", save_plots=False,
        )
        caches.append(JepaPipelineRunner(config).prepare_cache())

    first, second = caches
    shutil.copyfile(second / "validation_targets.parquet", first / "validation_targets.parquet")
    output = tmp_path / "sweep"
    config = JepaExperimentConfig(
        output_dir=output, prepared_dir=first, device="cpu", save_plots=False,
        pretrain_epochs=1, finetune_epochs=1,
    )
    with pytest.raises(ValueError, match="pair IDs"):
        run_sweep(config, [42], [0.001])
    assert not output.exists()


def test_sweep_uses_validation_only_and_preserves_completed_runs(tmp_path):
    cache = tmp_path / "prepared"
    _write_synthetic_prepared_cache(cache)
    # Opening either test file would fail, even without scoring any test rows.
    (cache / "test_features.parquet").write_bytes(b"sealed")
    (cache / "test_targets.parquet").write_bytes(b"sealed")
    output = tmp_path / "sweep"
    config = JepaExperimentConfig(
        output_dir=output,
        prepared_dir=cache,
        device="cpu",
        save_plots=False,
        pretrain_epochs=1,
        finetune_epochs=2,
        batch_size=4,
    )
    seeds, rates = [42, 43], [0.001, 0.0003]
    run_sweep(config, seeds, rates)
    runs = pd.read_csv(output / "runs.csv")
    summary = pd.read_csv(output / "summary.csv").set_index("pretrain_lr")
    assert len(runs) == 4
    assert runs["preprocessor_hash"].nunique() == 1
    assert summary["mae_mean"].is_monotonic_increasing
    for rate in rates:
        paired = json.loads((output / f"lr-{rate}" / "validation.json").read_text())
        assert [r["seed"] for r in paired] == seeds
        for row in paired:
            path = output / f"lr-{rate}" / f"seed-{row['seed']}"
            result = json.loads((path / "results.json").read_text())
            history = json.loads((path / "history.json").read_text())
            assert result["rows"] == {"train": 8, "validation": 4}
            assert "test" not in result
            assert row["mae"] == pytest.approx(
                min(h["validation"]["mae"] for h in history)
            )
            assert row["rmse"] == result["validation"]["jepa"]["rmse"]
        assert summary.loc[rate, "mae_mean"] == pytest.approx(
            mean(r["mae"] for r in paired)
        )
        assert summary.loc[rate, "rmse_sd"] == pytest.approx(
            stdev(r["rmse"] for r in paired)
        )

    with pytest.raises(FileExistsError):
        run_sweep(config, seeds, rates)


def test_sample_is_prepared_once_for_all_seeds(tmp_path):
    output = tmp_path / "sample"
    config = JepaExperimentConfig(
        output_dir=output,
        dataset_dir=_create_tiny_dataset(tmp_path),
        device="cpu",
        sample_train_rows=1,
        sample_val_rows=1,
        sample_hash_threshold=1000,
        pretrain_epochs=1,
        finetune_epochs=1,
        save_plots=False,
    )
    run_sweep(config, [43, 44], [0.001])
    assert list(output.rglob("preprocessor.json")) == [
        output / "prepared_cache" / "preprocessor.json"
    ]
    assert (
        json.loads((output / "raw_sample" / "sample.json").read_text())["train_seed"]
        == 42
    )
    assert len(pd.read_csv(output / "runs.csv")) == 2
