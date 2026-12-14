"""Check actual checkpoint dimensions, seed handling, and validation-only selection."""

import json
from dataclasses import replace
from itertools import product

import pandas as pd
import pytest
import torch
from test_jepa_best_checkpoint_eval import _write_synthetic_prepared_cache

from architecture.model import ftransformer_tiny
from T_JEPA.architecture_sweep import ArchitectureConfig, run_grid, summarize_grid
from T_JEPA.plot_architecture import plot_grid


def test_reference_matches_tiny_for_each_seed(tmp_path):
    base = ArchitectureConfig(output_dir=tmp_path, encoder_depth=2)
    for seed in (42, 43):
        config = replace(base, seed=seed)
        actual = config.encoder_builder([5], 2)
        expected = ftransformer_tiny([5], 2, depth=2, seed=seed)
        torch.testing.assert_close(actual.state_dict(), expected.state_dict())


def test_encoder_grid_uses_shared_validation_data(tmp_path):
    cache = tmp_path / "cache"
    _write_synthetic_prepared_cache(cache)
    for kind in ("features", "targets"):
        (cache / f"test_{kind}.parquet").write_bytes(b"sealed")

    out = tmp_path / "grid"
    config = ArchitectureConfig(
        output_dir=out,
        prepared_dir=cache,
        device="cpu",
        batch_size=4,
        pretrain_epochs=1,
        finetune_epochs=2,
    )
    dims, depths, seeds = [24, 48], [1, 2], [42, 43]
    run_grid(config, dims, depths, seeds)
    runs = pd.read_csv(out / "runs.csv")
    groups = ["encoder_embed_dim", "encoder_depth"]
    assert list(runs[groups + ["seed"]].itertuples(index=False, name=None)) == list(
        product(dims, depths, seeds)
    )
    assert runs["preprocessor_hash"].nunique() == 1
    assert set(runs["split"]) == {"validation"}
    assert runs["pair_id"].nunique() == 1
    mixed = runs.copy()
    mixed.loc[0, "pair_id"] = "different-validation-cache"
    with pytest.raises(ValueError, match="pair_id"):
        summarize_grid(mixed)
    with pytest.raises(ValueError, match="pair_id"):
        summarize_grid(runs.drop(columns="pair_id"))
    with pytest.raises(ValueError, match="one run"):
        summarize_grid(runs.iloc[1:])
    with pytest.raises(ValueError, match="one run"):
        summarize_grid(pd.concat([runs, runs]))
    summary = pd.read_csv(out / "summary.csv").set_index(groups)
    assert len(summary) == 4
    assert summary["mae_mean"].is_monotonic_increasing
    for cell, rows in runs.groupby(groups):
        assert summary.loc[cell, "n_seeds"] == len(seeds)
        for metric in ("mae", "rmse"):
            assert summary.loc[cell, f"{metric}_mean"] == pytest.approx(
                rows[metric].mean()
            )
            assert summary.loc[cell, f"{metric}_sd"] == pytest.approx(
                rows[metric].std()
            )

    for row in runs.itertuples():
        dim, depth = row.encoder_embed_dim, row.encoder_depth
        path = out / f"dim-{dim}-depth-{depth}" / "lr-0.001" / f"seed-{row.seed}"
        state = torch.load(path / "best.pt", map_location="cpu", weights_only=True)
        assert state["config"]["encoder_embed_dim"] == dim
        assert state["config"]["seed"] == row.seed
        weights = state["model"]
        for name in ("context_encoder", "target_encoder"):
            assert weights[f"{name}.col_identity"].shape[-1] == dim
            assert (
                sum(
                    k.startswith(f"{name}.blocks.") and k.endswith("attn.qkv.weight")
                    for k in weights
                )
                == depth
            )
        assert weights["predictor.predictor_embed.weight"].shape == (48, dim)
        history = json.loads((path / "history.json").read_text())
        assert row.mae == pytest.approx(min(h["validation"]["mae"] for h in history))
    with pytest.raises(FileExistsError):
        run_grid(config, dims, depths, seeds)


@pytest.mark.parametrize(
    "dims, depths", [([32], [2]), ([24, 24], [1]), ([24], [0]), ([24], [1, 1])]
)
def test_invalid_grid_fails_before_training(tmp_path, dims, depths):
    config = ArchitectureConfig(output_dir=tmp_path / "out", prepared_dir=tmp_path)
    with pytest.raises(ValueError):
        run_grid(config, dims, depths, [42])
    assert not config.output_dir.exists()


def test_single_seed_plot(tmp_path):
    pytest.importorskip("matplotlib")
    row = {
        "encoder_embed_dim": 48,
        "encoder_depth": 1,
        "seed": 42,
        "pretrain_lr": 0.001,
        "train_rows": 8,
        "rows": 4,
        "preprocessor_hash": "sample",
        "pair_id": "validation-sample",
        "split": "validation",
        "mae": 1.8,
        "rmse": 2.7,
    }
    pd.DataFrame([row]).to_csv(tmp_path / "runs.csv", index=False)
    assert plot_grid(tmp_path).read_bytes().startswith(b"\x89PNG")
