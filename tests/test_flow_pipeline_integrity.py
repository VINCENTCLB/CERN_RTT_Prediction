"""Regression tests for split integrity, evaluation and interrupted training."""
import json
import shutil
import sys

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch
from test_full_mlp import flow

from autoencoder import pretrain, probe
from autoencoder.compare import compare
from experiments.mlp.sample import load_split
from experiments.tiny_jepa import prepare as tiny_prepare
from experiments.tiny_jepa import run as tiny_run
from MLP.prepare import FullDataPreparation
from processing.preprocessor import FullPreprocessor
from T_JEPA.JEPA import JEPA
from T_JEPA.run_JEPA import (
    JepaExperimentConfig,
    JepaPipelineRunner,
    default_disjoint_mask_sampler,
)


@pytest.fixture
def raw(tmp_path):
    data = tmp_path / "source" / "student_dataset"
    data.mkdir(parents=True)
    (data / "splits.json").write_text(json.dumps({
        "train_end_inclusive": "2026-01-02T00:00:00Z",
        "validation_end_inclusive": "2026-01-04T00:00:00Z",
    }))
    rows = []
    for day, deltas in [(1, range(1, 9)), (3, [-50, -51, -52]), (5, [-90, -91, -92])]:
        for minute, delta in enumerate(deltas):
            date = f"2026-01-{day:02d}"
            row = flow(
                f"{day}-{minute}", f"{date}T12:{minute:02d}:00Z",
                f"{date}T13:{minute:02d}:00Z", 200 + delta,
            )
            row.update(start_rtt=200.0, delta_rtt=float(delta))
            rows.append(row)
    pq.write_table(pa.Table.from_pylist(rows), data / "flows.parquet")
    return data


def prepare(raw, output):
    FullDataPreparation(raw, output).run()
    return output


@pytest.fixture
def cache(raw, tmp_path):
    return prepare(raw, tmp_path / "prepared")


def change_held_out_rows(raw):
    path = raw / "flows.parquet"
    original = pq.read_table(path)
    rows = original.to_pylist()
    for row in rows:
        if row["flow_start"][:10] in {"2026-01-03", "2026-01-05"}:
            row["flow_id"] = "another-flow-" + row["flow_id"]
            row["start_rtt"] += 700
            row["delta_rtt"] += 29
            row["end_rtt"] = int(row["start_rtt"] + row["delta_rtt"])
            row["meta.application"] = "held-out-only"
    pq.write_table(pa.Table.from_pylist(rows, schema=original.schema), path)


def jepa(output, cache=None, **overrides):
    settings = dict(
        output_dir=output, prepared_dir=cache, device="cpu", save_plots=False,
        seed=42, batch_size=8, pretrain_epochs=1, finetune_epochs=4, patience=0,
        encoder_depth=1, predictor_depth=1, head_lr=0.015,
    )
    return JepaPipelineRunner(JepaExperimentConfig(**(settings | overrides)))


def train_autoencoder(cache, directory, seed=42):
    config = dict(epochs=1, batch_size=8, embed_dim=8, num_heads=2, depth=1,
                  hidden_width=8, mask_ratio=0.3, lr=0.001, weight_decay=0)
    return pretrain.train(cache, directory, config, seed, "cpu")


def test_batched_masks_are_disjoint_sorted_and_reproducible():
    sampler = default_disjoint_mask_sampler(8, 5)
    torch.manual_seed(42)
    context, target = sampler(128, 15, "cpu")
    torch.manual_seed(42)
    again = sampler(128, 15, "cpu")
    assert torch.equal(context, again[0]) and torch.equal(target, again[1])
    assert context.shape == (128, 8) and target.shape == (128, 5)
    assert len(context.unique(dim=0)) > 1
    for indices in (context, target):
        assert (indices[:, 1:] > indices[:, :-1]).all()
    assert not (context[:, :, None] == target[:, None, :]).any()


def test_frozen_cache_preserves_batches_and_scores(cache, tmp_path):
    for kind in ("features", "targets"):
        path = cache / f"train_{kind}.parquet"
        pq.write_table(pq.read_table(path), path, row_group_size=3)
    ckpt = train_autoencoder(cache, tmp_path / "encoder")
    settings = dict(
        epochs=3, batch_size=2, hidden_width=8, patience=3, lr=0.001, weight_decay=0
    )

    def run(cached):
        scores = probe.train(
            cache,
            ckpt,
            tmp_path / f"ae-{cached}",
            settings,
            42,
            "cpu",
            cache_embeddings=cached,
        )
        runner = jepa(
            tmp_path / f"jepa-{cached}",
            cache,
            batch_size=2,
            cache_embeddings=cached,
            include_test=True,
        )
        results = runner.run()
        return [e["mae"] for e in scores["history"]] + [
            results[split]["jepa"]["mae"] for split in ("validation", "test")
        ]

    assert run(True) == pytest.approx(run(False), abs=1e-5)


def test_live_encoder_bypasses_cache_and_diagnostics_are_bounded(
    cache, tmp_path, monkeypatch
):
    from T_JEPA import run_JEPA

    monkeypatch.setattr(
        run_JEPA, "FrozenBatches", lambda *args: pytest.fail("Cached trainable encoder")
    )
    calls = []
    original = JEPA.compute_collapse_metrics

    def measure(latents):
        calls.append(len(latents))
        return original(latents)

    monkeypatch.setattr(JEPA, "compute_collapse_metrics", staticmethod(measure))
    jepa(
        tmp_path / "live",
        cache,
        batch_size=2,
        log_collapse_every=1,
        cache_embeddings=True,
        freeze_encoder=False,
        finetune_epochs=1,
    ).run()
    assert calls == [2, 1]  # Last training and last validation batches.


@pytest.mark.parametrize("model", ["ae", "jepa"])
def test_pretrain_resume_matches_uninterrupted(model, cache, tmp_path, monkeypatch):
    from T_JEPA import run_JEPA

    def run(folder, resume=False, seed=42):
        if model == "jepa":
            jepa(folder, cache, seed=seed, pretrain_epochs=2, batch_size=3).run(
                resume=resume
            )
            return
        cfg = dict(
            epochs=2,
            batch_size=3,
            embed_dim=8,
            num_heads=2,
            depth=1,
            hidden_width=8,
            mask_ratio=0.3,
            lr=0.001,
            weight_decay=0,
        )
        pretrain.train(cache, folder, cfg, seed, "cpu", resume=resume)

    full, interrupted = tmp_path / "full", tmp_path / "interrupted"
    run(full)
    module = pretrain if model == "ae" else run_JEPA
    save = module.save_pretraining

    def power_loss(*args):
        save(*args)
        raise InterruptedError

    with monkeypatch.context() as patch:
        patch.setattr(module, "save_pretraining", power_loss)
        with pytest.raises(InterruptedError):
            run(interrupted)
    with pytest.raises(ValueError, match="settings"):
        run(interrupted, resume=True, seed=43)
    run(interrupted, resume=True)
    for name in ("last.pt", "best.pt"):
        original = torch.load(full / name, weights_only=True)
        resumed = torch.load(interrupted / name, weights_only=True)
        torch.testing.assert_close(original["model"], resumed["model"], rtol=0, atol=0)


def test_feature_blocks_preserve_order_tail_and_null_checks(cache):
    path = cache / "train_features.parquet"
    table = pq.read_table(path)
    prep = FullPreprocessor.load(cache / "preprocessor.json")

    def read():
        return list(
            tiny_run.read_features(
                path, 3, len(prep.numeric_columns), prep.category_sizes()
            )
        )

    pq.write_table(table, path, row_group_size=2)
    batches = read()
    assert [len(x) for _, x, _ in batches] == [3, 3, 2]
    assert [i for ids, _, _ in batches for i in ids] == table["row_id"].to_pylist()
    assert torch.cat([x for _, x, _ in batches]).tolist() == table["x_num"].to_pylist()
    assert torch.cat([x for _, _, x in batches]).tolist() == table["x_cat"].to_pylist()
    rows = table.to_pylist()
    rows[-1]["x_cat"][0] = None
    pq.write_table(pa.Table.from_pylist(rows, schema=table.schema), path)
    with pytest.raises(ValueError, match="numeric values"):
        read()


def test_held_out_changes_leave_training_unchanged(raw, cache, tmp_path):
    change_held_out_rows(raw)
    second = prepare(raw, tmp_path / "other")
    assert (cache / "preprocessor.json").read_bytes() == (second / "preprocessor.json").read_bytes()
    for filename in ("train_features.parquet", "train_targets.parquet"):
        assert pq.read_table(cache / filename).equals(pq.read_table(second / filename))
    assert not pq.read_table(cache / "test_targets.parquet").equals(
        pq.read_table(second / "test_targets.parquet")
    )


def test_ae_rejects_test_features_during_pretraining(cache, tmp_path):
    shutil.copyfile(cache / "test_features.parquet", cache / "train_features.parquet")
    assert pq.read_schema(cache / "train_features.parquet").metadata[b"split"] == b"test"
    with pytest.raises(ValueError):
        train_autoencoder(cache, tmp_path / "autoencoder")


def test_mixed_iso_timestamps_match_full_preparation(raw, tmp_path):
    path = raw / "flows.parquet"
    original = pq.read_table(path)
    rows = original.to_pylist()
    for row in rows[::2]:
        row["flow_start"] = row["flow_start"].replace("00Z", "00.123456Z")
    pq.write_table(pa.Table.from_pylist(rows, schema=original.schema), path)
    full = prepare(raw, tmp_path / "full")
    sample = jepa(tmp_path / "sample", dataset_dir=raw, sample_train_rows=8,
                  sample_val_rows=3, sample_hash_threshold=1000).prepare_cache()
    def time_features(directory):
        rows = pq.read_table(directory / "source.parquet").to_pylist()
        return {r["delta_rtt"]: (r["hour_utc"], r["day_of_week_utc"])
                for r in rows if r["split"] == "train"}
    assert time_features(sample) == time_features(full)
    frame, *_ = load_split(tmp_path / "sample/raw_sample/train.parquet",
                           FullPreprocessor.load(full / "preprocessor.json"))
    assert set(zip(frame["hour_utc"], frame["day_of_week_utc"])) == {(12, 4)}


def test_empty_test_cannot_report_perfect_scores(cache, tmp_path):
    for kind in ("features", "targets"):
        path = cache / f"test_{kind}.parquet"
        empty = pq.read_table(path).slice(0, 0)
        pq.write_table(empty, path)
    path = cache / "preparation.json"
    summary = json.loads(path.read_text())
    summary["counts"]["test"] = 0
    path.write_text(json.dumps(summary))
    with pytest.raises(ValueError, match="[Tt]est"):
        jepa(tmp_path / "run", cache, include_test=True).run()


def test_target_receives_final_optimizer_step(cache, tmp_path):
    output = tmp_path / "one-step"
    output.mkdir()
    runner = jepa(output, cache, ema_tau=0.0, ema_tau_end=0.0)
    runner.preprocessor = FullPreprocessor.load(cache / "preprocessor.json")
    runner._open_loaders(cache)
    try:
        runner.model = runner.build_model(1)
        initial = {name: p.detach().clone() for name, p in runner.model.context_encoder.named_parameters()}
        runner.pretrain(output)
        context = dict(runner.model.context_encoder.named_parameters())
        assert any(not torch.equal(initial[name], p) for name, p in context.items())
        for name, target in runner.model.target_encoder.named_parameters():
            torch.testing.assert_close(target, context[name], rtol=0, atol=0)
    finally:
        runner.close()


def interrupt_after_epoch(runner, monkeypatch, stop_epoch=1):
    original = runner.save_checkpoint
    def save_then_interrupt(path, epoch, metric, **kwargs):
        original(path, epoch, metric, **kwargs)
        if path.name == "last.pt" and epoch == stop_epoch:
            raise InterruptedError("simulated interruption after checkpoint")
    monkeypatch.setattr(runner, "save_checkpoint", save_then_interrupt)
    with pytest.raises(InterruptedError):
        runner.run()


def test_prepared_resume_reproduces_uninterrupted_training(cache, tmp_path, monkeypatch):
    complete = tmp_path / "complete"
    resumed = tmp_path / "resumed"
    jepa(complete, cache).run()
    next_random = torch.rand(4)
    interrupt_after_epoch(jepa(resumed, cache), monkeypatch)
    jepa(resumed, cache).run(resume=True)
    torch.testing.assert_close(torch.rand(4), next_random, rtol=0, atol=0)
    def final_validation(directory):
        history = json.loads((directory / "history.json").read_text())
        return history[-1]["validation"]["mae"]
    assert final_validation(complete) == pytest.approx(final_validation(resumed), abs=1e-6)
    original = torch.load(complete / "last.pt", map_location="cpu", weights_only=False)
    recovered = torch.load(resumed / "last.pt", map_location="cpu", weights_only=False)
    for key, tensor in original["model"].items():
        torch.testing.assert_close(recovered["model"][key], tensor, rtol=0, atol=0)


def test_raw_resume_reuses_its_own_prepared_cache(raw, tmp_path, monkeypatch):
    settings = dict(dataset_dir=raw, sample_train_rows=8, sample_val_rows=3, sample_hash_threshold=1000)
    directory = tmp_path / "raw-run"
    interrupt_after_epoch(jepa(directory, **settings), monkeypatch)
    assert (directory / "last.pt").is_file()
    resumed = jepa(directory, **settings)
    monkeypatch.setattr(resumed, "pretrain", lambda *args: pytest.fail("Repeated pretraining"))
    assert resumed.run(resume=True)["stopped_epoch"] == 4


def test_resume_preserves_early_stopping_at_checkpoint(cache, tmp_path, monkeypatch):
    original_eval = JepaPipelineRunner.evaluate_split

    def constant_validation(runner, split, **kwargs):
        metrics = original_eval(runner, split, **kwargs)
        if kwargs.get("phase") == "validation":
            metrics["jepa"]["mae"] = 1.0
        return metrics

    monkeypatch.setattr(JepaPipelineRunner, "evaluate_split", constant_validation)
    directory = tmp_path / "early-stop"
    interrupt_after_epoch(jepa(directory, cache, patience=1), monkeypatch, stop_epoch=2)
    result = jepa(directory, cache, patience=1).run(resume=True)
    assert (result["best_epoch"], result["stopped_epoch"], result["stop_reason"]) == (1, 2, "early_stopping")


def test_resume_rejects_changed_seed_or_prepared_files(raw, cache, tmp_path, monkeypatch):
    directory = tmp_path / "interrupted"
    interrupt_after_epoch(jepa(directory, cache), monkeypatch)
    with pytest.raises(ValueError, match="seed"):
        jepa(directory, cache, seed=43).run(resume=True)
    second_cache = prepare(raw, tmp_path / "new-preparation")
    with pytest.raises(ValueError, match="prepared"):
        jepa(directory, second_cache).run(resume=True)


def test_older_checkpoint_loads_for_scoring_and_explains_why_resume_fails(cache, tmp_path, monkeypatch):
    directory = tmp_path / "legacy-run"
    runner = jepa(directory, cache)
    interrupt_after_epoch(runner, monkeypatch)
    path = directory / "last.pt"
    weights_only = torch.load(path, map_location="cpu", weights_only=True)
    del weights_only["training"]
    torch.save(weights_only, path)
    assert runner.load_checkpoint(path) == (1, weights_only["best_mae"])
    with pytest.raises(ValueError, match="older checkpoint has no optimizer state"):
        jepa(directory, cache).run(resume=True)


def test_comparison_rejects_different_validation_flows(raw, cache, tmp_path):
    change_held_out_rows(raw)
    other = prepare(raw, tmp_path / "other-validation")
    first_rows, other_rows = [], []
    seeds = [42, 43]
    for seed in seeds:
        pretrained = train_autoencoder(cache, tmp_path / f"encoder-{seed}", seed)
        output = tmp_path / f"probe-{seed}"
        settings = dict(epochs=1, batch_size=8, hidden_width=8, patience=1, lr=0.001, weight_decay=0)
        probe.train(cache, pretrained, output, settings, seed, "cpu")
        for directory, results in [(cache, first_rows), (other, other_rows)]:
            results.append(probe.evaluate(directory, output / "best.pt", "validation", "cpu"))
    with pytest.raises(ValueError):
        compare(first_rows, other_rows, seeds)


def test_collapse_diagnostic_detects_identical_flow_embeddings():
    columns = torch.eye(4)
    eight_identical_flows = columns.unsqueeze(0).repeat(8, 1, 1)
    assert eight_identical_flows.mean(1).var(0, unbiased=False).sum().item() == 0
    metrics = JEPA.compute_collapse_metrics(eight_identical_flows)
    assert metrics["effective_rank"] == pytest.approx(0.0, abs=1e-6)


def test_legacy_tiny_jepa_rejects_mixed_targets(raw, tmp_path, monkeypatch):
    first, second = tmp_path / "first", tmp_path / "second"
    for name in [first, second]:
        if name == second:
            change_held_out_rows(raw)
        monkeypatch.setattr(sys, "argv", [
            "experiments.tiny_jepa.prepare", "--dataset-dir", str(raw), "--output-dir", str(name),
            "--fit-rows", "8", "--train-rows", "8", "--validation-rows", "3",
            "--batch-size", "8", "--hash-threshold", "1000",
        ])
        tiny_prepare.main()
    shutil.copyfile(second / "validation_targets.parquet", first / "validation_targets.parquet")
    monkeypatch.setattr(sys, "argv", [
        "experiments.tiny_jepa.run", "--data-dir", str(first), "--output-dir", str(tmp_path / "tiny-run"),
        "--epochs", "1", "--head-epochs", "1", "--batch-size", "8",
    ])
    with pytest.raises(ValueError):
        tiny_run.main()
