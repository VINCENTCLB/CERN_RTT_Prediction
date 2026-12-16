import json
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import optuna
import pyarrow as pa
import pyarrow.parquet as pq
import torch
import yaml

from MLP.prepare import FullDataPreparation
from MLP.train import FullMlpRun, load_config
from MLP.train import main as mlp_main
from MLP.tune import MlpTuning
from MLP.tune import main as tune_main
from processing.batches import LabeledBatches
from processing.preprocessor import FullPreprocessor


def flow(name, start, end, end_rtt, application="known", source="192.0.2.10"):
    return {
        "flow_id": name,
        "flow_start": start,
        "flow_end": end,
        "start_rtt": 4.0,
        "end_rtt": end_rtt,
        "delta_rtt": end_rtt - 4.0,
        "meta.src_ip": source,
        "meta.dst_ip": "2001:db8::1",
        "meta.src_port": 1000,
        "meta.dst_port": 1094,
        "meta.cric.src.name": None,
        "meta.cric.dst.name": "site",
        "meta.cric.src.asn": None,
        "meta.cric.dst.asn": 123,
        "meta.application": application,
        "meta.experiment_name": "cms",
        "meta.activity_id": 1,
        "meta.ip_version": 4,
        "meta.syslog.hostname": "host",
    }


class FullMlpTests(unittest.TestCase):
    def test_full_preparation_and_resume(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            dataset = root / "student_dataset"
            dataset.mkdir()
            rows = [
                flow("a", "2026-01-01T12:00:00Z", "2026-01-01T13:00:00Z", 5),
                flow("b", "2026-01-01T14:00:00Z", "2026-01-01T15:00:00Z", 0),
                flow("c", "2026-01-01T16:00:00Z", "2026-01-03T13:00:00Z", 5),
                flow(
                    "d", "2026-01-01T18:00:00Z", "2026-01-01T19:00:00Z", 2, None, None
                ),
                flow(
                    "e",
                    "2026-01-03T12:00:00Z",
                    "2026-01-03T13:00:00Z",
                    6,
                    "new",
                    "203.0.113.1",
                ),
                flow("f", "2026-01-03T14:00:00Z", "2026-01-05T13:00:00Z", 6),
                flow(
                    "g",
                    "2026-01-05T12:00:00Z",
                    "2026-01-07T13:00:00Z",
                    7,
                    "new",
                    "203.0.113.1",
                ),
                flow("h", "2026-01-05T14:00:00Z", "2026-01-05T15:00:00Z", 0),
            ]
            pq.write_table(pa.Table.from_pylist(rows), dataset / "flows.parquet")
            splits = {
                "train_end_inclusive": "2026-01-02T00:00:00Z",
                "validation_end_inclusive": "2026-01-04T00:00:00Z",
            }
            (dataset / "splits.json").write_text(json.dumps(splits))
            prepared = root / "prepared"
            FullDataPreparation(dataset, prepared).run()
            preprocessor = FullPreprocessor.load(prepared / "preprocessor.json")
            second_preparation = root / "second_preparation"
            FullDataPreparation(dataset, second_preparation).run()
            mixed = root / "mixed"
            mixed.mkdir()
            shutil.copyfile(
                prepared / "train_features.parquet", mixed / "train_features.parquet"
            )
            shutil.copyfile(
                second_preparation / "train_targets.parquet",
                mixed / "train_targets.parquet",
            )
            feature_ids = pq.read_table(
                mixed / "train_features.parquet", columns=["row_id"]
            )
            target_ids = pq.read_table(
                mixed / "train_targets.parquet", columns=["row_id"]
            )
            self.assertEqual(
                feature_ids.column("row_id").to_pylist(),
                target_ids.column("row_id").to_pylist(),
            )
            with self.assertRaisesRegex(ValueError, "pair IDs"):
                LabeledBatches(mixed, "train", 8, preprocessor.category_sizes())
            summary = json.loads((prepared / "preparation.json").read_text())
            self.assertEqual(
                summary["counts"], {"train": 2, "validation": 1, "test": 1}
            )
            source = pq.read_table(prepared / "source.parquet").to_pydict()
            self.assertNotIn("src_broad", source)
            self.assertCountEqual(
                source["src_prefix"],
                ["192.0.0.0/16", None, "203.0.0.0/16", "203.0.0.0/16"],
            )
            self.assertEqual(source["dst_prefix"], ["2001:d00::/24"] * 4)

            self.assertEqual(
                preprocessor.category_columns[:2], ["src_prefix", "dst_prefix"]
            )
            self.assertEqual(len(preprocessor.category_columns), 7)
            for column in (
                "meta.cric.src.name",
                "meta.cric.dst.name",
                "meta.cric.src.asn",
                "meta.cric.dst.asn",
            ):
                self.assertNotIn(column, source)
                self.assertNotIn(column, preprocessor.vocabularies)
            self.assertNotIn("new", preprocessor.vocabularies["meta.application"])
            train = LabeledBatches(prepared, "train", 8, preprocessor.category_sizes())
            validation = LabeledBatches(
                prepared, "validation", 8, preprocessor.category_sizes()
            )
            x_num, x_cat, y = next(train.batches(2))
            self.assertTrue(np.isfinite(x_num.numpy()).all())
            self.assertEqual(sorted(y.tolist()), [-2.0, 1.0])
            app = preprocessor.category_columns.index("meta.application")
            self.assertEqual(sorted(x_cat[:, app].tolist()), [0, 2])
            _, val_cat, _ = next(validation.batches(2))
            self.assertEqual(val_cat[0, app], 1)
            prefix = preprocessor.category_columns.index("src_prefix")
            self.assertEqual(val_cat[0, prefix], 1)
            self.assertEqual(sorted(x_cat[:, prefix].tolist()), [0, 2])
            self.assertEqual(
                set(preprocessor.vocabularies["src_prefix"]), {"192.0.0.0/16"}
            )
            train.close()
            validation.close()

            test_features = prepared / "test_features.parquet"
            sealed_features = prepared / "sealed_test_features.parquet"
            test_targets = prepared / "test_targets.parquet"
            sealed_targets = prepared / "sealed_test_targets.parquet"
            test_features.rename(sealed_features)
            test_targets.rename(sealed_targets)

            config_path = root / "mlp.yaml"
            config = {
                "embedding_dim": 4,
                "hidden_width": 16,
                "learning_rate": 0.0005,
                "dropout": 0.0,
                "weight_decay": 0.0,
                "loss": "mae",
                "batch_size": 2,
                "epochs": 1,
                "patience": 1,
            }
            config_path.write_text(yaml.safe_dump(config))
            invalid_config = {**config, "learning_rate": -0.1}
            config_path.write_text(yaml.safe_dump(invalid_config))
            with self.assertRaisesRegex(ValueError, "learning_rate must be positive"):
                load_config(config_path)
            config_path.write_text(yaml.safe_dump(config))
            configured_output = root / "configured"
            with patch(
                "sys.argv",
                [
                    "MLP.train",
                    "--config",
                    str(config_path),
                    "--seed",
                    "7",
                    "--device",
                    "cpu",
                    "--data-dir",
                    str(prepared),
                    "--output-dir",
                    str(configured_output),
                ],
            ):
                mlp_main()
            configured = torch.load(configured_output / "best.pt", weights_only=False)
            self.assertEqual(configured["embedding_dim"], 4)
            self.assertEqual(configured["hidden_width"], 16)
            self.assertEqual(configured["learning_rate"], 0.0005)
            self.assertEqual(configured["optimizer"]["param_groups"][0]["lr"], 0.0005)
            self.assertEqual(
                configured["model"]["0.weight"].shape,
                (16, 8 + 4 * len(preprocessor.category_columns)),
            )
            self.assertFalse((configured_output / "test_results.json").exists())

            search_path = root / "search.yaml"
            search = {
                "n_trials": 2,
                "sampler_seed": 7,
                "choices": {
                    "learning_rate": [0.0005, 0.001],
                    "embedding_dim": [4],
                    "hidden_width": [16],
                    "weight_decay": [0.0],
                },
            }
            search_path.write_text(yaml.safe_dump(search))
            tuning_output = root / "tuning"
            self.assertFalse(test_features.exists())
            self.assertFalse(test_targets.exists())
            with patch(
                "sys.argv",
                [
                    "MLP.tune",
                    "--config",
                    str(config_path),
                    "--search-config",
                    str(search_path),
                    "--seed",
                    "7",
                    "--data-dir",
                    str(prepared),
                    "--output-dir",
                    str(tuning_output),
                ],
            ):
                tune_main()
            trial_scores = []
            for trial in sorted(tuning_output.glob("trial_*")):
                score = json.loads((trial / "score.json").read_text())
                trial_scores.append(score["validation_mae"])
            self.assertEqual(len(trial_scores), 2)
            summary = json.loads((tuning_output / "summary.json").read_text())
            self.assertEqual(summary["best_validation_mae"], min(trial_scores))
            self.assertEqual(summary["completed_trials"], 2)
            best_config = yaml.safe_load(
                (tuning_output / "best_config.yaml").read_text()
            )
            best_trial = tuning_output / f"trial_{summary['best_trial']:03d}"
            self.assertEqual(
                best_config, yaml.safe_load((best_trial / "config.yaml").read_text())
            )

            resumed_output = root / "tuning_resumed"
            resumed_search = {**search, "n_trials": 3}
            tuning = MlpTuning(
                prepared, resumed_output, config, resumed_search, seed=7, device="cpu"
            )
            original_train_trial = tuning.train_trial
            calls = 0

            def interrupt_after_checkpoint(number, trial_config):
                nonlocal calls
                score = original_train_trial(number, trial_config)
                calls += 1
                if calls == 2:
                    pending_dir = resumed_output / f"trial_{number:03d}"
                    (pending_dir / "results.json").unlink()
                    (pending_dir / "score.json").unlink()
                    raise KeyboardInterrupt
                return score

            with (
                patch.object(
                    tuning, "train_trial", side_effect=interrupt_after_checkpoint
                ),
                self.assertRaises(KeyboardInterrupt),
            ):
                tuning.run()

            journal_path = str(resumed_output / "study.log")
            backend = optuna.storages.journal.JournalFileBackend(
                journal_path,
                lock_obj=optuna.storages.journal.JournalFileOpenLock(journal_path),
            )
            storage = optuna.storages.JournalStorage(backend)
            study = optuna.create_study(
                study_name="mlp",
                storage=storage,
                direction="minimize",
                load_if_exists=True,
            )
            pending = study.get_trials(states=(optuna.trial.TrialState.RUNNING,))
            self.assertEqual(len(pending), 1)
            pending_dir = resumed_output / f"trial_{pending[0].number:03d}"
            checkpoint_time = (pending_dir / "last.pt").stat().st_mtime_ns

            tuning.run()
            completed = study.get_trials(states=(optuna.trial.TrialState.COMPLETE,))
            self.assertEqual(len(completed), 3)
            self.assertTrue((pending_dir / "score.json").exists())
            self.assertEqual(
                (pending_dir / "last.pt").stat().st_mtime_ns, checkpoint_time
            )
            tuning.run()
            self.assertEqual(
                len(study.get_trials(states=(optuna.trial.TrialState.COMPLETE,))), 3
            )
            with self.assertRaisesRegex(ValueError, "Study settings changed"):
                MlpTuning(
                    prepared,
                    resumed_output,
                    config,
                    resumed_search,
                    seed=8,
                    device="cpu",
                ).run()

            first_epoch_output = root / "tuning_first_epoch"
            first_epoch_tuning = MlpTuning(
                prepared,
                first_epoch_output,
                {**config, "epochs": 2},
                {**search, "n_trials": 1},
                seed=7,
                device="cpu",
            )
            save_checkpoint = FullMlpRun.checkpoint

            def stop_after_first_best(run, path, epoch, best_mae, history=None):
                save_checkpoint(run, path, epoch, best_mae, history)
                if path.name == "best.pt" and epoch == 1:
                    raise KeyboardInterrupt

            with (
                patch.object(FullMlpRun, "checkpoint", stop_after_first_best),
                self.assertRaises(KeyboardInterrupt),
            ):
                first_epoch_tuning.run()
            first_trial_dir = first_epoch_output / "trial_000"
            self.assertTrue((first_trial_dir / "best.pt").exists())
            self.assertFalse((first_trial_dir / "last.pt").exists())
            first_batch_log = first_trial_dir / "batches_epoch_1.csv"
            first_batch_log.unlink()
            first_epoch_tuning.run()
            self.assertFalse(first_batch_log.exists())
            self.assertTrue((first_trial_dir / "batches_epoch_2.csv").exists())
            self.assertEqual(
                torch.load(first_trial_dir / "last.pt", weights_only=False)["epoch"],
                2,
            )
            self.assertTrue((first_trial_dir / "results.json").exists())

            wrong_size = FullMlpRun(prepared, configured_output, loss="mae")
            with self.assertRaisesRegex(ValueError, "Checkpoint model settings"):
                wrong_size.restore(configured_output / "best.pt")
            wrong_size.close()
            if torch.cuda.is_available():
                gpu = FullMlpRun(
                    prepared,
                    root / "gpu",
                    epochs=1,
                    batch_size=2,
                    embedding_dim=4,
                    hidden_width=16,
                    learning_rate=0.0005,
                    device="cuda",
                )
                gpu.run()
                self.assertIn(
                    "cuda_rng_state",
                    torch.load(
                        root / "gpu" / "last.pt", map_location="cpu", weights_only=False
                    ),
                )
                gpu.close()
            else:
                with self.assertRaisesRegex(RuntimeError, "CUDA is not available"):
                    FullMlpRun(prepared, root / "gpu", device="cuda")

            output = root / "run"
            output.mkdir()
            first = FullMlpRun(prepared, output, epochs=2, batch_size=2)
            for numbers, categories, labels in first.splits["train"].batches(2):
                first.model.train_batch(numbers, categories, labels)
            mae = first.evaluate("validation")["mlp"]["mae"]
            first.checkpoint(output / "best.pt", 1, mae)
            first.checkpoint(output / "last.pt", 1, mae)
            with self.assertRaisesRegex(RuntimeError, "Finish or resume training"):
                first.evaluate_test()
            first.close()
            resumed = FullMlpRun(prepared, output, epochs=2, batch_size=2)
            results = resumed.run(resume=True)
            self.assertEqual(results["rows"], {"train": 2, "validation": 1})
            self.assertNotIn("test", results)
            self.assertFalse((output / "test_results.json").exists())
            self.assertEqual(resumed.restore(output / "last.pt")[0], 2)
            with self.assertRaisesRegex(ValueError, "already completed"):
                resumed.run(resume=True)
            resumed.close()
            mae_run = FullMlpRun(prepared, output, epochs=2, batch_size=2, loss="mae")
            with self.assertRaisesRegex(ValueError, "Checkpoint loss"):
                mae_run.restore(output / "last.pt")
            for numbers, categories, labels in mae_run.splits["train"].batches(2):
                mae_run.model.train_batch(numbers, categories, labels)
            mae_run.close()

            regularized_output = root / "regularized"
            regularized = FullMlpRun(
                prepared,
                regularized_output,
                epochs=1,
                batch_size=2,
                loss="mae",
                dropout=0.2,
                weight_decay=0.001,
            )
            regularized.run()
            regularized.close()
            history = json.loads((regularized_output / "history.json").read_text())
            self.assertEqual(len(history), 1)
            self.assertIn("train_eval", history[0])
            batch_log = (regularized_output / "batches_epoch_1.csv").read_text()
            self.assertIn("train_step", batch_log)
            self.assertIn("train_eval", batch_log)
            self.assertIn("validation", batch_log)
            wrong_regularization = FullMlpRun(prepared, regularized_output, loss="mae")
            with self.assertRaisesRegex(ValueError, "Checkpoint regularization"):
                wrong_regularization.restore(regularized_output / "last.pt")
            wrong_regularization.close()

            early_output = root / "early_stop"
            early_output.mkdir()
            early = FullMlpRun(
                prepared, early_output, epochs=8, batch_size=2, patience=3
            )
            early.checkpoint(early_output / "best.pt", 2, 4.0)
            saved_history = [
                {"epoch": i, "validation": {"mae": value}}
                for i, value in enumerate((5.0, 4.0, 4.0), start=1)
            ]
            early.checkpoint(early_output / "last.pt", 3, 4.0, saved_history)
            (early_output / "history.json").write_text(json.dumps(saved_history[:2]))

            def scripted_evaluate(
                split, writer=None, epoch=None, phase=None, max_batches=None
            ):
                values = {4: 4.5, 5: 4.0}
                mae = values[epoch] if split == "validation" and epoch else 1.0
                return {"mlp": {"mae": mae, "rmse": mae}}

            with patch.object(early, "evaluate", side_effect=scripted_evaluate):
                early_results = early.run(resume=True)
            self.assertEqual(early_results["stopped_epoch"], 5)
            self.assertEqual(early_results["stop_reason"], "early_stopping")
            self.assertEqual(early_results["best_epoch"], 2)
            self.assertFalse((early_output / "batches_epoch_6.csv").exists())
            early.close()

            no_stop_output = root / "no_stop"
            no_stop = FullMlpRun(
                prepared, no_stop_output, epochs=4, batch_size=2, patience=0
            )
            with patch.object(
                no_stop,
                "evaluate",
                side_effect=lambda *args, **kwargs: {"mlp": {"mae": 4.0, "rmse": 4.0}},
            ):
                no_stop_results = no_stop.run()
            self.assertEqual(no_stop_results["stopped_epoch"], 4)
            self.assertEqual(no_stop_results["stop_reason"], "max_epochs")
            no_stop.close()

            reset_output = root / "reset_stop"
            reset = FullMlpRun(
                prepared, reset_output, epochs=8, batch_size=2, patience=3
            )
            scores = (5.0, 4.0, 4.0, 3.0, 3.0, 3.0, 3.0)

            def reset_evaluate(
                split, writer=None, epoch=None, phase=None, max_batches=None
            ):
                mae = scores[epoch - 1] if split == "validation" and epoch else 1.0
                return {"mlp": {"mae": mae, "rmse": mae}}

            with patch.object(reset, "evaluate", side_effect=reset_evaluate):
                reset_results = reset.run()
            self.assertEqual(reset_results["best_epoch"], 4)
            self.assertEqual(reset_results["stopped_epoch"], 7)
            reset.close()

            continuous_output = root / "continuous"
            continuous = FullMlpRun(
                prepared,
                continuous_output,
                epochs=3,
                batch_size=1,
                seed=42,
                dropout=0.3,
                patience=0,
            )
            continuous.run()
            continuous.close()

            best_only_output = root / "best_only"
            best_only = FullMlpRun(
                prepared,
                best_only_output,
                epochs=3,
                batch_size=1,
                seed=42,
                dropout=0.3,
                patience=0,
            )
            save_checkpoint = best_only.checkpoint

            def interrupt_after_best(path, epoch, best_mae, history=None):
                save_checkpoint(path, epoch, best_mae, history)
                if path.name == "best.pt" and epoch == 1:
                    raise RuntimeError("simulated interruption")

            with (
                patch.object(best_only, "checkpoint", interrupt_after_best),
                self.assertRaisesRegex(RuntimeError, "simulated interruption"),
            ):
                best_only.run()
            best_only.close()
            self.assertFalse((best_only_output / "last.pt").exists())
            saved_best = torch.load(best_only_output / "best.pt", weights_only=False)
            self.assertEqual(saved_best["seed"], 42)
            self.assertEqual(saved_best["batch_size"], 1)
            self.assertEqual(saved_best["history"][-1]["epoch"], 1)

            legacy_output = root / "legacy"
            legacy_output.mkdir()
            legacy_state = saved_best.copy()
            legacy_state.pop("seed")
            legacy_state.pop("batch_size")
            torch.save(legacy_state, legacy_output / "best.pt")
            legacy_run = FullMlpRun(
                prepared, legacy_output, epochs=3, batch_size=1, seed=42, dropout=0.3
            )
            with self.assertRaisesRegex(ValueError, "lacks saved seed or batch size"):
                legacy_run.run(resume=True)
            legacy_run.close()

            wrong_seed = FullMlpRun(
                prepared, best_only_output, epochs=3, batch_size=1, seed=43, dropout=0.3
            )
            with self.assertRaisesRegex(ValueError, "Checkpoint seed"):
                wrong_seed.run(resume=True)
            wrong_seed.close()

            resumed_best = FullMlpRun(
                prepared,
                best_only_output,
                epochs=3,
                batch_size=1,
                seed=42,
                dropout=0.3,
                patience=0,
            )
            resumed_best.run(resume=True)
            x_num, x_cat, _ = next(resumed_best.splits["train"].batches(2))
            np.testing.assert_array_equal(
                resumed_best.model.predict_batch(x_num, x_cat),
                continuous.model.predict_batch(x_num, x_cat),
            )
            self.assertEqual(
                json.loads((best_only_output / "results.json").read_text())["seed"], 42
            )
            resumed_best.close()

            newer_best_output = root / "newer_best"
            newer_best = FullMlpRun(
                prepared,
                newer_best_output,
                epochs=3,
                batch_size=1,
                seed=42,
                dropout=0.3,
                patience=0,
            )
            save_checkpoint = newer_best.checkpoint

            def interrupt_after_second_best(path, epoch, best_mae, history=None):
                save_checkpoint(path, epoch, best_mae, history)
                if path.name == "best.pt" and epoch == 2:
                    raise RuntimeError("simulated interruption")

            original_evaluate = newer_best.evaluate

            def improving_validation(
                split, writer=None, epoch=None, phase=None, max_batches=None
            ):
                scores = original_evaluate(split, writer, epoch, phase, max_batches)
                if split == "validation" and epoch in (1, 2):
                    scores["mlp"]["mae"] = 5.0 - epoch
                return scores

            with (
                patch.object(newer_best, "checkpoint", interrupt_after_second_best),
                patch.object(newer_best, "evaluate", side_effect=improving_validation),
                self.assertRaisesRegex(RuntimeError, "simulated interruption"),
            ):
                newer_best.run()
            newer_best.close()
            self.assertEqual(
                torch.load(newer_best_output / "last.pt", weights_only=False)["epoch"],
                1,
            )
            self.assertEqual(
                torch.load(newer_best_output / "best.pt", weights_only=False)["epoch"],
                2,
            )

            resumed_newer = FullMlpRun(
                prepared,
                newer_best_output,
                epochs=3,
                batch_size=1,
                seed=42,
                dropout=0.3,
                patience=0,
            )
            with patch.object(
                resumed_newer.model,
                "train_batch",
                wraps=resumed_newer.model.train_batch,
            ) as train_batch:
                resumed_newer.run(resume=True)
            self.assertEqual(train_batch.call_count, 2)
            resumed_state = torch.load(
                newer_best_output / "last.pt", weights_only=False
            )
            continuous_state = torch.load(
                continuous_output / "last.pt", weights_only=False
            )
            for part in ("model", "embeddings"):
                for key in continuous_state[part]:
                    self.assertTrue(
                        torch.equal(
                            resumed_state[part][key], continuous_state[part][key]
                        )
                    )
            resumed_newer.close()

            interrupted_output = root / "interrupted"
            interrupted = FullMlpRun(
                prepared,
                interrupted_output,
                epochs=3,
                batch_size=1,
                seed=42,
                dropout=0.3,
                patience=0,
            )
            write_text = Path.write_text

            def interrupt_after_checkpoint(path, data, *args, **kwargs):
                if (
                    path == interrupted_output / "history.json"
                    and json.loads(data)[-1]["epoch"] == 2
                ):
                    raise RuntimeError("simulated interruption")
                return write_text(path, data, *args, **kwargs)

            with (
                patch.object(Path, "write_text", interrupt_after_checkpoint),
                self.assertRaisesRegex(RuntimeError, "simulated interruption"),
            ):
                interrupted.run()
            interrupted.close()
            stale_history = json.loads(
                (interrupted_output / "history.json").read_text()
            )
            self.assertEqual(stale_history[-1]["epoch"], 1)
            saved = torch.load(interrupted_output / "last.pt", weights_only=False)
            self.assertEqual(saved["epoch"], 2)
            self.assertEqual(saved["history"][-1]["epoch"], 2)

            wrong_seed = FullMlpRun(
                prepared,
                interrupted_output,
                epochs=3,
                batch_size=1,
                seed=43,
                dropout=0.3,
                patience=0,
            )
            with self.assertRaisesRegex(ValueError, "Checkpoint seed"):
                wrong_seed.run(resume=True)
            wrong_seed.close()

            wrong_batch = FullMlpRun(
                prepared,
                interrupted_output,
                epochs=3,
                batch_size=2,
                seed=42,
                dropout=0.3,
                patience=0,
            )
            with self.assertRaisesRegex(ValueError, "Checkpoint batch size"):
                wrong_batch.run(resume=True)
            wrong_batch.close()

            resumed_dropout = FullMlpRun(
                prepared,
                interrupted_output,
                epochs=3,
                batch_size=1,
                seed=42,
                dropout=0.3,
                patience=0,
            )
            resumed_dropout.run(resume=True)
            self.assertEqual(
                json.loads((interrupted_output / "history.json").read_text()),
                json.loads((continuous_output / "history.json").read_text()),
            )
            x_num, x_cat, _ = next(resumed_dropout.splits["train"].batches(2))
            np.testing.assert_array_equal(
                resumed_dropout.model.predict_batch(x_num, x_cat),
                continuous.model.predict_batch(x_num, x_cat),
            )
            full_last = torch.load(continuous_output / "last.pt", weights_only=False)
            resumed_last = torch.load(
                interrupted_output / "last.pt", weights_only=False
            )
            for part in ("model", "embeddings"):
                for key in full_last[part]:
                    self.assertTrue(
                        torch.equal(full_last[part][key], resumed_last[part][key])
                    )
            resumed_dropout.close()

            sealed_features.rename(test_features)
            sealed_targets.rename(test_targets)
            with (
                patch(
                    "sys.argv",
                    [
                        "MLP.train",
                        "--data-dir",
                        str(prepared),
                        "--output-dir",
                        str(output),
                        "--config",
                        str(config_path),
                        "--seed",
                        "42",
                        "--evaluate-test",
                    ],
                ),
                self.assertRaisesRegex(ValueError, "Checkpoint loss"),
            ):
                mlp_main()
            default_config = {
                **config,
                "embedding_dim": 8,
                "hidden_width": 32,
                "learning_rate": 0.001,
                "loss": "huber",
                "epochs": 2,
                "patience": 3,
            }
            config_path.write_text(yaml.safe_dump(default_config))
            with patch(
                "sys.argv",
                [
                    "MLP.train",
                    "--data-dir",
                    str(prepared),
                    "--output-dir",
                    str(output),
                    "--config",
                    str(config_path),
                    "--seed",
                    "42",
                    "--evaluate-test",
                ],
            ):
                mlp_main()
            test_results = json.loads((output / "test_results.json").read_text())
            self.assertEqual(test_results["best_epoch"], results["best_epoch"])
            self.assertTrue(np.isfinite(test_results["test"]["mlp"]["mae"]))

            target_path = prepared / "test_targets.parquet"
            target_metadata = pq.read_table(target_path).schema.metadata
            wrong_ids = pa.table(
                {
                    "row_id": pa.array([99], type=pa.int64()),
                    "y": pa.array([3.0], type=pa.float64()),
                }
            )
            pq.write_table(
                wrong_ids.replace_schema_metadata(target_metadata), target_path
            )
            misaligned = LabeledBatches(
                prepared, "test", 8, preprocessor.category_sizes()
            )
            with self.assertRaisesRegex(ValueError, "row IDs differ"):
                list(misaligned.batches(2))
            misaligned.close()

    def test_tuning_resume_keeps_trial_configs(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            config = {
                "epochs": 1,
                "batch_size": 1,
                "loss": "mae",
                "dropout": 0.0,
                "weight_decay": 0.0,
                "patience": 0,
                "embedding_dim": 4,
                "hidden_width": 16,
                "learning_rate": 0.001,
            }
            search = {
                "n_trials": 4,
                "sampler_seed": 2026,
                "choices": {
                    "learning_rate": [0.0003, 0.001, 0.003],
                    "embedding_dim": [4, 8, 16],
                    "hidden_width": [32, 64, 128],
                    "weight_decay": [0.0, 1e-6, 1e-5, 1e-4],
                },
            }

            full_output = root / "full"
            full = MlpTuning(root, full_output, config, search, seed=42, device="cpu")
            full.train_trial = lambda number, trial_config: float(number + 1)
            full.run()

            resumed_output = root / "resumed"
            stopped = MlpTuning(
                root, resumed_output, config, search, seed=42, device="cpu"
            )
            calls = 0

            def interrupt_second_trial(number, trial_config):
                nonlocal calls
                calls += 1
                if calls == 2:
                    raise KeyboardInterrupt
                return float(number + 1)

            stopped.train_trial = interrupt_second_trial
            with self.assertRaises(KeyboardInterrupt):
                stopped.run()

            resumed = MlpTuning(
                root, resumed_output, config, search, seed=42, device="cpu"
            )
            resumed.train_trial = lambda number, trial_config: float(number + 1)
            resumed.run()

            def trial_configs(output):
                journal_path = str(output / "study.log")
                backend = optuna.storages.journal.JournalFileBackend(
                    journal_path,
                    lock_obj=optuna.storages.journal.JournalFileOpenLock(journal_path),
                )
                storage = optuna.storages.JournalStorage(backend)
                study = optuna.load_study(study_name="mlp", storage=storage)
                return [trial.params for trial in study.trials]

            full_configs = trial_configs(full_output)
            self.assertEqual(len(full_configs), 4)
            self.assertEqual(trial_configs(resumed_output), full_configs)


if __name__ == "__main__":
    unittest.main()
