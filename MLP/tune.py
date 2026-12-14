"""Choose MLP settings with validation MAE."""

import argparse
import json
import math
from pathlib import Path

import optuna
import yaml

from MLP.train import FullMlpRun, load_config

TUNED_SETTINGS = ("learning_rate", "embedding_dim", "hidden_width", "weight_decay")


class MlpTuning:
    def __init__(self, data_dir, output_dir, base_config, search, seed, device):
        self.data_dir = data_dir
        self.output_dir = output_dir
        self.base_config = base_config
        self.choices = search["choices"]
        self.n_trials = search["n_trials"]
        self.sampler_seed = search["sampler_seed"]
        self.seed = seed
        self.device = device

    def objective(self, trial):
        config = self.base_config.copy()
        for setting in TUNED_SETTINGS:
            config[setting] = trial.suggest_categorical(setting, self.choices[setting])

        return self.train_trial(trial.number, config)

    def train_trial(self, number, config):
        trial_dir = self.output_dir / f"trial_{number:03d}"
        trial_dir.mkdir(exist_ok=True)
        config_path = trial_dir / "config.yaml"
        config_path.write_text(
            yaml.safe_dump(config, sort_keys=False), encoding="utf-8"
        )

        results_path = trial_dir / "results.json"
        if results_path.exists():
            results = json.loads(results_path.read_text(encoding="utf-8"))
        else:
            last_path = trial_dir / "last.pt"
            best_path = trial_dir / "best.pt"
            if best_path.exists() and not last_path.exists():
                # The first epoch can stop between saving best.pt and last.pt.
                backup = trial_dir / "interrupted_best.pt"
                suffix = 1
                while backup.exists():
                    backup = trial_dir / f"interrupted_best_{suffix}.pt"
                    suffix += 1
                best_path.rename(backup)
            run = FullMlpRun(
                self.data_dir,
                trial_dir,
                seed=self.seed,
                device=self.device,
                **load_config(config_path),
            )
            try:
                results = run.run(resume=last_path.exists())
            finally:
                run.close()

        score = results["validation"]["mlp"]["mae"]
        if not math.isfinite(score):
            raise ValueError("Validation MAE is not finite")
        (trial_dir / "score.json").write_text(
            json.dumps({"validation_mae": score}, indent=2), encoding="utf-8"
        )
        return score

    def run(self):
        self.output_dir.mkdir(parents=True, exist_ok=True)
        manifest = {
            "data_dir": str(self.data_dir),
            "base_config": self.base_config,
            "search": {
                "n_trials": self.n_trials,
                "sampler_seed": self.sampler_seed,
                "choices": self.choices,
            },
            "seed": self.seed,
            "device": self.device,
        }
        manifest_path = self.output_dir / "study_config.json"
        if manifest_path.exists():
            if json.loads(manifest_path.read_text(encoding="utf-8")) != manifest:
                raise ValueError("Study settings changed; use a new output directory")
        elif any(self.output_dir.iterdir()):
            raise ValueError("Output directory already contains another run")
        else:
            manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

        journal_path = str(self.output_dir / "study.log")
        backend = optuna.storages.journal.JournalFileBackend(
            journal_path,
            lock_obj=optuna.storages.journal.JournalFileOpenLock(journal_path),
        )
        storage = optuna.storages.JournalStorage(backend)
        sampler = optuna.samplers.TPESampler(seed=self.sampler_seed, n_startup_trials=4)
        study = optuna.create_study(
            study_name="mlp",
            direction="minimize",
            storage=storage,
            sampler=sampler,
            load_if_exists=True,
        )
        complete = optuna.trial.TrialState.COMPLETE
        running = optuna.trial.TrialState.RUNNING
        for trial in study.get_trials(states=(running,)):
            if set(trial.params) != set(TUNED_SETTINGS):
                study.tell(trial.number, state=optuna.trial.TrialState.FAIL)
                continue
            config = {**self.base_config, **trial.params}
            score = self.train_trial(trial.number, config)
            study.tell(trial.number, score)

        completed = len(study.get_trials(states=(complete,)))
        for _ in range(self.n_trials - completed):
            # A fresh sampler for each trial keeps suggestions stable after a restart.
            study.sampler = optuna.samplers.TPESampler(
                seed=self.sampler_seed + len(study.trials), n_startup_trials=4
            )
            trial = study.ask()
            try:
                score = self.objective(trial)
            except Exception:
                study.tell(trial.number, state=optuna.trial.TrialState.FAIL)
                raise
            study.tell(trial.number, score)

        best_config = {**self.base_config, **study.best_trial.params}
        (self.output_dir / "best_config.yaml").write_text(
            yaml.safe_dump(best_config, sort_keys=False), encoding="utf-8"
        )
        summary = {
            "best_trial": study.best_trial.number,
            "best_validation_mae": study.best_value,
            "completed_trials": len(study.get_trials(states=(complete,))),
        }
        (self.output_dir / "summary.json").write_text(
            json.dumps(summary, indent=2), encoding="utf-8"
        )
        return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--search-config", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()

    try:
        base_config = load_config(args.config.expanduser())
        search = yaml.safe_load(
            args.search_config.expanduser().read_text(encoding="utf-8")
        )
    except (OSError, ValueError, yaml.YAMLError) as error:
        parser.error(str(error))

    if not isinstance(search, dict):
        parser.error("Search config must be a YAML mapping")
    if type(search.get("n_trials")) is not int or search["n_trials"] < 1:
        parser.error("n_trials must be a positive integer")
    if type(search.get("sampler_seed")) is not int:
        parser.error("sampler_seed must be an integer")
    choices = search.get("choices")
    if not isinstance(choices, dict):
        parser.error("choices must be a YAML mapping")
    for setting in TUNED_SETTINGS:
        if not isinstance(choices.get(setting), list) or not choices[setting]:
            parser.error(f"{setting} needs a nonempty list of choices")

    tuning = MlpTuning(
        args.data_dir.expanduser().resolve(),
        args.output_dir.expanduser().resolve(),
        base_config,
        search,
        args.seed,
        args.device,
    )
    print(json.dumps(tuning.run(), indent=2))


if __name__ == "__main__":
    main()
