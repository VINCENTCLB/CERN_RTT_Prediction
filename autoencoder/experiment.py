"""Run one AE + RTT job, a local seed loop, or a small validation-only search."""

import argparse
import json
from pathlib import Path

import optuna
import yaml

from autoencoder import pretrain, probe


def run_job(data, output, encoder, head, seed, device):
    output.mkdir(parents=True, exist_ok=False)
    config = {"pretrain": encoder, "probe": head, "seed": seed}
    (output / "settings.yaml").write_text(yaml.safe_dump(config))
    checkpoint = pretrain.train(data, output / "pretrain", encoder, seed, device)
    result = probe.train(data, checkpoint, output / "probe", head, seed, device)
    return {key: value for key, value in result.items() if key != "history"}


def tune(args, encoder, head, search):
    def objective(trial):
        params = {
            name: trial.suggest_categorical(name, choices)
            for name, choices in search.items()
        }
        ae = {**encoder, **params}
        rtt = {**head, **{k: v for k, v in params.items() if k in head}}
        row = run_job(
            args.data_dir,
            args.output_dir / f"trial-{trial.number}",
            ae,
            rtt,
            args.seed,
            args.device,
        )
        return row["mae"]

    args.output_dir.mkdir(parents=True, exist_ok=False)
    study = optuna.create_study(
        direction="minimize", sampler=optuna.samplers.TPESampler(seed=args.seed)
    )
    study.optimize(objective, n_trials=args.trials)
    best = args.output_dir / f"trial-{study.best_trial.number}"
    selected = yaml.safe_load((best / "settings.yaml").read_text())
    for stage in ("pretrain", "probe"):
        (args.output_dir / f"best_{stage}.yaml").write_text(
            yaml.safe_dump(selected[stage])
        )
    return {
        "seed": args.seed,
        "best_trial": study.best_trial.number,
        "validation_mae": study.best_value,
        "params": study.best_params,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument(
        "--encoder", type=Path, default=Path("configs/ae_pretrain.yaml")
    )
    parser.add_argument("--probe", type=Path, default=Path("configs/ae_probe.yaml"))
    parser.add_argument(
        "--comparison", type=Path, default=Path("configs/ae_comparison.yaml")
    )
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--seed", type=int)
    mode.add_argument("--seeds", choices=["pilot", "final"])
    parser.add_argument("--trials", type=int, help="Optuna trials, with --seed only")
    args = parser.parse_args()
    encoder, head, plan = [
        yaml.safe_load(p.read_text())
        for p in (args.encoder, args.probe, args.comparison)
    ]
    if args.trials is not None:
        if args.trials < 1 or args.seed is None:
            parser.error("Tuning requires --seed and a positive --trials")
        result = tune(args, encoder, head, plan["search"])
    else:
        seeds = [args.seed] if args.seed is not None else plan[args.seeds]
        if not seeds or len(set(seeds)) != len(seeds):
            parser.error("Seeds must be nonempty and distinct")
        args.output_dir.mkdir(parents=True, exist_ok=False)
        result = [
            run_job(
                args.data_dir,
                args.output_dir / str(seed),
                encoder,
                head,
                seed,
                args.device,
            )
            for seed in seeds
        ]
    text = json.dumps(result, indent=2, allow_nan=False)
    (args.output_dir / "results.json").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
