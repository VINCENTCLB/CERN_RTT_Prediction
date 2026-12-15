"""Measure one pretraining and one probe epoch on a shared validation pilot."""

import argparse
import csv
from pathlib import Path
from time import perf_counter

import torch
import yaml

from autoencoder import pretrain, probe
from T_JEPA.config import JepaExperimentConfig
from T_JEPA.run_JEPA import JepaPipelineRunner


def benchmark(data, output, train_rows, validation_rows, device):
    pilot = JepaExperimentConfig(
        dataset_dir=data,
        output_dir=output,
        sample_train_rows=train_rows,
        sample_val_rows=validation_rows,
        sample_hash_threshold=1000,
        include_test=False,
        device=device,
    )
    prepared = JepaPipelineRunner(pilot).prepare_cache()
    ae = yaml.safe_load(Path("configs/ae_pretrain.yaml").read_text())
    head = yaml.safe_load(Path("configs/ae_probe.yaml").read_text())
    with (output / "benchmark.csv").open("x", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            ["model", "batch_size", "seconds", "peak_gpu_mib", "validation_mae"]
        )
        # Keep the original comparison reproducible as production defaults change.
        for model, sizes in [
            ("AE", (128, 512, 1024, 2048)),
            ("T-JEPA", (256, 512, 1024, 2048)),
        ]:
            for size in sizes:
                run = output / f"{model}-{size}"
                print(f"Benchmark {model} batch size {size}", flush=True)
                if device == "cuda":
                    torch.cuda.synchronize()
                    torch.cuda.reset_peak_memory_stats()
                start = perf_counter()
                if model == "AE":
                    checkpoint = pretrain.train(
                        prepared,
                        run / "encoder",
                        dict(ae, batch_size=size, epochs=1),
                        42,
                        device,
                    )
                    scores = probe.train(
                        prepared,
                        checkpoint,
                        run / "probe",
                        dict(head, epochs=1),
                        42,
                        device,
                        cache_embeddings=True,
                    )
                else:
                    config = JepaExperimentConfig(
                        prepared_dir=prepared,
                        output_dir=run,
                        batch_size=size,
                        seed=42,
                        pretrain_epochs=1,
                        finetune_epochs=1,
                        cache_embeddings=True,
                        include_test=False,
                        save_plots=False,
                        device=device,
                    )
                    scores = JepaPipelineRunner(config).run()["validation"]["jepa"]
                if device == "cuda":
                    torch.cuda.synchronize()
                seconds = perf_counter() - start
                peak = (
                    torch.cuda.max_memory_allocated() / 2**20
                    if device == "cuda"
                    else None
                )
                writer.writerow([model, size, seconds, peak, scores["mae"]])
                stream.flush()
                print(
                    f"{model} batch {size} | {seconds:.1f}s | validation MAE {scores['mae']:.5f}",
                    flush=True,
                )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--train-rows", type=int, default=1_000_000)
    parser.add_argument("--validation-rows", type=int, default=100_000)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    args = parser.parse_args()
    benchmark(
        args.data, args.output, args.train_rows, args.validation_rows, args.device
    )
