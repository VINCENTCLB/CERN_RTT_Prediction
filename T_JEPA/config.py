"""Settings for T-JEPA preparation, model construction, and training."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import torch

MaskSamplerFn = Callable[[int, int, torch.device], tuple[torch.Tensor, torch.Tensor]]


@dataclass
class JepaExperimentConfig:
    """All tunable hyperparameters and paths for a modular JEPA experiment."""

    output_dir: Path

    # Data sources: either supply an existing `prepared_dir` with {split}_features.parquet &
    # {split}_targets.parquet, or supply `dataset_dir` to prepare sample/full data into `prepared_dir`.
    prepared_dir: Path | None = None
    dataset_dir: Path | None = None
    use_sample_prep: bool = True
    sample_train_rows: int = 2000
    sample_val_rows: int = 500
    sample_hash_threshold: int = 100

    # Batching & general training
    batch_size: int = 1024
    seed: int = 42
    patience: int = 3
    max_eval_train_batches: int | None = 128
    device: str = "auto"
    save_plots: bool = True

    # Encoder & predictor architecture hyperparameters
    encoder_variant: str = "tiny"
    encoder_depth: int = 2
    predictor_embed_dim: int = 48
    predictor_depth: int = 2
    predictor_num_heads: int = 4
    head_hidden_dim: int = 128

    # Phase 1: JEPA pretraining hyperparameters
    pretrain_epochs: int = 2
    pretrain_lr: float = 1e-3
    pretrain_weight_decay: float = 0.0
    context_ratio: float = 0.6
    target_ratio: float = 0.4
    ema_tau: float = 0.996
    ema_tau_end: float | None = 0.999
    loss_type: str = "smooth_l1"
    huber_beta: float = 1.0
    normalize_targets: bool = True
    log_collapse_every: int = 10

    # Phase 2: Downstream delta_rtt fine-tuning / probing hyperparameters
    finetune_epochs: int = 2
    head_lr: float = 1e-3
    encoder_lr: float = 1e-4
    finetune_weight_decay: float = 0.0
    freeze_encoder: bool = True
    use_target_encoder: bool = True
    cache_embeddings: bool = False

    # Optional custom callables for advanced experimentation
    encoder_builder: Callable[[list[int], int], torch.nn.Module] | None = field(
        default=None, repr=False
    )
    predictor_builder: Callable[[int, int], torch.nn.Module] | None = field(
        default=None, repr=False
    )
    mask_sampler: MaskSamplerFn | None = field(default=None, repr=False)

    # Open the test split only for final evaluation of the selected checkpoint.
    include_test: bool = False
