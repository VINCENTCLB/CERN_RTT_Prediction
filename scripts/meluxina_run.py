"""Resolve MeluXina settings and build the final T-JEPA run from its manifest."""

from pathlib import Path

import yaml

from T_JEPA.config import JepaExperimentConfig


def load_run_settings(ae_batch_override, jepa_batch_override):
    settings = yaml.safe_load(Path("config/t-jepa.yaml").read_text(encoding="utf-8"))
    for name in ("mlp", "ae_pretrain", "ae_probe"):
        settings[name] = yaml.safe_load(
            Path(f"config/{name}.yaml").read_text(encoding="utf-8")
        )
    if ae_batch_override:
        settings["ae_pretrain"]["batch_size"] = int(ae_batch_override)
    if jepa_batch_override:
        settings["t_jepa"]["batch_size"] = int(jepa_batch_override)
    return settings


def jepa_config(settings, prepared_dir, output_dir, seed):
    jepa = settings["t_jepa"]
    return JepaExperimentConfig(
        output_dir=output_dir,
        prepared_dir=prepared_dir,
        batch_size=jepa["batch_size"],
        seed=seed,
        patience=jepa["patience"],
        max_eval_train_batches=jepa["max_eval_train_batches"],
        device=settings["device"],
        save_plots=jepa["save_plots"],
        encoder_variant=jepa["encoder_variant"],
        encoder_depth=jepa["encoder_depth"],
        predictor_embed_dim=jepa["predictor_embed_dim"],
        predictor_depth=jepa["predictor_depth"],
        predictor_num_heads=jepa["predictor_num_heads"],
        head_hidden_dim=jepa["head_hidden_dim"],
        pretrain_epochs=jepa["pretrain_epochs"],
        pretrain_lr=jepa["pretrain_lr"],
        pretrain_weight_decay=jepa["pretrain_weight_decay"],
        context_ratio=jepa["context_ratio"],
        target_ratio=jepa["target_ratio"],
        ema_tau=jepa["ema_tau"],
        ema_tau_end=jepa["ema_tau_end"],
        loss_type=jepa["loss_type"],
        huber_beta=jepa["huber_beta"],
        normalize_targets=jepa["normalize_targets"],
        log_collapse_every=jepa["log_collapse_every"],
        finetune_epochs=jepa["finetune_epochs"],
        head_lr=jepa["head_lr"],
        encoder_lr=jepa["encoder_lr"],
        finetune_weight_decay=jepa["finetune_weight_decay"],
        freeze_encoder=jepa["freeze_encoder"],
        use_target_encoder=jepa["use_target_encoder"],
        cache_embeddings=settings["cache_embeddings"],
        include_test=jepa["include_test"],
    )
