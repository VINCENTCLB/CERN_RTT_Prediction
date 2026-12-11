import numpy as np
from pathlib import Path



class JepaPlotter:
    """Generates diagnostic plots for JEPA pretraining, fine-tuning, and inference."""

    def __init__(self, plots_dir: Path):
        self.plots_dir = Path(plots_dir)
        self.plots_dir.mkdir(parents=True, exist_ok=True)
        
    @staticmethod
    def _import_pyplot():
        try:
            import matplotlib.pyplot as plt
        except ImportError as exc:
            raise ImportError(
                "matplotlib is required to generate plots. Install it or set save_plots=False."
            ) from exc
        return plt

    def plot_pretraining(self, pretrain_history: list[dict]) -> Path | None:
        """Plot latent prediction loss and anti-collapse metrics (feat_std, effective_rank)."""
        if not pretrain_history:
            return None
        plt = self._import_pyplot()
        epochs = [row["epoch"] for row in pretrain_history]
        train_loss = [row.get("loss") for row in pretrain_history]
        val_loss = [row.get("val_loss") for row in pretrain_history]

        feat_std = [
            (row.get("collapse") or {}).get("feat_std") for row in pretrain_history
        ]
        eff_rank = [
            (row.get("collapse") or {}).get("effective_rank") for row in pretrain_history
        ]

        fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
        fig.suptitle("Phase 1: JEPA Pretraining & Anti-Collapse Health", fontsize=12)

        # Panel 1: Latent prediction loss
        ax = axes[0]
        ax.plot(epochs, train_loss, marker="o", label="train latent loss")
        if any(v is not None for v in val_loss):
            ax.plot(epochs, val_loss, marker="s", linestyle="--", label="val latent loss")
        ax.set_title("Latent Prediction Loss")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Loss")
        ax.grid(True, alpha=0.3)
        ax.legend()

        # Panel 2: Feature standard deviation (anti-collapse)
        ax = axes[1]
        if any(v is not None for v in feat_std):
            ax.plot(epochs, feat_std, marker="o", color="tab:green", label="feat_std")
        ax.set_title("Embedding Feature Std")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Std")
        ax.grid(True, alpha=0.3)
        ax.legend()

        # Panel 3: Effective rank (dimensionality / collapse check)
        ax = axes[2]
        if any(v is not None for v in eff_rank):
            ax.plot(epochs, eff_rank, marker="o", color="tab:purple", label="effective_rank")
        ax.set_title("Representation Effective Rank")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Effective Rank")
        ax.grid(True, alpha=0.3)
        ax.legend()

        fig.tight_layout()
        out_path = self.plots_dir / "phase1_pretraining.png"
        fig.savefig(out_path, dpi=150)
        plt.close(fig)
        return out_path

    def plot_finetuning(
        self, history: list[dict], best_epoch: int | None = None, freeze_encoder: bool = True
    ) -> Path | None:
        """Plot downstream delta_rtt MAE/RMSE and train-vs-val overfitting/specialization gap."""
        if not history:
            return None
        plt = self._import_pyplot()

        epochs = [row["epoch"] for row in history]
        train_mae = [row["train_eval"]["mae"] for row in history if row.get("train_eval")]
        train_rmse = [row["train_eval"]["rmse"] for row in history if row.get("train_eval")]

        has_val = any(row.get("validation") is not None for row in history)
        val_mae = [row["validation"]["mae"] if row.get("validation") else None for row in history]
        val_rmse = [row["validation"]["rmse"] if row.get("validation") else None for row in history]

        mode_label = "Frozen Probe" if freeze_encoder else "Fine-Tuned Encoder"
        fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.2))
        fig.suptitle(f"Phase 2: Downstream ΔRTT Accuracy & Overfitting ({mode_label})", fontsize=12)

        # Panel 1: MAE across epochs
        ax = axes[0]
        ax.plot(epochs[: len(train_mae)], train_mae, marker="o", label="train_eval MAE")
        if has_val:
            ax.plot(epochs, val_mae, marker="s", label="validation MAE")
        if best_epoch is not None:
            ax.axvline(best_epoch, color="tab:red", linestyle=":", label=f"best epoch ({best_epoch})")
        ax.set_title("ΔRTT MAE")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("MAE")
        ax.grid(True, alpha=0.3)
        ax.legend()

        # Panel 2: RMSE across epochs
        ax = axes[1]
        ax.plot(epochs[: len(train_rmse)], train_rmse, marker="o", label="train_eval RMSE")
        if has_val:
            ax.plot(epochs, val_rmse, marker="s", label="validation RMSE")
        if best_epoch is not None:
            ax.axvline(best_epoch, color="tab:red", linestyle=":", label=f"best epoch ({best_epoch})")
        ax.set_title("ΔRTT RMSE")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("RMSE")
        ax.grid(True, alpha=0.3)
        ax.legend()

        # Panel 3: Generalization / overfitting gap (val_mae - train_mae)
        ax = axes[2]
        if has_val and len(train_mae) == len(val_mae):
            gap = [
                (v - t) if (v is not None and t is not None) else None
                for t, v in zip(train_mae, val_mae)
            ]
            ax.plot(epochs, gap, marker="o", color="tab:orange", label="val MAE - train MAE")
            ax.axhline(0.0, color="black", linewidth=0.8, linestyle="--")
        ax.set_title("Overfitting / Specialization Gap")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("ΔMAE (Val - Train)")
        ax.grid(True, alpha=0.3)
        ax.legend()

        fig.tight_layout()
        out_path = self.plots_dir / "phase2_finetuning.png"
        fig.savefig(out_path, dpi=150)
        plt.close(fig)
        return out_path

    def plot_inference_baselines(self, results: dict) -> Path | None:
        """Plot final MAE and RMSE comparing JEPA against zero_change and training_median."""
        splits_present = [s for s in ("validation", "test") if s in results]
        if not splits_present:
            return None
        plt = self._import_pyplot()

        models = ("jepa", "zero_change", "training_median")
        display_names = {
            "jepa": "JEPA",
            "zero_change": "Zero Change",
            "training_median": "Training Median",
        }

        fig, axes = plt.subplots(1, len(splits_present), figsize=(7.2 * len(splits_present), 4.5))
        if len(splits_present) == 1:
            axes = [axes]
        fig.suptitle("Phase 3: Final Error vs. Reference Baselines", fontsize=12)

        x = np.arange(len(models))
        width = 0.35

        for ax, split in zip(axes, splits_present):
            split_res = results[split]
            maes = [split_res[m]["mae"] for m in models if m in split_res]
            rmses = [split_res[m]["rmse"] for m in models if m in split_res]
            present_models = [m for m in models if m in split_res]
            idx = np.arange(len(present_models))

            ax.bar(idx - width / 2, maes, width=width, label="MAE")
            ax.bar(idx + width / 2, rmses, width=width, label="RMSE")
            ax.set_title(f"{split.capitalize()} Split")
            ax.set_xticks(idx)
            ax.set_xticklabels([display_names[m] for m in present_models])
            ax.set_ylabel("Error (source RTT units)")
            ax.grid(True, axis="y", alpha=0.3)
            ax.legend()

        fig.tight_layout()
        out_path = self.plots_dir / "phase3_inference_baselines.png"
        fig.savefig(out_path, dpi=150)
        plt.close(fig)
        return out_path