"""Draw the validation comparison from an architecture sweep without retraining."""

import argparse
from pathlib import Path

import pandas as pd

from T_JEPA.architecture_sweep import summarize_grid


def plot_grid(directory: Path):
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    from matplotlib.patches import Rectangle

    runs = pd.read_csv(
        directory / "runs.csv", float_precision="round_trip", dtype={"pair_id": str}
    )
    keys = ["encoder_embed_dim", "encoder_depth"]
    summary = summarize_grid(runs).set_index(keys)
    dims, depths = (sorted(runs[k].unique()) for k in keys)
    n_seeds = runs.seed.nunique()
    first = runs.iloc[0]
    ink, muted, accent = "#112b40", "#436173", "#007a72"
    cmap = LinearSegmentedColormap.from_list(
        "error", ["#075961", "#268584", "#b0ddd3", "#eaf4f3"]
    )
    width, height = max(12, len(depths) * 3.5), max(6, len(dims) * 1.1 + 3.0)
    fig, axes = plt.subplots(1, 2, figsize=(width, height))
    fig.subplots_adjust(left=0.095, right=0.965, wspace=0.23, top=0.67, bottom=0.18)
    fig.text(
        0.04, 0.91, "T-JEPA encoder width and depth", size=24, weight="bold", color=ink
    )
    info = (
        f"ΔRTT prediction   /   {first.train_rows:,} training flows   /   "
        f"{first.rows:,} validation flows   /   {n_seeds} seed{'s' if n_seeds != 1 else ''}   /   "
        f"Pretraining LR {first.pretrain_lr:g}"
    )
    fig.text(0.04, 0.845, info, size=12, color=muted)
    for ax, metric in zip(axes, ["mae", "rmse"]):
        means = summary[f"{metric}_mean"].unstack()
        sds = summary[f"{metric}_sd"].unstack()
        scores = means.to_numpy()
        heat = ax.imshow(scores, aspect="auto", cmap=cmap, interpolation="nearest")
        ax.set_title(
            "Validation " + metric.upper(),
            loc="left",
            pad=14,
            fontsize=16,
            color=ink,
            weight="bold",
        )
        ax.set_xticks(
            range(len(depths)), [f"{d} layer" + ("s" if d != 1 else "") for d in depths]
        )
        ax.set_yticks(range(len(dims)), dims)
        ax.set_ylabel("Embedding dim.", color=muted, labelpad=7, size=11)
        ax.tick_params(length=0, pad=8, colors=ink, labelsize=12)
        ax.spines[:].set_visible(False)
        for i, row in enumerate(scores):
            for j, value in enumerate(row):
                ax.add_patch(
                    Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, ec="white", lw=3)
                )
                if value == scores.min():
                    ax.add_patch(
                        Rectangle(
                            (j - 0.46, i - 0.43),
                            0.92,
                            0.86,
                            fill=False,
                            ec="#ffcf6b",
                            lw=2.3,
                        )
                    )
                color = "white" if heat.norm(value) < 0.38 else ink
                ax.text(
                    j,
                    i - (0.12 if n_seeds > 1 else 0),
                    f"{value:.4f}",
                    ha="center",
                    va="center",
                    size=17,
                    weight="bold",
                    color=color,
                )
                if n_seeds > 1:
                    ax.text(
                        j,
                        i + 0.19,
                        f"± {sds.iloc[i, j]:.4f}",
                        ha="center",
                        va="center",
                        size=11.5,
                        color=color,
                    )
    note = "Mean ± sample SD across seeds." if n_seeds > 1 else "Single seed."
    fig.text(0.04, 0.047, "Lower is better.", size=11.5, weight="bold", color=accent)
    fig.text(
        0.186,
        0.047,
        note + "  Gold marks the lowest mean in each panel.",
        size=11.5,
        color=muted,
    )
    path = directory / "architecture.png"
    fig.savefig(path, dpi=175, facecolor="white")
    plt.close(fig)
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="Sweep directory with runs.csv")
    print(plot_grid(parser.parse_args().directory))
