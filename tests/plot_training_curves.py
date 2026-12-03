"""
Plots training/validation losses, MRE (mm), and SDR curves from history.csv.

Can be executed live during training or afterward to compare multiple runs.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np


def load_history_csv(csv_path: Path) -> dict[str, np.ndarray]:
    with open(csv_path, "r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise ValueError(f"No completed epochs found yet in {csv_path}")

    keys = rows[0].keys()
    return {
        k: np.array([float(r[k]) for r in rows], dtype=np.float64)
        for k in keys
    }


def _plot_best_dot(
        ax: plt.Axes,
        x: float,
        y: float,
        color: tuple,
        label: str,
        marker: str = "o",
):
    ax.scatter(
        [x],
        [y],
        color=color,
        marker=marker,
        s=55,
        zorder=5,
        edgecolors="black",
        linewidths=0.9,
        label=label,
    )


def plot_runs(run_dirs: list[Path], out_path: Path):
    fig, axes = plt.subplots(2, 2, figsize=(15, 10), dpi=170)
    ax_loss, ax_mre, ax_sdr, ax_comp = axes.flat

    colors = plt.get_cmap("tab10")

    for idx, rdir in enumerate(run_dirs):
        csv_path = rdir / "history.csv"
        if not csv_path.is_file():
            raise FileNotFoundError(f"Missing {csv_path}")

        data = load_history_csv(csv_path)
        ep = data["epoch"]
        c = colors(idx % 10)
        label = rdir.name

        # 1. Total Train Loss (solid) vs. Val Loss (dashed) + Lowest Val Loss Dot
        ax_loss.plot(ep, data["train_loss"], color=c, lw=1.8, label=f"{label} (train)")
        ax_loss.plot(ep, data["val_loss"], color=c, lw=1.8, ls="--", label=f"{label} (val)")
        best_vloss_i = int(np.argmin(data["val_loss"]))
        _plot_best_dot(
            ax_loss,
            x=ep[best_vloss_i],
            y=data["val_loss"][best_vloss_i],
            color=c,
            label=f"  └ Min Val: {data['val_loss'][best_vloss_i]:.3f} (Ep {int(ep[best_vloss_i])})",
        )

        # 2. Validation MRE (mm) + Best Epoch Dot
        ax_mre.plot(ep, data["mre_mm"], color=c, lw=2.0, label=f"{label} MRE")
        best_mre_i = int(np.argmin(data["mre_mm"]))
        _plot_best_dot(
            ax_mre,
            x=ep[best_mre_i],
            y=data["mre_mm"][best_mre_i],
            color=c,
            label=f"  └ Best MRE: {data['mre_mm'][best_mre_i]:.2f} mm (Ep {int(ep[best_mre_i])})",
        )

        # 3. SDR @ 2.0 mm (solid) and SDR @ 4.0 mm (dotted) + Highest SDR@2mm Dot
        ax_sdr.plot(ep, data["sdr_2.0mm"], color=c, lw=1.8, label=f"{label} SDR@2mm")
        ax_sdr.plot(ep, data["sdr_4.0mm"], color=c, lw=1.6, ls=":", label=f"{label} SDR@4mm")
        best_sdr2_i = int(np.argmax(data["sdr_2.0mm"]))
        _plot_best_dot(
            ax_sdr,
            x=ep[best_sdr2_i],
            y=data["sdr_2.0mm"][best_sdr2_i],
            color=c,
            label=f"  └ Max @2mm: {data['sdr_2.0mm'][best_sdr2_i]:.1f}% (Ep {int(ep[best_sdr2_i])})",
        )

        # 4. Component Training Losses (J_reg & J_cl1)
        ax_comp.plot(ep, data["train_j_reg"], color=c, lw=1.6, label=f"{label} J_reg")
        ax_comp.plot(ep, data["train_j_cl1"], color=c, lw=1.6, ls="-.", label=f"{label} J_cl1")

    ax_loss.set_title("Total Loss (Train vs. Val)", fontweight="bold")
    ax_loss.set_xlabel("Epoch")
    ax_loss.set_ylabel("Loss")
    ax_loss.grid(True, alpha=0.3)
    ax_loss.legend(loc="best", fontsize=8, framealpha=0.9)

    ax_mre.set_title("Validation Mean Radial Error (MRE in mm)", fontweight="bold")
    ax_mre.set_xlabel("Epoch")
    ax_mre.set_ylabel("MRE (mm)")
    ax_mre.grid(True, alpha=0.3)
    ax_mre.legend(loc="best", fontsize=8, framealpha=0.9)

    ax_sdr.set_title("Validation Successful Detection Rate (SDR %)", fontweight="bold")
    ax_sdr.set_xlabel("Epoch")
    ax_sdr.set_ylabel("SDR (%)")
    ax_sdr.set_ylim(0, 100)
    ax_sdr.grid(True, alpha=0.3)
    ax_sdr.legend(loc="best", fontsize=8, framealpha=0.9)

    ax_comp.set_title("Training Loss Components (J_reg & J_cl1)", fontweight="bold")
    ax_comp.set_xlabel("Epoch")
    ax_comp.set_ylabel("Component Loss")
    ax_comp.grid(True, alpha=0.3)
    ax_comp.legend(loc="best", fontsize=8, framealpha=0.9)

    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)
    print(f"Saved training curves -> {out_path}")


def main():
    p = argparse.ArgumentParser(description="Plot training/validation curves from history.csv.")
    p.add_argument(
        "--runs",
        type=Path,
        nargs="+",
        required=True,
        help="One or more experiment directories containing history.csv",
    )
    p.add_argument(
        "--out",
        type=Path,
        default=Path("./visuals/plots/training_curves.png"),
        help="Output PNG path",
    )
    args = p.parse_args()
    plot_runs(args.runs, args.out)


if __name__ == "__main__":
    main()
