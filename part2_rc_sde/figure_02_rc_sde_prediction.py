#!/usr/bin/env python
"""Render the approved HUP060 prediction panels from the public display tables.

Only the middle display contact changed; the fixed context, stochastic
particle, 32-particle occupation law and underlying experiment are unchanged.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from figure_repro_utils import configure_publication_style


SOURCE = ROOT / "output" / "part2" / "source_data" / "figures_02_04"
OUTPUT = ROOT / "output" / "part2" / "figure_02"
STEM = "hup060_fixed_context3_particle0_prediction_distribution_error_3x3"
NODE_SPECS = (
    ("RPFa3", "selected SOZ"),
    ("RPFa2", "selected non-SOZ"),
    ("RAFa4", "unselected"),
)
COLORS = {
    "observed": "#202020",
    "prediction": "#747474",
    "prediction_fill": "#D9DCE1",
    "error": "#C47A3A",
    "error_fill": "#F0D8C4",
    "selected SOZ/resection": "#B5443C",
    "selected non-SOZ": "#2F6EA3",
    "unselected": "#858585",
}


def panel_label(axis: plt.Axes, label: str) -> None:
    axis.text(
        -0.17,
        1.08,
        label,
        transform=axis.transAxes,
        fontsize=10,
        fontweight="bold",
        ha="left",
        va="bottom",
    )


def make_figure_02(source: Path = SOURCE, output: Path = OUTPUT) -> None:
    trajectories = pd.read_csv(source / "representative_trajectory_and_error.csv")
    densities = pd.read_csv(source / "representative_distribution_curves.csv")
    metrics = pd.read_csv(source / "representative_metrics.csv").set_index("channel")
    if list(zip(metrics.index, metrics["node_class"])) != list(NODE_SPECS):
        raise ValueError("Prediction metrics do not match the approved display contacts.")
    if not ((metrics.context_index == 3) & (metrics.particle_index == 0) &
            (metrics.forecast_boundary_sample == 3547) & (metrics.distribution_particles == 32)).all():
        raise ValueError("Prediction metrics do not match the frozen run-02 protocol.")

    figure, axes = plt.subplots(
        3,
        3,
        figsize=(170 / 25.4, 174 / 25.4),
        constrained_layout=False,
        gridspec_kw={"height_ratios": [1.0, 0.92, 0.78]},
    )
    for (row, column), axis in zip(
        ((r, c) for r in range(3) for c in range(3)), figure.axes, strict=True
    ):
        height = (0.195, 0.160, 0.135)[row]
        top = (0.798, 0.472, 0.210)[row]
        axis.set_position([0.105 + column * 0.305, top - height, 0.235, height])
        axis.tick_params(axis="both", labelsize=9)
        axis.xaxis.label.set_fontsize(9)
        axis.yaxis.label.set_fontsize(9)
        if row != 1:
            axis.set_xticks([0, 0.5, 1])
            axis.yaxis.set_major_locator(MaxNLocator(nbins=4))

    for column, (channel, node_class) in enumerate(NODE_SPECS):
        trace = trajectories.loc[trajectories["channel"].eq(channel)].sort_values("time_s")
        density = densities.loc[densities["channel"].eq(channel)].sort_values(
            "standardized_amplitude"
        )
        metric = metrics.loc[channel]

        axis = axes[0, column]
        axis.plot(trace["time_s"], trace["observed"], color=COLORS["observed"], lw=1.15, label="Recorded ictal")
        axis.plot(trace["time_s"], trace["predicted"], color=COLORS["prediction"], lw=1.10, label="Free Graph–RC, particle 0")
        axis.set_xlim(0.0, 1.0)
        axis.set_xlabel("Time (s)")
        if column == 0:
            axis.set_ylabel("Standardized amplitude")
        axis.set_title(f"{channel} · {node_class}", loc="left", fontweight="bold", fontsize=9)
        axis.text(
            0.98,
            0.94,
            f"nRMSE={metric['nrmse']:.3f}\nr={metric['correlation']:.3f}",
            transform=axis.transAxes,
            ha="right",
            va="top",
            fontsize=9,
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.82,
                  "boxstyle": "square,pad=0.77"},
        )
        panel_label(axis, chr(ord("a") + column))

        axis = axes[1, column]
        x = density["standardized_amplitude"].to_numpy(float)
        predicted = density["predicted_density"].to_numpy(float)
        observed = density["observed_density"].to_numpy(float)
        axis.fill_between(x, 0.0, predicted, color=COLORS["prediction_fill"], alpha=0.75, linewidth=0)
        axis.plot(x, predicted, color=COLORS["prediction"], lw=1.15, label="Free Graph–RC, 32 particles")
        axis.plot(x, observed, color=COLORS["observed"], lw=1.15, label="Recorded ictal")
        axis.set_xlabel("Standardized amplitude")
        if column == 0:
            axis.set_ylabel("Density")
        axis.text(
            0.98,
            0.94,
            f"$W_1$={metric['occupation_w1']:.3f}",
            transform=axis.transAxes,
            ha="right",
            va="top",
            fontsize=9,
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.82,
                  "boxstyle": "square,pad=0.77"},
        )
        panel_label(axis, chr(ord("d") + column))

        axis = axes[2, column]
        absolute = trace["absolute_error"].to_numpy(float)
        time = trace["time_s"].to_numpy(float)
        axis.fill_between(time, 0.0, absolute, color=COLORS["error_fill"], alpha=0.75, linewidth=0)
        axis.plot(time, absolute, color=COLORS["error"], lw=1.0, label="Absolute error")
        axis.axhline(metric["mae"], color="#7A4C27", lw=0.8, ls="--", label="MAE")
        axis.set_xlim(0.0, 1.0)
        axis.set_ylim(bottom=0.0)
        axis.set_xlabel("Time (s)")
        if column == 0:
            axis.set_ylabel("Absolute error")
        axis.text(
            0.98,
            0.94,
            f"MAE={metric['mae']:.3f}\nRMSE={metric['rmse']:.3f}",
            transform=axis.transAxes,
            ha="right",
            va="top",
            fontsize=9,
        )
        panel_label(axis, chr(ord("g") + column))

    unique: dict[str, object] = {}
    for row in range(3):
        handles, labels = axes[row, 0].get_legend_handles_labels()
        for handle, label in zip(handles, labels, strict=True):
            unique.setdefault(label, handle)
    figure.legend(
        list(unique.values()),
        list(unique.keys()),
        loc="upper center",
        bbox_to_anchor=(0.54, 0.945),
        ncol=3,
        fontsize=9,
        columnspacing=0.8,
        handlelength=1.8,
    )
    figure.text(.09, .984, "HUP060 run-02: one-second stochastic Graph–RC prediction",
                ha="left", va="top", fontsize=10, fontweight="bold")
    output.mkdir(parents=True, exist_ok=True)
    figure.canvas.draw()
    for suffix in ("pdf", "svg", "png"):
        metadata = {"pdf": {"CreationDate": None, "ModDate": None}, "svg": {"Date": None}}.get(suffix)
        figure.savefig(output / f"{STEM}.{suffix}", dpi=240, metadata=metadata)
    figure.savefig(output / f"{STEM}.tiff", dpi=600, pil_kwargs={"compression": "tiff_lzw"})
    plt.close(figure)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, default=SOURCE)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT)
    args = parser.parse_args()
    configure_publication_style()
    make_figure_02(args.source_dir, args.output_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
