#!/usr/bin/env python
"""Generate manuscript Fig. S1: all-36-contact predictive distributions."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import textwrap

import matplotlib

matplotlib.use("Agg")
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from figure_repro_utils import configure_publication_style
from part2_rc_sde.supplementary_layout import heading, save_supplement


SOURCE = ROOT / "output" / "part2" / "source_data" / "figures_02_04"
OUTPUT = ROOT / "output" / "part2"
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
        -0.15,
        1.08,
        label,
        transform=axis.transAxes,
        fontsize=8.0,
        fontweight="bold",
        ha="left",
        va="bottom",
    )


def make_figure_03(out: Path = OUTPUT / "figure_03") -> None:
    curves = pd.read_csv(SOURCE / "all36_distribution_curves.csv")
    metrics = pd.read_csv(SOURCE / "all36_distribution_metrics.csv").sort_values("channel_index")
    for column in ("selected", "soz", "resection"):
        metrics[column] = metrics[column].astype(str).str.lower().eq("true")

    figure, axes = plt.subplots(
        6,
        6,
        figsize=(170 / 25.4, 180 / 25.4),
        sharex=True,
        constrained_layout=False,
    )
    figure.subplots_adjust(left=0.065, right=0.99, bottom=0.085, top=0.86, wspace=0.26, hspace=0.72)
    for index, (axis, row) in enumerate(zip(axes.flat, metrics.itertuples(), strict=True)):
        values = curves.loc[curves["channel"].eq(row.channel)].sort_values("standardized_amplitude")
        x = values["standardized_amplitude"].to_numpy(float)
        predicted = values["predicted_density"].to_numpy(float)
        observed = values["observed_density"].to_numpy(float)
        axis.fill_between(x, 0.0, predicted, color=COLORS["prediction_fill"], alpha=0.70, linewidth=0)
        axis.plot(x, predicted, color=COLORS["prediction"], lw=0.85)
        axis.plot(x, observed, color=COLORS["observed"], lw=0.85)
        marker = "*" if bool(row.selected) else ""
        axis.set_title(
            f"{row.channel}{marker}  $W_1$={row.occupation_w1:.2f}",
            color=COLORS[str(row.display_class)],
            fontsize=9,
            fontweight="bold" if bool(row.selected) else "normal",
            pad=2.0,
        )
        axis.set_xlim(x[0], x[-1])
        axis.set_yticks([])
        r, c = divmod(index, 6)
        axis.set_position([.030+c*.160, (180-29.7-r*24.66-17.1)/180, .145, 17.1/180])
        axis.tick_params(axis="x", labelbottom=(r == 5), labelsize=9, length=2)
        axis.set_xticks([v for v in [-1, 0, 1] if x[0] <= v <= x[-1]])

    handles = [
        mpl.lines.Line2D([], [], color=COLORS["observed"], lw=1.2, label="Recorded ictal"),
        mpl.lines.Line2D([], [], color=COLORS["prediction"], lw=1.2, label="Free Graph–RC"),
        mpl.lines.Line2D([], [], color=COLORS["selected SOZ/resection"], lw=0, marker="o", label="selected SOZ/resection"),
        mpl.lines.Line2D([], [], color=COLORS["selected non-SOZ"], lw=0, marker="o", label="selected non-SOZ"),
        mpl.lines.Line2D([], [], color=COLORS["unselected"], lw=0, marker="o", label="unselected"),
    ]
    heading(figure, "HUP060: all-contact predictive occupation laws")
    figure.supxlabel("Standardized amplitude", fontsize=9, y=2.16/180)
    figure.legend(handles=handles, loc="upper center", bbox_to_anchor=(.52,.955), ncol=3,
                  fontsize=9, columnspacing=.7, handlelength=1.2)
    save_supplement(
        figure,
        out / "hup060_context3_all36_distribution_plate_6x6",
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUTPUT / "figure_03")
    args = parser.parse_args()
    configure_publication_style()
    make_figure_03(args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
