"""Red-manuscript Figure 4 (repository Figure 06): frozen HUP060 control."""
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "output/part3/source_data/figure_06"
CONTRACT = ROOT / "output/part3/figure_06/figure_contract.json"
STEM = "hup060_actor_wgan_mfc_preview"
SERIES = ("Observed ictal", "Free Graph–RC", "Preictal reference", "WGAN-GP Full")
DISPLAY = (*SERIES[:-1], "Full")
COLORS = ("#272727", "#9A9A9A", "#3C8D62", "#2166AC")
STYLES = ("-", ":", "-.", "-")


def redraw(output, *, tiff=False):
    """Render the final RPFa2 triplet without a model run or a new KDE fit."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import MaxNLocator
    import numpy as np
    import pandas as pd

    output = Path(output).resolve()
    if output.exists() and any(output.iterdir()):
        raise ValueError("Use a new empty output directory; approved exports are not overwritten.")
    contract = json.loads(CONTRACT.read_text(encoding="utf-8"))
    paths = pd.read_csv(SOURCE / "source_data_representative_trajectories.csv")
    densities = pd.read_csv(SOURCE / "source_data_representative_densities.csv")
    controls = pd.read_csv(SOURCE / "source_data_representative_controls.csv")
    channels = [item["channel"] for item in contract["channels"]]
    for frame in (paths, densities, controls):
        if frame["node"].drop_duplicates().tolist() != channels:
            raise ValueError("Source Data contacts/order differ from the figure contract.")
    style = {
        "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "svg.fonttype": "none", "svg.hashsalt": "hup060-red-figure4-rpfa2", "pdf.fonttype": 42,
        "font.size": 9, "axes.labelsize": 9,
        "xtick.labelsize": 9, "ytick.labelsize": 9, "axes.titlesize": 9, "axes.linewidth": .8,
        "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
    }
    with plt.rc_context(style):
        fig, axes = plt.subplots(3, 3, figsize=(170 / 25.4, 175 / 25.4))
        for i, ax in enumerate(axes.flat):
            row, col = divmod(i, 3)
            height = (.195, .160, .130)[row]
            ax.set_position([.105 + col * .305, (.800, .455, .207)[row] - height, .235, height])
            if row != 1:
                ax.set_xticks([0, .5, 1])
                ax.yaxis.set_major_locator(MaxNLocator(4))
            ax.text(-.17, 1.08, "abcdefghi"[i], transform=ax.transAxes, fontsize=10,
                    fontweight="bold", va="bottom")

        for col, item in enumerate(contract["channels"]):
            ch, role = item["channel"], item["role"]
            trace, kde, command = (frame.loc[frame.node.eq(ch)] for frame in (paths, densities, controls))
            if any(frame.role.unique().tolist() != [role] for frame in (trace, kde, command)):
                raise ValueError(f"Source Data roles differ from the figure contract for {ch}.")
            # The displayed path is particle zero; the precomputed KDE/W1 use all paths.
            expected_time = np.arange(256) / 256
            np.testing.assert_array_equal(command.time_s, expected_time)
            if (not command.fixed_particle.eq(0).all() or
                    command.input_definition.unique().tolist() != [item["input_definition"]]):
                raise ValueError(f"Incorrect displayed input or particle for {ch}.")
            for label, color, ls in zip(SERIES, COLORS, STYLES):
                path, curve = trace.loc[trace.series.eq(label)], kde.loc[kde.series.eq(label)]
                np.testing.assert_array_equal(path.time_s, expected_time)
                if not path.fixed_particle.eq(0).all() or len(curve) != item["density_grid_points"]:
                    raise ValueError(f"Unexpected particle/density dimensions for {ch}: {label}.")
                width = 1.05 if label == SERIES[-1] else .85
                axes[0, col].plot(path.time_s, path.standardized_amplitude, color=color, lw=width,
                                  alpha=.85 if label == SERIES[0] else 1.)
                axes[1, col].plot(curve.standardized_amplitude, curve.density, color=color, ls=ls, lw=width)
                if label == SERIES[2]:
                    axes[1, col].fill_between(curve.standardized_amplitude, curve.density, color=color, alpha=.12)
            axes[0, col].set_title(ch + " · " + role, fontsize=9, fontweight="bold", loc="left")
            axes[0, col].set(xlim=(0, 1), xlabel="Time (s)")
            ax = axes[1, col]
            ax.text(.98, 1.025, f"$W_1$\nFree → Ref. {item['free_w1_to_reference']:.3f}"
                    f"\nFull → Ref. {item['full_w1_to_reference']:.3f}",
                    transform=ax.transAxes, ha="right", va="bottom", fontsize=9)
            ax.set_xlabel("Standardized amplitude")
            ax.set_yticks([])
            if col == 0:
                axes[0, col].set_ylabel("Standardized amplitude")
                ax.set_ylabel("Density")
            ax = axes[2, col]
            ax.plot(command.time_s, command.input_value, color=COLORS[-1], lw=1.05)
            ax.axhline(0, color="#C7C7C7", lw=.6, zorder=0)
            ax.set(xlim=(0, 1), xlabel="Time (s)")
            ax.set_ylabel(item["input_label"], rotation=0, ha="center", va="bottom")
            ax.yaxis.set_label_coords(.5, 1.01)
        legend = [Line2D([], [], color=c, ls=s, lw=1.2, label=l) for c, s, l in zip(COLORS, STYLES, DISPLAY)]
        fig.legend(handles=legend, loc="upper center", bbox_to_anchor=(.54, .940), ncol=2,
                   fontsize=9, handlelength=1.8, columnspacing=1.8)
        fig.text(.09, .984, "HUP060 run-02: Full mean-deviation policy", va="top",
                 fontsize=10, fontweight="bold")
        output.mkdir(parents=True, exist_ok=True)
        metadata = {"pdf": {"CreationDate": None, "ModDate": None}, "svg": {"Date": None}, "png": {}}
        for ext, meta in metadata.items():
            fig.savefig(output / f"{STEM}.{ext}", dpi=300, facecolor="white", metadata=meta)
        if tiff:
            # Submission derivative only; rasterize the same artist tree at 600 dpi.
            from io import BytesIO
            from PIL import Image
            with BytesIO() as buf:
                fig.savefig(buf, format="png", dpi=600, facecolor="white")
                buf.seek(0)
                with Image.open(buf) as raster:
                    raster.convert("RGB").save(output / f"{STEM}.tiff", compression="tiff_lzw", dpi=(600, 600))
        plt.close(fig)
    print(json.dumps({"figure": 6, "red_manuscript_figure": 4, "variant": contract["variant"], "channels": channels,
                      "mode": "redrawn_from_public_display_curves", "training_started": False}))
    return 0


def main():
    if __package__:
        from .current_controller import figure_main
    else:
        from current_controller import figure_main
    return figure_main(6)


if __name__ == "__main__":
    raise SystemExit(main())
