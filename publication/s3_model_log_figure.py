"""Render the submitted S3 panels from released scalar logs, without a patient checkpoint.
Geometry and drawing logic adapted from the authors' submitted S3 renderer.
"""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.text import Text
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd

COLORS = {
    "raw": "#C6CBD0", "actor_total": "#D97706", "actor_law": "#3D6F9E",
    "actor_adv": "#7A5195", "actor_prox": "#2A9D8F",
    "critic_total": "#A94232", "critic_w": "#C45A32", "critic_gp": "#C77C29",
    "grad_norm": "#317873", "critic_drift": "#667788", "zero": "#4C5358",
    "grid": "#E4E8EB", "window": "#E7EEF6", "selected": "#818991",
}


def configure() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9,
        "xtick.labelsize": 9, "ytick.labelsize": 9,
        "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": .75,
        "legend.frameon": False, "legend.fontsize": 9,
        "svg.fonttype": "none", "pdf.fonttype": 42, "savefig.facecolor": "white",
    })


def style(ax, total_epochs: int) -> None:
    ax.grid(axis="y", color=COLORS["grid"], lw=.45)
    ax.set_axisbelow(True)
    ax.set_xlim(0, total_epochs * 1.01)
    ax.set_xticks(np.linspace(0, total_epochs, 5))
    ax.yaxis.set_major_locator(MaxNLocator(4))


def draw_trace(ax, epoch, raw, smooth, color, total_epochs, zero=False):
    ax.plot(epoch, raw, color=COLORS["raw"], lw=.28, alpha=.28,
            rasterized=True)
    ax.plot(epoch, smooth, color=color, lw=1.15)
    if zero:
        ax.axhline(0, color=COLORS["zero"], lw=.7, ls="--")
    style(ax, total_epochs)


def assert_bounds(ax, raw, column):
    lower, upper = ax.get_ylim()
    values = np.asarray(raw, dtype=float)
    assert np.isfinite(values).all(), f"nonfinite raw loss {column}"
    assert values.min() >= lower - 1e-12 and values.max() <= upper + 1e-12, (
        f"raw loss {column} is clipped by y-axis"
    )
    return {"minimum_raw": float(values.min()), "maximum_raw": float(values.max()),
            "axis_limits": [float(lower), float(upper)], "all_raw_values_visible": True}



def draw_s3(repo, out):
    source = repo / "output/part3/source_data/figure_10_loss/HUP060_WGANGP_loss_source.csv"
    frame = pd.read_csv(source)
    submitted = pd.read_csv(repo / "publication/tables/hup060_training_losses.csv")
    if (len(frame) != 1000 or not np.array_equal(frame.epoch.to_numpy(),np.arange(1,1001)) or
            not np.array_equal(frame.epoch.to_numpy(),submitted["update"].to_numpy())):
        raise ValueError("Expected the submitted 1,000-update chronology")
    for col, other in (("train_total","recorded_total"),("actor_law_component","recorded_train_law"),
                       ("actor_adversarial_component","weighted_adversarial")):
        if not np.allclose(frame[col],submitted[other],rtol=0,atol=1e-10):
            raise ValueError("Public scalar logs disagree: "+col)
    if not np.allclose(frame.critic_loss,frame.critic_wasserstein_component+
                       frame.critic_gp_component+frame.critic_drift_component,rtol=0,atol=1e-10):
        raise ValueError("Critic identity does not close")
    selected = int(frame.loc[frame.validation_selection_score.idxmin(),"epoch"])
    if selected!=700 or list(frame.loc[frame.selected_checkpoint==1,"epoch"])!=[700]:
        raise ValueError("Expected unique selected checkpoint 700")
    # The original validation table has 22 actual records, starting at (0, 1.0).
    # The public 1000-row log omits the initialization; validation-only CSV hash
    # c576dd8edd1df32c4719d98aebe4e795b382675a9c1f6a2fcf3ab73966a36c4d.
    validation = pd.concat([pd.DataFrame({"epoch":[0],"validation_selection_score":[1.0]}),
                            frame.loc[frame.validation_selection_score.notna(),["epoch","validation_selection_score"]]],
                           ignore_index=True)
    if list(validation.epoch) != [0,1,*range(50,1001,50)]:
        raise ValueError("Incomplete checkpoint chronology")
    counter_column, total_epochs, adv_weight, gp_weight = "epoch",1000,.5,10
    specs = [
        ("train_total", "actor_total", r"$L_A$", "a  Actor total"),
        ("critic_loss", "critic_total", r"$L_C$", "b  Signed critic total"),
        ("actor_law_component", "actor_law", r"$L_{law}$", "c  Empirical-law term"),
        ("critic_wasserstein_component", "critic_w", r"$-\widehat W_C$", "d  Wasserstein term"),
        ("actor_adversarial_component", "actor_adv", rf"${adv_weight:g}L_{{adv}}$", "e  Adversarial term"),
        ("critic_gp_component", "critic_gp", rf"${gp_weight:g}L_{{GP}}$", "f  Gradient penalty / norm"),
        ("validation_selection_score", "actor_prox", "Validation score", "g  Validation selection"),
        ("critic_drift_component", "critic_drift", r"$10^{-3}L_{drift}$", "h  Reconstructed drift"),
    ]
    plotted_columns = [s[0] for s in specs] + ["critic_input_gradient_norm"]
    for col in plotted_columns:
        if col == "validation_selection_score":
            continue
        frame["median125_" + col] = frame[col].rolling(125, min_periods=40).median()

    configure()
    out.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(4, 2, figsize=(170 / 25.4, 174 / 25.4), sharex=True)
    bounds = {}
    epoch = frame[counter_column]
    twin = None
    for i, (column, color, ylabel, heading) in enumerate(specs):
        ax = axes.flat[i]
        row, col = divmod(i, 2)
        ax.set_position([.105 + col * .490, .704 - row * .199, .310, .137])
        if i == 6:
            ax.plot(validation[counter_column], validation.validation_selection_score,
                    color=COLORS[color], marker="o", ms=2.0, lw=.85)
            style(ax, total_epochs)
            selected_score = validation.loc[validation[counter_column].eq(selected),
                "validation_selection_score"].item()
            assert selected_score == validation.validation_selection_score.min()
            ax.scatter([selected], [selected_score], s=24, facecolor="white",
                       edgecolor="#2166AC", lw=1, zorder=5)
        else:
            draw_trace(ax, epoch, frame[column], frame["median125_" + column],
                       COLORS[color], total_epochs, zero=i in (1, 3))
        ax.set_ylabel(ylabel + (" (target 0)" if i == 5 else ""))
        ax.set_title(heading, loc="left", fontweight="bold", pad=6)
        ax.axvline(selected, color=COLORS["selected"], lw=.65, ls=(0, (2, 3)), zorder=0)
        if i in (0, 1):
            ax.axvspan(max(0, total_epochs - 500), total_epochs,
                       color=COLORS["window"], alpha=.9, lw=0, zorder=-1)
        if i in (4, 5, 7) and frame[column].min() >= 0:
            ax.set_ylim(bottom=0)
        if i == 6:
            ax.set_ylim(0, 1.08)
            ax.set_yticks([0, .5, 1])
        if i == 7:
            ax.ticklabel_format(axis="y", style="sci", scilimits=(-3, -3))
        if i == 5:
            twin = ax.twinx()
            twin.set_position(ax.get_position())
            twin.plot(epoch, frame.critic_input_gradient_norm, color="#B8D5D2",
                      lw=.25, alpha=.24, rasterized=True)
            twin.plot(epoch, frame.median125_critic_input_gradient_norm,
                      color=COLORS["grad_norm"], lw=1.05)
            twin.axhline(1, color=COLORS["grad_norm"], lw=.75, ls="--")
            twin.set_ylabel("Gradient norm (target 1)", color=COLORS["grad_norm"])
            twin.tick_params(axis="y", colors=COLORS["grad_norm"])
            twin.yaxis.set_major_locator(MaxNLocator(4))
            twin.spines["right"].set_visible(True)
            twin.spines["right"].set_color(COLORS["grad_norm"])
            twin.grid(False)
        ax.tick_params(axis="x", labelbottom=row == 3)
        if row == 3:
            ax.set_xlabel("Actor update")
        bounds[column] = assert_bounds(ax, validation.validation_selection_score if i == 6 else frame[column], column)
    bounds["critic_input_gradient_norm"] = assert_bounds(
        twin, frame.critic_input_gradient_norm, "critic_input_gradient_norm"
    )
    fig.legend(
        [Line2D([], [], color=COLORS["raw"], lw=1), Line2D([], [], color="#444444", lw=1.15)],
        ["Raw update value", "Trailing 125-update median"], loc="upper center",
        bbox_to_anchor=(.54, .933), ncol=2, fontsize=9,
    )
    fig.text(.09, .984, "HUP060: Full policy training and validation",
             va="top", ha="left", fontsize=10, fontweight="bold")
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    outside = []
    for text in fig.findobj(Text):
        if not text.get_visible() or not text.get_text():
            continue
        bbox = text.get_window_extent(renderer)
        if bbox.x0 < -.5 or bbox.y0 < -.5 or bbox.x1 > fig.bbox.x1 + .5 or bbox.y1 > fig.bbox.y1 + .5:
            outside.append(text.get_text())
    assert not outside, f"text outside figure: {outside}"
    base = out / "Figure_S3"
    fig.savefig(base.with_suffix(".pdf"), metadata={
        "Creator": "Python/matplotlib; actual fresh-controller training history",
        "CreationDate": None, "ModDate": None,
    })
    fig.savefig(base.with_suffix(".svg"))
    fig.savefig(base.with_suffix(".png"), dpi=300)
    plt.close(fig)
    return base.with_suffix(".pdf")
