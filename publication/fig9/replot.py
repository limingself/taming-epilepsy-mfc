"""Rebuild the HUP060 Fig. 9 ranking comparison from its public summary tables."""
import argparse
import csv
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent
METHODS = ("composite", "betweenness", "strength", "eigenvector")
LABELS = ("Composite", "Weighted\nbetweenness", "Node strength", "Eigenvector")
BANKS = ("paper_bank", "bank_202611011", "bank_202611012")
METRICS = ("all_time_w1", "all_occupation_w1", "actuator_rms")
BLUE, OCHRE = "#39759B", "#CF9B5C"
LIGHT, DARK = "#C2D6E3", "#315F7C"
TEXT, RULE, GRID = "#14181A", "#8B969B", "#DEE4E6"

# In manuscript row order: (SOZ, resection, union), primary time W1 / occupation W1 / RMS.
PUBLISHED = {
    "composite":   ((1, 5, 5), (.121, .079, .673)),
    "betweenness": ((1, 4, 4), (.117, .074, .598)),
    "strength":    ((0, 3, 3), (.181, .145, .831)),
    "eigenvector": ((0, 2, 2), (.202, .166, .825)),
}


def require(test, msg):
    if not test:
        raise ValueError(msg)


def load_scores():
    """Validate and return (primary rows, paired-bank rows) in the original CSV order."""
    def read(name):
        with (ROOT / name).open(encoding="utf-8-sig", newline="") as f:
            return list(csv.DictReader(f))
    p, b = read("primary.csv"), read("paired_banks.csv")
    require(len(p) == len(METHODS) and {r["method"] for r in p} == set(METHODS),
            "Expected four distinct rankings in primary.csv")
    banks = {(r["method"], r["bank"]): r for r in b}
    require(len(b) == len(banks) == len(METHODS) * len(BANKS)
            and set(banks) == {(m, bank) for m in METHODS for bank in BANKS},
            "Missing, unexpected or duplicate method/bank")
    for row in p + b:
        require(all(math.isfinite(float(row[k])) and float(row[k]) >= 0 for k in METRICS),
                f"{row['method']}/{row['bank']}: invalid distance or command RMS")
    for r in p:
        m = r["method"]
        require(r["bank"] == BANKS[0] and int(r["actuators"]) == 13 and int(r["soz_total_x"]) == 4,
                f"{m}: primary bank, input budget or SOZ denominator mismatch")
        soz, res, union = (int(r[k]) for k in ("soz_overlap", "resection_overlap", "clinical_union_overlap"))
        both = soz + res - union
        require((soz, res, union) == PUBLISHED[m][0] and 0 <= both <= min(soz, res) and union == res,
                f"{m}: counts must reproduce the published partition (no selected SOZ-only contacts)")
        for n, total, key in ((soz, 4, "soz_coverage_pct"), (res, 9, "resection_coverage_pct"),
                              (union, 10, "clinical_union_coverage_pct")):
            require(math.isclose(float(r[key]), 100 * n / total, abs_tol=1e-10),
                    f"{m}: incorrect percentage {key}")
        require(all(float(r[k]) == float(banks[m, BANKS[0]][k]) for k in METRICS),
                f"{m}: primary scores disagree with the primary evaluation bank")
        require(tuple(round(float(r[k]), 3) for k in METRICS) == PUBLISHED[m][1],
                f"{m}: published primary values disagree")
        # Whiskers are extrema of paired distance evaluations, not error bars for command RMS.
        for k in METRICS[:2]:
            values = [float(banks[m, bank][k]) for bank in BANKS]
            require(0 <= min(values) <= float(r[k]) <= max(values) < .248,
                    f"{m}/{k}: invalid or clipped three-bank range")
    require(all(min(METHODS, key=lambda m: float(banks[m, bank]["all_occupation_w1"]))
                == "betweenness" for bank in BANKS), "Published occupation ordering not reproduced")
    return p, b


def draw(out, compare=False):
    p, rows = load_scores()
    if out.exists() or out.is_symlink() or not out.parent.is_dir():
        raise ValueError("Supply a new output directory in an existing parent")
    import matplotlib as mpl
    mpl.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    from matplotlib.ticker import FormatStrFormatter
    import fitz

    primary = {r["method"]: r for r in p}
    banks = {(r["method"], r["bank"]): r for r in rows}
    mpl.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"],
        "font.size": 7.25, "text.color": "black", "axes.labelcolor": "black",
        "pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False,
        "axes.spines.left": False, "axes.linewidth": .55, "axes.axisbelow": True,
        "xtick.color": "black", "xtick.major.size": 2.6, "xtick.major.width": .55,
        "xtick.major.pad": 2.5, "ytick.left": False, "ytick.labelleft": False,
    })
    w, h = 166, 58.5
    fig = plt.figure(figsize=(w/25.4, h/25.4), facecolor="white")
    columns = [(27, 33), (69, 49), (128, 36)]
    def panel(x, width):
        ax = fig.add_axes([x/w, 12.2/h, width/w, 32.6/h])
        ax.set_ylim(3.5, -.5)
        ax.set_yticks([])
        ax.spines["bottom"].set_color(RULE)
        ax.xaxis.grid(True, linewidth=.42, color=GRID)
        ax.tick_params(axis="x", labelsize=7)
        ax.xaxis.labelpad = 3.0
        return ax
    a, b, c = [panel(x, width) for x, width in columns]
    for (x, _), title in zip(columns, ("(a)  Clinical coverage", "(b)  Distance to reference", "(c)  Input amplitude")):
        fig.text(x/w, 55.4/h, title, ha="left", va="center", fontsize=8.5, weight="bold")

    def legend(ax, handles):
        ax.legend(handles=handles, loc="lower left", bbox_to_anchor=(0, 1.015),
                  frameon=False, ncol=1, borderaxespad=0, borderpad=0, handlelength=1.28,
                  handletextpad=.55, labelspacing=.3, fontsize=6.9)
    legend(a, [Patch(facecolor=LIGHT, label="Resection only"),
               Patch(facecolor=DARK, label="SOZ and resection")])
    legend(b, [Patch(facecolor=BLUE, label="Time-resolved"),
               Patch(facecolor=OCHRE, label="Occupation")])

    a.set(xlim=(0, 6.3), xticks=(0, 2, 4, 6), xlabel="Labeled contacts (of 10)")
    b.set(xlim=(0, .248), xticks=(0, .05, .10, .15, .20), xlabel="Mean Wasserstein distance")
    b.xaxis.set_major_formatter(FormatStrFormatter("%.2f"))
    c.set(xlim=(0, 1.12), xticks=(0, .25, .50, .75, 1), xlabel="Root-mean-square command")
    c.set_xticklabels(("0", "0.25", "0.50", "0.75", "1.00"))

    for i, (m, method_label) in enumerate(zip(METHODS, LABELS)):
        a.annotate(method_label, (0, i), xytext=(-5, 0), textcoords="offset points",
                   ha="right", va="center", fontsize=7.6, linespacing=1.03, annotation_clip=False)
        row = primary[m]
        soz, resection, either = (int(row[k]) for k in
                                  ("soz_overlap", "resection_overlap", "clinical_union_overlap"))
        both = soz + resection - either
        a.barh(i, resection - both, height=.45, color=LIGHT)
        a.barh(i, both, left=resection-both, height=.45, color=DARK)
        a.annotate(f"{either}/10", (either, i), (3.3, 0), textcoords="offset points",
                   ha="left", va="center", fontsize=7.5)
        # Each bar is the primary result. Whiskers span the three paired noise sets.
        for key, delta, color in (("all_time_w1", -.17, BLUE), ("all_occupation_w1", .17, OCHRE)):
            y = i + delta
            score = float(row[key])
            scores = [float(banks[m, bank][key]) for bank in BANKS]
            low, high = min(scores), max(scores)
            b.barh(y, score, height=.25, color=color, zorder=2)
            b.hlines(y, low, high, color=TEXT, lw=.65, zorder=3)
            b.vlines([low, high], y-.07, y+.07, color=TEXT, lw=.55, zorder=3)
            b.annotate(f"{score:.3f}", (high, y), (2.8, 0), textcoords="offset points",
                       ha="left", va="center", fontsize=6.85)
        rms = float(row["actuator_rms"])
        c.barh(i, rms, height=.45, color="#ACC4CE")
        c.annotate(f"{rms:.3f}", (rms, i), (3.3, 0), textcoords="offset points",
                   ha="left", va="center", fontsize=6.9)

    out.mkdir(exist_ok=False)
    pdf = out / "Figure_9_redraw.pdf"
    try:
        fig.savefig(pdf, metadata={"CreationDate": None, "ModDate": None})
    finally:
        plt.close(fig)
    with fitz.open(pdf) as doc:
        page = doc[0]
        text = page.get_text()
        for row in p:
            require(all(f"{float(row[k]):.3f}" in text for k in METRICS), "Missing numeric label")
        require(all(page.rect.contains(block[:4]) for block in page.get_text("blocks")), "Clipped label")
        page.get_pixmap(dpi=300, alpha=False).save(str(out / "Figure_9_redraw.png"))
        (out / "Figure_9_redraw.svg").write_text(page.get_svg_image(text_as_path=False), encoding="utf-8")
        if compare:
            # Read the independent accepted PDF only after rendering from the CSV data.
            with fitz.open(ROOT.parent / "figures" / "Figure_9.pdf") as ref:
                require(len(ref) == 1 and ref[0].rect == page.rect, "Final geometry mismatch")
                require(ref[0].get_text() == text, "Extracted labels differ from the submitted page")
                a, b = [pg.get_pixmap(matrix=fitz.Matrix(2, 2), alpha=False) for pg in (ref[0], page)]
                require((a.width, a.height, a.n, a.samples) == (b.width, b.height, b.n, b.samples),
                        "Rendering differs (check pinned Matplotlib version and Arial font availability)")
                print(f"144 dpi comparison: 0 of {a.width * a.height} pixels differ.")
    print("4 rankings; 13 inputs per ranking; 12 paired-bank evaluations; 166 x 58.5 mm.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="new output folder (must not exist)")
    parser.add_argument("--compare-render", action="store_true",
                        help="verify geometry, labels and 144 dpi pixels against the submitted PDF")
    args = parser.parse_args()
    draw(args.out, args.compare_render)


if __name__ == "__main__":
    main()
