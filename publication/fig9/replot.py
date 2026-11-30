"""Figure 9: data-driven rendering of four actuator rankings; not a training program."""
import argparse
import csv
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ORDER = ("composite", "strength", "betweenness", "eigenvector")
LABELS = ("Composite", "Strength", "Betweenness", "Eigenvector")
COLORS = ("#416F9D", "#8D9FAE", "#B58361", "#857599")
BANKS = ("paper_bank", "bank_202611011", "bank_202611012")


def require(test, msg):
    if not test:
        raise ValueError(msg)


def load_scores():
    def read(name):
        with (ROOT / name).open(encoding="utf-8", newline="") as f:
            return list(csv.DictReader(f))
    p, b = read("primary.csv"), read("paired_banks.csv")
    require([r["method"] for r in p] == list(ORDER), "Expected four main-bank methods in manuscript order")
    require(all(r["actuators"] == "13" and r["soz_total_x"] == "4" for r in p), "Cardinality mismatch")
    require([int(r["soz_overlap"]) for r in p] == [1, 0, 1, 0], "SOZ coverage mismatch")
    require(all(100 * int(r["soz_overlap"]) / 4 == float(r["soz_coverage_pct"]) for r in p), "Coverage mismatch")
    require(len(b) == 12 and {(r["method"], r["bank"]) for r in b} ==
            {(m,k) for m in ORDER for k in BANKS}, "Missing or duplicate method/bank")
    metrics = ("actuator_rms", "all_time_w1", "all_occupation_w1")
    for r in p + b:
        require(all(math.isfinite(float(r[x])) and float(r[x]) >= 0 for x in metrics), "Nonfinite score")
    for r in p:
        other = next(x for x in b if (x["method"],x["bank"]) == (r["method"],"paper_bank"))
        require(all(float(r[k]) == float(other[k]) for k in metrics), "Primary table disagrees with paired banks")
    require(all(min((r for r in b if r["bank"] == k), key=lambda r:float(r["all_occupation_w1"]))["method"]
                == "betweenness" for k in BANKS), "Published ordering not reproduced")
    require([(round(float(r["all_time_w1"]),3),round(float(r["all_occupation_w1"]),3)) for r in p]
            == [(0.121,0.079),(0.181,0.145),(0.117,0.074),(0.202,0.166)], "Wrong primary values")
    return p,b


def draw(out, compare=False):
    """Render the 2026-11-01 data grid, then impose the final three PDF viewports."""
    load_scores()  # exact four primary scores, twelve bank scores, mask cardinality
    if out.exists() or out.is_symlink() or not out.parent.is_dir():
        raise ValueError("Supply a new output directory in an existing parent")
    import hashlib
    import io
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    import pandas as pd
    import numpy as np
    import fitz
    MARKERS = ("o", "s", "*", "D")
    table = pd.read_csv(ROOT/"primary.csv").set_index("method").loc[list(ORDER)]
    banks = pd.read_csv(ROOT/"paired_banks.csv")
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"],
        "font.size": 8, "axes.titlesize": 9, "axes.spines.top": False, "axes.spines.right": False,
        "axes.linewidth": .7, "svg.fonttype": "none", "pdf.fonttype": 42, "legend.frameon": False})
    fig, axes = plt.subplots(1, 3, figsize=(10.6, 3.55), gridspec_kw={"width_ratios": [1, 1.15, 1.15]})
    fig.subplots_adjust(left=.065, right=.985, bottom=.27, top=.85, wspace=.50)
    x = np.arange(4)
    ax = axes[0]
    ax.bar(x, table.soz_coverage_pct, color=COLORS, width=.62)
    for i, row in enumerate(table.itertuples()):
        ax.text(i, row.soz_coverage_pct + 2.4, f"{row.soz_overlap}/4", ha="center", fontsize=8)
    ax.set(ylim=(0, 100), yticks=[0, 25, 50, 75, 100], ylabel="SOZ coverage (%)", title="Clinical overlap")
    ax.set_xticks(x, LABELS, rotation=35, ha="right")
    ax = axes[1]
    for i, method in enumerate(ORDER):
        row = table.loc[method]
        ax.plot(i-.12, row.all_time_w1, "o", color=COLORS[i], markersize=6)
        ax.plot(i+.12, row.all_occupation_w1, "^", color=COLORS[i], markersize=6)
    ax.set(ylim=(0, None), ylabel=r"Mean distance to reference ($W_1$)", title="Distribution matching")
    ax.set_xticks(x, LABELS, rotation=35, ha="right")
    ax.legend(handles=[Line2D([0], [0], color="#555555", marker="o", linestyle="", label="Time-resolved"),
        Line2D([0], [0], color="#555555", marker="^", linestyle="", label="Occupation")],
        fontsize=7, loc="lower left")
    ax = axes[2]
    for i, method in enumerate(ORDER):
        row = table.loc[method]
        values = banks[banks.method == method]
        # Light points are technical evaluation banks, not training replicates.
        ax.scatter(values.actuator_rms, values.all_occupation_w1, s=22, marker=MARKERS[i], color=COLORS[i], alpha=.38)
        ax.scatter(row.actuator_rms, row.all_occupation_w1, s=85 if i == 2 else 55, marker=MARKERS[i],
                   facecolors="none", edgecolors=COLORS[i], linewidths=1.2,
                   label=LABELS[i], zorder=3)
    ax.set(xlabel="Actuator-command RMS", ylabel=r"Occupation $W_1$", title="Performance and input cost")
    ax.legend(loc="best", fontsize=7)
    ax.margins(y=.12)
    ax.set_xlim(.57, .86)
    ax.set_xticks([.60, .65, .70, .75, .80, .85])
    for label, ax in zip("abc", axes):
        ax.text(-.20, 1.08, label, transform=ax.transAxes, weight="bold", fontsize=11)
        ax.grid(axis="y", color="#E5E8EB", linewidth=.45, zorder=0)
        ax.set_axisbelow(True)

    raw = io.BytesIO()
    fig.savefig(raw, format="pdf", dpi=300, facecolor="white",
                metadata={"CreationDate":None,"ModDate":None})
    plt.close(fig)
    # Each row is (destination x, y, width, height, source translation x, y)
    # in the submitted PDF's *bottom-left*, big-point coordinate system.
    placements = ((0,228,238,223,-1,206),(255,228,238,223,4,206),(127.5,0,238,223,-397.5,-22))
    with fitz.open(stream=raw.getvalue(), filetype="pdf") as source, fitz.open() as built:
        art_stream_sha = hashlib.sha256(source[0].read_contents()).hexdigest()
        final = built.new_page(width=493,height=451)
        # Import the newly generated artwork and its fonts / graphics resources as a PDF form.
        full = final.show_pdf_page(fitz.Rect(0,0,493,451),source,0,keep_proportion=False)
        key, resources = built.xref_get_key(final.xref, "Resources")
        require(key=="xref","Unexpected PDF resource dictionary")
        built.xref_set_key(int(resources.split()[0]),"XObject/Art",f"{full} 0 R")
        commands = "".join(f"q {x:g} {y:g} {w:g} {h:g} re W n 1 0 0 1 {tx:g} {ty:g} cm /Art Do Q\n"
                           for x,y,w,h,tx,ty in placements)
        built.update_stream(final.get_contents()[0],commands.encode("ascii"))
        final = built.reload_page(final)
        out.mkdir(exist_ok=False)
        built.save(out/"Figure_9_redraw.pdf",garbage=4,deflate=True)
        (out/"Figure_9_redraw.svg").write_text(final.get_svg_image(text_as_path=False),encoding="utf-8")
        final.get_pixmap(dpi=300,alpha=False).save(str(out/"Figure_9_redraw.png"))
    print("4 rankings; 12 paired-bank evaluations; betweenness lowest occupation W1 for every bank.")
    print(f"Reconstructed 493 x 451 bp vector page; unwrapped drawing stream SHA256: {art_stream_sha}")
    if compare:
        # The independent submitted PDF is read for verification only, never as drawing input.
        with fitz.open(ROOT.parent/"figures"/"Figure_9.pdf") as ref, fitz.open(out/"Figure_9_redraw.pdf") as new:
            require(len(ref)==len(new)==1 and ref[0].rect==new[0].rect,"Final geometry mismatch")
            require(ref[0].get_text()==new[0].get_text(),"Extracted labels differ from the submitted page")
            rasters=[p[0].get_pixmap(matrix=fitz.Matrix(2,2),alpha=False) for p in (ref,new)]
            samples=[np.frombuffer(p.samples,np.uint8).reshape(p.height,p.width,p.n) for p in rasters]
            diff=np.any(samples[0]!=samples[1],axis=2)
            print(f"144 dpi comparison: {int(diff.sum())} of {diff.size} pixels differ.")
            require(not diff.any(),"Rendering differs (check pinned Matplotlib version and Arial font availability)")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True,help="new output folder (must not exist)")
    parser.add_argument("--compare-render",action="store_true",help="after drawing, compare geometry, text and 144 dpi pixels with the submitted figure")
    args=parser.parse_args()
    draw(args.out,args.compare_render)


if __name__ == "__main__":
    main()
