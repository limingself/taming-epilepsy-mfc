"""Entry point in final Physica D manuscript order. The default is read-only."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
# Stable research script names need not match the paper's final numbering.
# Tuple consists of script, optional switch, and new output directory option.
DRAW = {
    "2": ("part2_rc_sde/figure_02_rc_sde_prediction.py", "--output-dir"),
    "3": ("part2_rc_sde/figure_05_input_ablation.py", "--out"),
    "4": ("part3_mfc/figure_06_actor_wgan_control.py", "--redraw", "--output-dir"),
    "5": ("part3_mfc/figure_08_all36_controlled_distributions.py", "--redraw", "--output-dir"),
    "6": ("part3_mfc/figure_07_mfc_ablation.py", "--redraw", "--output-dir"),
    "7": ("part3_mfc/figure_09_trivial_baselines.py", "--redraw", "--output-dir"),
    "8": ("part1_network/figure_01_plv_network_selection.py", "--out"),
    "9": ("publication/fig9/replot.py", "--out"),
    "S1": ("part2_rc_sde/figure_03_all36_distributions.py", "--out"),
    "S2": ("part2_rc_sde/figure_04_distribution_errors.py", "--out"),
    "S3": ("publication/redraw_supplement.py", "--figure", "S3", "--out"),
}


def invoke(script, *arguments):
    env = dict(os.environ, MPLBACKEND="Agg", OPENBLAS_NUM_THREADS="1",
               OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", PYTHONHASHSEED="0",
               SOURCE_DATE_EPOCH="0")
    env.setdefault("MPLCONFIGDIR", str(ROOT / ".runtime" / "matplotlib"))
    subprocess.run([sys.executable, "-B", str(ROOT / script), *map(str, arguments)],
                   cwd=ROOT, env=env, check=True)


def compare_page(key, result_dir):
    """Compare the data-driven rendering to submission at 144 dpi, not just to a file hash."""
    import fitz
    files = list(result_dir.glob("*.pdf"))
    if len(files) != 1:
        raise ValueError(f"Fig. {key}: expected one generated PDF, found {len(files)}")
    ref = ROOT / "publication" / "figures" / f"Figure_{key}.pdf"
    with fitz.open(files[0]) as actual, fitz.open(ref) as expected:
        if len(actual) != 1 or len(expected) != 1:
            raise ValueError(f"Fig. {key}: expected a single page")
        a, b = actual[0], expected[0]
        if a.rect != b.rect or a.get_text() != b.get_text() or (
                a.get_pixmap(matrix=fitz.Matrix(2, 2)).samples !=
                b.get_pixmap(matrix=fitz.Matrix(2, 2)).samples):
            raise ValueError(f"Fig. {key}: layout, text or 144 dpi pixels differ. Check locked environment and fonts.")
    return f"Fig. {key}: text and 144 dpi pixels match; identical PDF bytes: {files[0].read_bytes() == ref.read_bytes()}"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--part", choices=("all", "1", "2", "3"), help="legacy read-only verification alias")
    sub = p.add_subparsers(dest="command")
    v = sub.add_parser("verify", help="check submitted figure bytes and reconstruct the reported outcomes")
    v.add_argument("--layout", action="store_true", help="also inspect final PDFs using Poppler")
    e = sub.add_parser("export", help="copy the locked final figures and tables, without redrawing")
    e.add_argument("--out", type=Path, required=True)
    d = sub.add_parser("redraw", help="run the indicated public numerical plotters into a fresh directory")
    d.add_argument("--out", type=Path, required=True)
    d.add_argument("--fig", choices=DRAW, nargs="+", default=list(DRAW))
    d.add_argument("--compare-render", action="store_true", help="also compare the new PDFs with the submitted text and 144 dpi pixels")
    a = p.parse_args()
    if a.part:
        if a.command:
            p.error("Choose either a command or the legacy --part option.")
        return invoke("verify_outputs.py", *(("--part", a.part) if a.part != "all" else ()))
    if a.command in (None, "verify"):
        return invoke("publication/reproduce.py", "verify", *(("--layout",) if getattr(a, "layout", False) else ()))
    out = a.out.expanduser().resolve()
    if out.exists():
        p.error("Use a new output directory; refusing to overwrite anything.")
    if a.command == "export":
        return invoke("publication/reproduce.py", "export", "--out", out)
    if len(a.fig) != len(set(a.fig)):
        p.error("Each figure can be requested only once.")
    invoke("publication/reproduce.py", "verify")
    out.mkdir(parents=True, exist_ok=False)
    for key in a.fig:
        print(f"Redrawing Fig. {key} from source data", flush=True)
        invoke(*DRAW[key], out / f"Figure_{key}")
        if a.compare_render:
            print(compare_page(key, out / f"Figure_{key}"), flush=True)
    print(f"Redraws: {out}. These are computations, not copies of the submitted PDF files.")


if __name__ == "__main__":
    main()
