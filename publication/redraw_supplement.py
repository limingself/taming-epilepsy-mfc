"""Recreate S3 from numerical logs or S4/S5 from authorized final evaluation arrays."""
import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
CASES = {"S4": ("HUP065",64), "S5": ("HUP080",96)}


def pixel_comparison(a,b):
    """QA-only comparison of the released single-page PDF against a newly rendered one."""
    import fitz
    with fitz.open(a) as left, fitz.open(b) as right:
        if len(left)!=1 or len(right)!=1:
            raise ValueError("Expected two single-page plots")
        la, rb = left[0], right[0]
        if la.rect != rb.rect:
            raise ValueError(f"PDF geometry differs: {la.rect} vs {rb.rect}")
        pix = [p.get_pixmap(matrix=fitz.Matrix(2,2),alpha=False) for p in (la,rb)]
        arrays = [np.frombuffer(p.samples,np.uint8).reshape(p.height,p.width,p.n) for p in pix]
        diff = np.any(arrays[0]!=arrays[1],axis=2)
        return {"dpi":144,"pixels":int(diff.size),"pixels_different":int(diff.sum()),
                "fraction_different":float(diff.mean()),
                "same_extracted_text":la.get_text().strip()==rb.get_text().strip()}


def draw(figure, out, source, compare):
    out=out.resolve()
    if out.exists() or out.is_symlink() or out.is_relative_to(ROOT) or not out.parent.is_dir():
        raise ValueError("Choose a nonexistent output directory outside the repository in an existing parent")
    if figure=="S3":
        if source is not None:
            raise ValueError("S3 uses only the existing published scalar logs; omit --input")
        if __package__:
            from .s3_model_log_figure import draw_s3
        else:
            from s3_model_log_figure import draw_s3
        pdf = draw_s3(ROOT,out)
        result={"figure":figure,"source":"submitted actor table and released scalar training history",
                "training_updates":1000,"validation_records_including_initialization":22,"selected_update":700}
    else:
        if source is None or not source.is_file():
            raise ValueError("S4/S5 require --input PATH/TO/authorized_final_eval.npz")
        import pandas as pd
        subject,n = CASES[figure]
        pkg=ROOT/"patient_extensions/single_window_replay"
        subprocess.run([sys.executable,"-B",str(pkg/"render.py"),"--subject",subject,
                        "--input",str(source.resolve()),"--out",str(out)],check=True)
        local=pd.read_csv(out/"contact_metrics.csv")
        baseline=pd.read_csv(pkg/"publication"/subject/"contact_metrics.csv")
        if list(local.columns)!=list(baseline.columns) or len(local)!=n or not (
                local.contact.equals(baseline.contact) and local.direct_input.equals(baseline.direct_input)):
            raise ValueError("Rendered basis/schema does not match the released case")
        cols=[c for c in baseline.columns if c not in ("contact","direct_input")]
        a,b=local[cols].to_numpy(),baseline[cols].to_numpy()
        if not np.allclose(a,b,rtol=0,atol=1e-10,equal_nan=True):
            raise ValueError("Case drawn but numerical scores do not match the submitted tables")
        result={"figure":figure,"subject":subject,"source":"authorized submitted evaluation arrays",
                "contacts":n,"numeric_fields_per_contact":len(cols),"max_abs_table_error":float(np.nanmax(abs(a-b)))}
        base=out/f"{subject}_run02_full_all{n}"
        pdf=out/f"Figure_{figure}.pdf"
        base.with_suffix(".pdf").rename(pdf)
        base.with_suffix(".png").rename(out/f"Figure_{figure}.png")
    if compare:
        result["pdf_comparison"]=pixel_comparison(HERE/"figures"/f"Figure_{figure}.pdf",pdf)
    print(json.dumps(result,ensure_ascii=False))
    (out/"redraw_receipt.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--figure",choices=["S3",*CASES],required=True)
    p.add_argument("--out",type=Path,required=True,help="new local folder outside the repository")
    p.add_argument("--input",type=Path,help="S4/S5 only: combined single-window evaluation NPZ")
    p.add_argument("--compare-render",action="store_true",help="use PyMuPDF to compare final PDF text/geometry/144 dpi pixels")
    args=p.parse_args()
    draw(args.figure,args.out,args.input,args.compare_render)
