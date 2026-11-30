"""Maintainer-only refresh for the final release's explicit public integrity ledger.

Check mode is read-only. The independent publication/manifest.json anchors the
actual Overleaf outputs; this script neither changes nor approves those hashes.
"""
import argparse
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "CURRENT_PROJECT_MANIFEST.json"
REPLAY = "patient_extensions/single_window_replay"


def payload():
    records = {
        "CURRENT_RELEASE.json", "PAPER_FINAL_VERSION.json", "paper_figures.json",
        "part3_mfc/model_core.py", "part3_mfc/train_full_wgangp.py",
        "part3_mfc/current_controller.py", "output/physicad/Figures_2-4_RPFa2.pdf",
        f"{REPLAY}/reported_results.json",
        "output/part3/source_data/figures_06_08/current_results.json",
        "output/part3/source_data/figures_06_08/channel_metrics.csv",
        "output/part3/source_data/figure_07/ablation_aggregation_qa.json",
        "output/part3/source_data/figure_09_trivial_baselines/trivial_baseline_summary.csv",
        "output/part3/source_data/figure_10_loss/HUP060_WGANGP_loss_source.csv",
        "output/part3/source_data/figure_10_loss/training_contract.json",
    }
    slots = json.loads((ROOT / "paper_figures.json").read_text(encoding="utf-8"))
    for f in slots["figures"]:
        if f["part"] == 3 or f["number"] in (2, 5):
            records.update(f["output_directory"] + "/" + f["stem"] + "." + fmt for fmt in f["formats"])
    for code in ("HUP065", "HUP080"):
        record = slots["red_manuscript_figures"]["S4" if code == "HUP065" else "S5"]
        records.update(record[k] for k in ("pdf", "png", "metrics"))
    rows = []
    for rel in sorted(records):
        data = (ROOT / rel).read_bytes()
        rows.append(dict(path=rel, bytes=len(data), sha256=hashlib.sha256(data).hexdigest()))
    return dict(schema_version=3, release="physicad-final-20261130",
                scope="Curated numerical source/plot and pinned-code bytes. Final PDF/table hashes are maintained separately in publication/manifest.json; Git identifies all remaining source files.",
                publication_manifest="publication/manifest.json", files=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="explicitly refresh the ledger after a reviewed release change")
    args = parser.parse_args()
    calculated = payload()
    if args.write:
        DEST.write_text(json.dumps(calculated, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    elif json.loads(DEST.read_text(encoding="utf-8")) != calculated:
        raise SystemExit("Release ledger differs; investigate before refreshing.")
    print(f"{'Wrote' if args.write else 'Verified'} {len(calculated['files'])} integrity records.")
