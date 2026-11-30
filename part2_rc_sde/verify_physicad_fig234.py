"""Verify the approved HUP060 Fig. 2–4 display against released files; no model or plotting dependencies."""
import csv
import hashlib
import json
from math import isclose, sqrt
from pathlib import Path
from statistics import correlation, mean, pstdev

ROOT = Path(__file__).resolve().parents[1]
CONTACTS = ["RPFa3", "RPFa2", "RAFa4"]
FLAGS = [(True, True, True), (True, False, True), (False, False, False)]  # actuator, SOZ, resected
RANKS = [12, 9, 22]  # descriptive occupation-W1 ranks across all 36, not a selection rule
MIDDLE_W1 = (0.06714141628096315, 0.3868074304784177, 0.0226805172741997)
SLOTS = {2: 2, 3: 5, 4: 6}
PACKET = "output/physicad/Figures_2-4_RPFa2.pdf"
PACKET_SHA = "bb00fecf0eaebf402ff064b624edc83cde770b93a4ee44585aa93d2ba9c1029c"
# Frozen approved page files, in PDF, PNG, SVG order. Fresh vector redraws may
# differ in metadata; these digests identify the actual manuscript exports.
APPROVED = {
    2: ("97def94aca71707353c78f5a5b057b704acdc7d6d453d55f97ddb0898ae3a5b8",
        "bfe02a539df987ee4559ec1000d66a892ab816a067fbd8e5223a213c9861690a",
        "20ce306f99e9448403b7245dca6b236353a9c8273dea69c5852e867d5389b787"),
    3: ("4f0af0d178dce5d7e15b7af3d67dfbcdb845eb167a642eca1576838bdc339070",
        "bd511e11ed2d4d5ef46f45a3555d11c851864d92e55585d80cfa95c17a17f389",
        "e5828050bc2541bd5b9b7fc5a0d519228d7400a99d1a14535442f8cb9d701691"),
    4: ("c0c7527e90322792757a9bdeecec8218d6f0007b977ffe99e6c7c70ff0a9e41c",
        "928cacbfc8f726a341569b8c2fc6440ecc088cfb066bac8f569b18e6b3feb06b",
        "224172522c98af914ded54a850992e347f4ddc7117e2d9a7dc850a2da1b56677"),
}
ARMS = ("state", "delay", "graph", "full")
ARM_MEANS = (0.17776141490507688, 0.14433175722772457, 0.15800979270526197, 0.10996506782603699)
FREE = "occupation_w1_free_to_reference"
FULL = "occupation_w1_wgangp_full_to_reference"


def check(condition, message):
    if not condition:
        raise ValueError(message)


def equal_number(a, b, label):
    check(isclose(float(a), float(b), rel_tol=1e-12, abs_tol=1e-13), f"{label}: {a} != {b}")


def csv_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def by_contact(path):
    rows = csv_rows(path)
    index = {r["channel"]: r for r in rows}
    check(len(index) == len(rows) == 36, f"{path.name}: expected 36 unique contacts")
    return index


def check_order(rows, label):
    check([r["channel"] for r in rows] == CONTACTS, f"{label}: wrong displayed contacts or order")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def verify(root=ROOT):
    registry = read_json(root / "paper_figures.json")
    figures = {r["number"]: r for r in registry["figures"]}
    check(hashlib.sha256((root / PACKET).read_bytes()).hexdigest() == PACKET_SHA,
          "Combined approved Fig. 2–4 packet mismatch")
    for number, slot in SLOTS.items():
        item = figures[slot]
        red_item = registry["red_manuscript_figures"][str(number)]
        check(red_item["pipeline_slot"] == slot and red_item["patient"] == "HUP060" and
              item["manuscript_figure"] == str(number), f"Fig. {number}: wrong registry mapping")
        check(item["display_contacts"] == CONTACTS, f"Fig. {number}: registry contact order mismatch")
        base = root / item["output_directory"] / item["stem"]
        for extension, expected in zip(("pdf", "png", "svg"), APPROVED[number]):
            actual = hashlib.sha256(base.with_suffix("." + extension).read_bytes()).hexdigest()
            check(actual == expected, f"Fig. {number}: {extension.upper()} differs from approved RPFa2 version")

    improved = verify_source_tables(root, figures)
    return {"status": "passed", "patient": "HUP060", "red_figures": SLOTS, "verified_export_files": 10,
            "displayed_contacts": CONTACTS, "prediction_ranks": RANKS,
            "all36_ablation_means": dict(zip(ARMS, ARM_MEANS)), "full_better_than_graph": improved}


def verify_source_tables(root, figures):
    pred_dir, abl_dir = (root / figures[s]["source_data"] for s in (2, 5))
    pred = by_contact(pred_dir / "all36_distribution_metrics.csv")
    abl = by_contact(abl_dir / "fixed_context_ablation_metrics.csv")
    control = by_contact(root / figures[8]["source_data"] / "source_data_all36_metrics.csv")
    check(pred.keys() == abl.keys() == control.keys(), "All-contact source tables do not match")
    ranked = sorted(pred, key=lambda ch: float(pred[ch]["occupation_w1"]))
    # The coarse display_class field pools SOZ/resection; use the independent
    # clinical flags to distinguish RPFa2 from RPFa3 without conflating them.
    for ch, flags in zip(CONTACTS, FLAGS):
        for field, expected_flag in zip(("selected", "soz", "resection"), flags):
            check(pred[ch][field].lower() == str(expected_flag).lower(), f"{ch}: wrong {field} flag")
        check(control[ch]["direct_actuator"].lower() == str(flags[0]).lower(), f"{ch}: wrong control assignment")
    check([ranked.index(ch) + 1 for ch in CONTACTS] == RANKS, "Prediction W1 ranks have changed")

    selected_pred = csv_rows(pred_dir / "representative_metrics.csv")
    paths = csv_rows(pred_dir / "representative_trajectory_and_error.csv")
    check([r["channel"] for r in paths] == [ch for ch in CONTACTS for _ in range(256)],
          "Expected the three fixed 256-sample paths in panel order")
    selected_abl = csv_rows(abl_dir / "selected_w1.csv")
    ctl_contract = read_json(root / figures[6]["output_directory"] / "figure_contract.json")
    selected_ctl = ctl_contract["channels"]
    for rows, label in ((selected_pred, "prediction"), (selected_abl, "ablation"), (selected_ctl, "control")):
        check_order(rows, label)
    for ch in pred:
        equal_number(pred[ch]["occupation_w1"], abl[ch]["full"], f"{ch} prediction/full arm")
    for i, ch in enumerate(CONTACTS):
        p, a, c = selected_pred[i], selected_abl[i], selected_ctl[i]
        check(p["node_class"] == c["role"] == ("selected SOZ", "selected non-SOZ", "unselected")[i],
              f"{ch}: display role mismatch")
        check(tuple(c[field] for field in ("direct_actuator", "soz", "resection")) == FLAGS[i],
              f"{ch}: control contract flags mismatch")
        check(int(p["particle_index"]) == 0 and int(p["context_index"]) == 3 and
              int(p["forecast_boundary_sample"]) == 3547 and int(p["distribution_particles"]) == 32,
              f"{ch}: prediction protocol changed")
        trace = paths[i * 256:(i + 1) * 256]
        observed = [float(r["observed"]) for r in trace]
        predicted = [float(r["predicted"]) for r in trace]
        delta = [y - x for x, y in zip(observed, predicted)]
        rms = sqrt(mean(v*v for v in delta))
        for field, calculated in (("mae", mean(abs(v) for v in delta)), ("rmse", rms),
                                  ("nrmse", rms / pstdev(observed)), ("correlation", correlation(observed, predicted))):
            equal_number(p[field], calculated, f"{ch} fixed-particle {field}")
        check(int(p["occupation_w1_rank"]) == RANKS[i], f"{ch}: rank label mismatch")
        equal_number(p["occupation_w1"], pred[ch]["occupation_w1"], f"{ch} prediction to recording")
        for arm in ARMS:
            equal_number(a[arm], abl[ch][arm], f"{ch} {arm} ablation")
        equal_number(c["free_w1_to_reference"], control[ch][FREE], f"{ch} free to reference")
        equal_number(c["full_w1_to_reference"], control[ch][FULL], f"{ch} control to reference")
    middle = CONTACTS[1]
    for value, expected in zip((pred[middle]["occupation_w1"], control[middle][FREE], control[middle][FULL]), MIDDLE_W1):
        equal_number(value, expected, "Frozen middle-contact occupation W1")

    summary = read_json(abl_dir / "unified_ablation_summary.json")
    check(summary["display_channels"] == CONTACTS, "Ablation metadata contact order mismatch")
    for arm, expected in zip(ARMS, ARM_MEANS):
        value = mean(float(row[arm]) for row in abl.values())
        equal_number(value, expected, f"Frozen all-contact {arm} mean")
        equal_number(value, summary["mean_occupation_w1"][arm], f"Released all-contact {arm} mean")
    improved = sum(float(row["full"]) < float(row["graph"]) for row in abl.values())
    check(improved == summary["n_improved_vs_previous"]["full"] == 27, "Full < graph count mismatch")
    for column, suffix, expected in ((FREE, "free", 0.3137938320029645), (FULL, "full", 0.0788465386414842)):
        value = mean(float(row[column]) for row in control.values())
        equal_number(value, expected, f"Frozen all-contact {suffix} to reference")
        equal_number(value, ctl_contract["statistics"]["all36_mean_occupation_w1_" + suffix],
                     f"Released all-contact {suffix} to reference")
    return improved


if __name__ == "__main__":
    print(json.dumps(verify(), indent=2))
