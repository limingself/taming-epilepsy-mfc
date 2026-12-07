"""Verify and export the submitted Physica D figures and public numerical results.

Python standard library only.  This is not a model-training or figure-redraw command.
"""
import argparse
import csv
import hashlib
import io
import json
import math
import re
import statistics
import subprocess
import sys
import zipfile
from pathlib import Path, PurePosixPath


HERE = Path(__file__).resolve().parent
FIGURES = [str(n) for n in range(1, 10)] + [f"S{n}" for n in range(1, 6)]
CONTROLLER = "controller_checkpoints_and_metrics.csv"
ARMS = {"060-Full-current": 700, "060-NoWGAN": 850, "060-NoGraphSpread": 400, "060-NoDeviation": 450}
PUBLIC_COLUMNS = ("controller_id", "checkpoint_sha256", "inputs", "contacts", "actor_updates",
                  "selected_update", "time_W1", "occupation_W1", "RMS_global",
                  "E_total_mean", "peak_max", "saturation_max", "critic_updates")
TABLES = (CONTROLLER, "hup060_baseline_results_by_seed.csv", "hup060_baseline_summary.csv",
          "hup060_contact_moments_and_distances.csv", "hup060_training_losses.csv")


def require(test, message):
    if not test:
        raise ValueError(message)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def rows(data):
    return list(csv.DictReader(io.StringIO(data.decode("utf-8-sig"), newline="")))


def project_controllers(data):
    selected = [r for r in rows(data) if r["controller_id"] in ARMS]
    require(len(selected) == len(ARMS) and {r["controller_id"] for r in selected} == set(ARMS),
            "Missing/duplicate current HUP060 arms")
    out = io.StringIO(newline="")
    writer = csv.DictWriter(out, fieldnames=PUBLIC_COLUMNS, lineterminator="\n", extrasaction="ignore")
    writer.writeheader()
    writer.writerows(selected)
    return out.getvalue().encode("utf-8")


def safe_path(root, key):
    p = PurePosixPath(key)
    require(not p.is_absolute() and all(x not in {".", ".."} and ":" not in x and "\\" not in x for x in p.parts),
            f"Unsafe relative path: {key}")
    out = root.joinpath(*p.parts)
    require(out.resolve().is_relative_to(root.resolve()), f"Path escapes package: {key}")
    return out


def load_manifest():
    return json.loads((HERE / "manifest.json").read_text(encoding="utf-8"))


def check_registry(m):
    fs, ts = m["figures"], m["tables"]
    require([f["id"] for f in fs] == FIGURES, "Unexpected manuscript figure order")
    require([f["archive_member"] for f in fs] == [f"Figure/Figure_{x}.pdf" for x in FIGURES],
            "Unexpected figure source/order")
    require([t["archive_member"] for t in ts] == list(TABLES), "Unexpected table membership")
    for item in fs + ts:
        require(item["file"] == ("figures/" + Path(item["archive_member"]).name if item in fs
                                  else "tables/" + item["archive_member"]), "Unexpected release layout")
        require(re.fullmatch(r"[0-9a-f]{64}", item["released_sha256"]), "Invalid SHA-256")
    require(m["representative_contacts"] == ["RPFa3", "RPFa2", "RAFa4"], "Wrong representative contacts")
    ids = [label for label, record in m["acceptance"].items()]
    require(ids == ["HUP060", "HUP065", "HUP080"], "Unexpected patient set/order")


def validate_one(item, data):
    require(digest(data) == item["released_sha256"], f"SHA-256 mismatch: {item['file']}")
    if item["file"].endswith(".pdf"):
        require(data.startswith(b"%PDF-"), f"Not a PDF: {item['file']}")
    else:
        require(not re.search(rb"(?:[A-Za-z]:[\\/]|/Users/|/home/|/mnt/)", data), "Local path in public CSV")


def archive_contents(m, archive):
    require(digest(archive.read_bytes()) == m["source_zip_sha256"], "Wrong source ZIP")
    with zipfile.ZipFile(archive) as z:
        names = z.namelist()
        members = [f["archive_member"] for f in m["figures"] + m["tables"]] + [m["manuscript_member"]]
        require(all(names.count(x) == 1 for x in members), "Missing or duplicate source member")
        tex = z.read(m["manuscript_member"])
        require(digest(tex) == m["manuscript_sha256"], "Wrong manuscript source")
        found = re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{Figure/Figure_([0-9S]+)\.pdf\}", tex.decode())
        require(list(dict.fromkeys(found)) == FIGURES and found.count("9") == 3,
                "Manuscript figure placement does not match the locked order")
        for item in m["figures"] + m["tables"]:
            member = item["archive_member"]
            data = z.read(member)
            require(digest(data) == item["source_sha256"], f"Wrong ZIP member: {member}")
            if member == CONTROLLER:
                data = project_controllers(data)
            elif item.get("id") == "9" and "revision" in item:
                # The legacy ZIP was verified above. Export the separately pinned,
                # approved revision for this figure only, not its legacy artwork.
                data = safe_path(HERE, item["file"]).read_bytes()
            validate_one(item, data)
            yield item, data


def scoring(m, csv_060, repo):
    for case, expected in m["acceptance"].items():
        if case == "HUP060":
            values = rows(csv_060)
            fields = ("time_w1_free", "time_w1_full", "occupation_w1_free", "occupation_w1_full")
            flag, channel = "direct_actuator", "channel"
        else:
            support = m["metric_sources"][case]
            data = safe_path(repo, support["repository_file"]).read_bytes()
            # Git for Windows may check out public CSVs using CRLF: the raw source hash is
            # retained separately; the normalized signature is for this text dependency only.
            require(digest(data.replace(b"\r\n", b"\n")) == support["lf_sha256"], f"{case}: changed source scores")
            values = rows(data)
            fields = ("free_time_W1", "full_time_W1", "free_occupation_W1", "full_occupation_W1")
            flag, channel = "direct_input", "contact"
        n = len(values)
        require(n == expected["contacts"] == len({r[channel] for r in values}), f"{case}: channel count")
        require(all(r[flag] in {"True", "False"} for r in values)
                and sum(r[flag] == "True" for r in values) == expected["actuators"], f"{case}: actuator count")
        scores = [[float(r[f]) for f in fields] for r in values]
        require(all(math.isfinite(x) and x >= 0 for series in scores for x in series), f"{case}: invalid W1")
        means = [statistics.fmean(c) for c in zip(*scores)]
        reductions = [100 * (1 - means[i+1]/means[i]) for i in (0, 2)]
        counts = [sum(r[i+1] < r[i] for r in scores) for i in (0, 2)]
        require([round(x, 3) for x in means] == expected["time_free_controlled_then_occupation_free_controlled"]
                and [round(x, 1) for x in reductions] == expected["reduction_percent"]
                and counts == expected["contacts_improved"], f"{case}: aggregate does not match final paper")
        print(f"{case}: W1(time, occ) reductions {reductions[0]:.1f}%, {reductions[1]:.1f}%; improved {counts[0]}/{n}, {counts[1]}/{n}")


def verify(m, repo):
    check_registry(m)
    for name, expected in m["figure9_score_sources_lf_sha256"].items():
        content = safe_path(HERE, name).read_bytes()
        require(digest(content.replace(b"\r\n", b"\n")) == expected, f"Figure 9 source score mismatch: {name}")
    for item in m["figures"] + m["tables"]:
        validate_one(item, safe_path(HERE, item["file"]).read_bytes())
    for item in m["tables"]:
        data = safe_path(HERE, item["file"]).read_bytes()
        table = rows(data)
        require(len(table) == item["released_rows"], f"Wrong table length: {item['file']}")
        if item["archive_member"] == CONTROLLER:
            require(list(table[0]) == list(PUBLIC_COLUMNS), "Unexpected controller columns")
            require({r["controller_id"]: int(r["selected_update"]) for r in table} == ARMS, "Wrong checkpoints")
    scoring(m, (HERE / "tables" / TABLES[3]).read_bytes(), repo)
    print("Verified: 9 main figures, 5 supplementary figures and 5 public tables; no retraining.")


def check_pdf_layout(m):
    """Optional Poppler checks of the actual vector assets, separate from numerical checks."""
    for f in m["figures"]:
        path = str(safe_path(HERE, f["file"]))
        info = subprocess.check_output(["pdfinfo", path]).decode("utf-8", errors="replace")
        require(re.search(r"(?m)^Pages:\s+1\s*$", info), f"{f['id']}: expected a single source page")
        if f["id"] in ("2", "3", "4", "7", "9", "S4", "S5"):
            text = subprocess.check_output(["pdftotext", "-enc", "UTF-8", "-layout", path, "-"]).decode("utf-8")
            if f["id"] in ("2", "3", "4"):
                pos = [text.find(c) for c in m["representative_contacts"]]
                require(0 <= pos[0] < pos[1] < pos[2], f"{f['id']}: wrong panel order")
            if f["id"] == "3":
                require("post hoc display" not in text.lower(), "Unexpected Figure 3 footer")
            if f["id"] == "7":
                require("MPC" in text and "damping" in text.lower(), "Figure 7 is not the submitted MPC comparison")
            if f["id"] == "9":
                require(all(label in text for label in ("Clinical coverage", "Distance to reference", "Input amplitude",
                                                        "Resection only", "SOZ and resection", "5/10", "2/10")),
                        "Figure 9 is not the revised actuator-ranking comparison")
            if f["id"] in {"S4", "S5"}:
                case, n = ("HUP065", 64) if f["id"] == "S4" else ("HUP080", 96)
                require(case in text and f"All {n} contacts" in text, f"{f['id']}: wrong all-contact plate")
    print("PDF layout checks passed (14 single pages, representative panels, Figure 3 footer, Figure 7 and S4/S5).")


def write_export(items, out):
    # Refuse existing *even empty* destinations, including links and the repository itself.
    # Read and validate all inputs first: invalid input must never create a partial export.
    files = list(items)
    require(not out.exists() and not out.is_symlink(), f"Output must be a new directory: {out}")
    require(out.parent.is_dir(), f"Output parent must already exist: {out.parent}")
    out.mkdir(exist_ok=False)
    for item, data in files:
        dest = safe_path(out, item["file"])
        dest.parent.mkdir(exist_ok=True)
        with dest.open("xb") as f:
            f.write(data)
    print(f"Exported {len(files)} locked artifacts to {out}")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(required=True, dest="action")
    ve = sub.add_parser("verify", help="hash check and recompute published patient-level results from channel scores")
    ve.add_argument("--layout", action="store_true", help="also inspect PDF page counts/labels with Poppler pdfinfo and pdftotext")
    ex = sub.add_parser("export", help="export approved PDF/table bytes (not redraw) to a NEW directory")
    ex.add_argument("--out", type=Path, required=True)
    ar = sub.add_parser("from-archive", help="audit a personally supplied final source ZIP, export only allowlisted material")
    ar.add_argument("--archive", type=Path, required=True)
    ar.add_argument("--out", type=Path, required=True)
    opts = p.parse_args(argv)
    m = load_manifest()
    check_registry(m)
    if opts.action == "from-archive":
        write_export(archive_contents(m, opts.archive), opts.out)
    else:
        verify(m, HERE.parent)
        if opts.action == "verify" and opts.layout:
            check_pdf_layout(m)
        if opts.action == "export":
            write_export(((x, safe_path(HERE, x["file"]).read_bytes()) for x in m["figures"] + m["tables"]), opts.out)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, zipfile.BadZipFile, subprocess.SubprocessError) as e:
        print(f"Verification failed: {e}", file=sys.stderr)
        sys.exit(1)
