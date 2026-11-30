"""Audit or stage the exact HUP060 Full runner in a NEW private directory.

No downloads, signal deserialization, model execution, or edits to a checkout.
Use only trusted local sources; candidates must match a pinned SHA-256.
"""
import argparse
import hashlib
import json
import math
import shutil
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RUN = "artifacts/part3_hup060_actor_wgan_v1/current_full_wgangp/"
ADOPTED = RUN + "runs/fresh_seed20261011_e1000/"
OLD = "artifacts/part3_hup060_sequential_covariance_v1/run02_context3_markov_precision_joint_v1/"
BASELINE = RUN + "repro_inputs/paper_baseline_paired_comparison.npz"
# role, target in private checkout, expected digest, alternative known names
CONTRACT = ("synthesis contract", "artifacts/part3_hup060_causal_synthesis_contract_v1/synthesis_only_inputs.npz",
            "4f341fd61ff3104d56dedf7a7cf9f894823299eb4f5c6499102f258ebdc17edc", ())
PLANT = ("frozen plant", "artifacts/part2_hup060_state_dependent_optimized/hup060_state_dependent_rc.joblib",
         "a2984a7f1042f2fff1231d744405f76ca8b649c8048812d7f48249a3e02e1e43", ())
ACTOR_GUARD = ("actor fingerprint guard (not loaded)", OLD + "frozen_actor.pt",
               "5b00b8a1cd60946510edd48820dc6544adb1535ec8f36a582d37ee40bfbfb763", ())
TRACES_GUARD = ("trajectory fingerprint guard (not loaded)", OLD + "paired_rollout.npz",
                "24ee40b818c0cdb08d50280f11d34f1ed08f0c582ed4eff8728210dcb4ccc4fb", ())
BANK = ("paired evaluation bank", BASELINE,
        "bb5e43d4b8774d144e3fd598650ee1653e22f8391764467b13e403d2577d8541",
        ("artifacts/part3_hup060_actor_wgan_v1/seed20261011_adv050_anchor020/run02_development_evaluation/paired_comparison.npz",
         "output/part3/source_data/figures_06_08/paired_comparison.npz"))
FULL = ("published Full checkpoint (update 700)", ADOPTED + "frozen_actor_wgan.pt",
        "980952488c536b76cfc51fa5d979243e0a69be4cba1cbf36aacdc094e7b29ab0", ())
RECEIPT = ("published training receipt", ADOPTED + "training_summary.json",
           "0be4a9794e185faadc8576e8d6ae08895adf0166594011d350a634022d3717a3", ())
KERNELS = {"part3_mfc/model_core.py": "57da573dbe300ad6bd585fbd69e46102d9f315dba8862e63c7d3e8320b6943e1",
           "part3_mfc/train_full_wgangp.py": "a6be4aa162ffda89a0893b64dd76f43fb63efc493fe28ba7e8abc216320bee84"}
MODES = {"train": (CONTRACT, PLANT, ACTOR_GUARD, TRACES_GUARD),
         "paired": (CONTRACT, PLANT, ACTOR_GUARD, TRACES_GUARD, BANK),
         "published": (CONTRACT, PLANT, BANK, FULL, RECEIPT)}


def inside(path, base):
    return path.resolve().is_relative_to(base.resolve())


def safe_input(root, rel):
    path = root / rel
    return path.is_file() and inside(path, root)


def exact_blob(root, extra, spec):
    _, primary, digest, aliases = spec
    # Private historical layouts sometimes kept a second copy below repro_source/.
    names = (primary, *aliases, RUN + "repro_source/" + primary)
    for source, label in [(root, "checkout"), *([(extra, "supplied input root")] if extra else [])]:
        for name in names:
            if safe_input(source, name):
                value = (source / name).read_bytes()
                if hashlib.sha256(value).hexdigest() == digest:
                    return value, label
    # Only the requested local checkout's HEAD and the fixed allowlist, not remotes/history.
    # Reject LFS pointers or any other content that is not the expected bytes.
    if (root / ".git").exists() and shutil.which("git"):
        for name in (primary, *aliases):
            run = subprocess.run(["git", "-C", str(root), "cat-file", "blob", "HEAD:" + name],
                                 stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                 env=git_offline_env(), check=False)
            if not run.returncode and hashlib.sha256(run.stdout).hexdigest() == digest:
                return run.stdout, "local HEAD blob"
    return None, "missing or not the pinned bytes"


def git_offline_env():
    # Block automatic promisor-remote fetches in partial clones, including older Git.
    import os
    return dict(os.environ, GIT_NO_LAZY_FETCH="1", GIT_ALLOW_PROTOCOL="",
                GIT_TERMINAL_PROMPT="0", GIT_OPTIONAL_LOCKS="0")


def check_published_result(receipt):
    """Check recomputed new-policy ('fresh') fields, NOT the runner's historical 'paper' arm."""
    value = json.loads(receipt.read_text(encoding="utf-8"))
    numbers = {"mean_time_w1_free": 0.3471287784604517, "mean_time_w1_fresh": 0.12105060595773774,
               "mean_occupation_w1_free": 0.3137938320029644, "mean_occupation_w1_fresh": 0.07884653864148419}
    fixed = {"checkpoint_sha256": FULL[2], "selected_epoch": 700, "channels": 36, "actuators": 13,
             "channels_improved_vs_free_time": 36, "channels_improved_vs_free_occupation": 36}
    if (any(value.get(k) != v for k, v in fixed.items())
            or any(not math.isclose(float(value.get(k, math.nan)), v, abs_tol=1e-8, rel_tol=0)
                   for k, v in numbers.items())
            or not 0 <= float(value.get("no_control_parity_max_abs_error", math.inf)) <= 1e-6):
        raise ValueError("wrong checkpoint, reference distances, counts or no-control parity")
    print("PASS: update 700; all four published mean W1 endpoints, 36/36 improvements and paired free-path parity.")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode", choices=MODES, default="train",
                    help="train: training inputs only; paired: also post-freeze evaluation; published: replay original Full")
    ap.add_argument("--assets-root", type=Path, help="optional trusted private checkout-style layout")
    ap.add_argument("--apply", metavar="NEW_PRIVATE_DIR", type=Path,
                    help="copy only checked code and inputs to a new directory outside the source checkouts")
    ap.add_argument("--verify-replay", metavar="EVALUATION_SUMMARY_JSON", type=Path,
                    help="check metrics from the original update-700 replay (no asset staging)")
    opt = ap.parse_args()
    if opt.verify_replay is not None:
        if opt.apply or opt.assets_root:
            ap.error("--verify-replay cannot be combined with staging")
        try:
            check_published_result(opt.verify_replay)
        except (TypeError, ValueError):
            ap.exit(1, "Invalid or nonmatching published replay receipt.\n")
        return
    other = opt.assets_root.resolve(strict=True) if opt.assets_root else None
    if other and not other.is_dir():
        ap.error("supplied input root must be a directory")
    dest = opt.apply.absolute() if opt.apply else None
    if dest is not None and (dest.exists() or dest.is_symlink() or not dest.parent.is_dir()
                             or inside(dest, ROOT) or (other and inside(dest, other))):
        ap.error("use a NEW private directory with an existing parent, outside both source roots")
    code = [*sorted((ROOT / "mfc_pipeline").glob("*.py")), ROOT / "part2_rc_sde/part2_model.py",
            *[ROOT / rel for rel in KERNELS]]
    if (not any(p.parent == ROOT / "mfc_pipeline" and p.name == "__init__.py" for p in code)
            or not all(p.is_file() and inside(p, ROOT) and not p.is_symlink() for p in code)
            or any(hashlib.sha256((ROOT / rel).read_bytes()).hexdigest() != digest
                   for rel, digest in KERNELS.items())):
        ap.exit(1, "Missing or changed training code; restore the intended release first.\n")
    files = {}
    for spec in MODES[opt.mode]:
        data, label = exact_blob(ROOT, other, spec)
        print(f"{spec[0]}: {label}")
        if data is not None:
            files[spec[1]] = data
    if len(files) != len(MODES[opt.mode]):
        ap.exit(1, "Incomplete inputs; no files written. No substitutes or generated receipts are used.\n")
    if dest is None:
        print("PASS: hashes verified; nothing copied or executed.")
        return
    dest.mkdir(mode=0o700, exist_ok=False)
    for path in code:
        files[path.relative_to(ROOT).as_posix()] = path.read_bytes()
    for rel, data in files.items():
        target = dest / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("xb") as handle:
            handle.write(data)
    print("Prepared private runner; no model was executed. Run part3_mfc/train_full_wgangp.py there.")


if __name__ == "__main__":
    try:
        main()
    except OSError as error:
        sys.exit(f"Could not prepare runner ({type(error).__name__}); check local permissions and paths.")
