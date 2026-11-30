"""Independently rescore Figure 9 with the owner's restricted, frozen paired rollouts.

Reads only the 3 numeric arrays required for these metrics, never the actual recordings,
identity labels, or a pickled checkpoint. No outputs are written and no network is used.
"""
import argparse
from pathlib import Path

import numpy as np
from replot import load_scores


def w1_columns(x, y):
    """Exact equal-weight empirical W1 down axis 0 for unequal sample counts."""
    n, m = x.shape[0], y.shape[0]
    edges = np.union1d(np.arange(n + 1) / n, np.arange(m + 1) / m)
    mid = (edges[1:] + edges[:-1]) * .5
    a = np.sort(x, axis=0)[(mid * n).astype(int)]
    b = np.sort(y, axis=0)[(mid * m).astype(int)]
    return np.tensordot(np.diff(edges), np.abs(a-b), axes=(0,0))


def rescore(root):
    _, expected = load_scores()
    max_error = 0.
    for row in expected:
        method, bank = row["method"], row["bank"]
        f = root / "runs" / method / "evaluation" / f"paired_{bank}.npz"
        with np.load(f, allow_pickle=False) as a:
            pred = a["candidate_controlled_scaled"]
            ref = a["reference_validation_scaled"]
            u = a["controls"]
        if pred.shape != (32,256,36) or ref.shape != (15,256,36) or u.shape != (32,256,13):
            raise ValueError(f"{method}/{bank}: incompatible shape {pred.shape}/{ref.shape}/{u.shape}")
        measured = np.array([np.sqrt(np.mean(np.square(u))), w1_columns(pred,ref).mean(),
                             w1_columns(pred.reshape(-1,36),ref.reshape(-1,36)).mean()])
        target = np.array([float(row[k]) for k in ("actuator_rms","all_time_w1","all_occupation_w1")])
        error = float(np.max(np.abs(measured-target)))
        if not np.isfinite(error) or error > 1e-10:
            raise ValueError(f"{method}/{bank}: RMS/time-W1/occupation-W1 mismatch, max error {error}")
        max_error = max(max_error,error)
    print(f"Recomputed three metrics in all 12 frozen evaluations; maximum absolute error {max_error:.3g}.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive-dir", type=Path, required=True, help="approved archive containing runs/METHOD/evaluation/paired_BANK.npz")
    rescore(p.parse_args().archive_dir)
