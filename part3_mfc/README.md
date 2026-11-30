# Part III: current Full WGAN-GP controller

Use the existing `part3_model.py` entry. `source-data` and `verify` inspect the
current saved tables and approved exports only. `train --help` does not open
signals. The scientific kernel `model_core.py` retains SHA
`57da573dbe300ad6bd585fbd69e46102d9f315dba8862e63c7d3e8320b6943e1`;
only path bindings and command dispatch differ from the executed runner.

HUP060 Full starts neutral, trains for 1,000 actor updates, and selects update 700
using development-only validation. It has 13 dedicated outputs among 36 channels.
The same selected Full is used in control, component-removal, RMS-matched
baseline and actual-loss figures. Component-removal arms are separate matched
1,000-update runs; their input RMS is not forced equal.

| Existing command | Current data/figure |
|---|---|
| `figure_06_actor_wgan_control.py` | Physica D Fig. 4: Full700, RPFa3 / RPFa2 / RAFa4. The last input is graph-mediated, not direct stimulation. |
| `figure_07_mfc_ablation.py` | Fig. 6: same-Full component removals |
| `figure_08_all36_controlled_distributions.py` | Fig. 5: 6×6 four-law Full700 plate |
| `figure_09_trivial_baselines.py` | Physica D Fig. 7a–f: generic inputs, damping, tracking MPC, Full, noise sensitivity and initial mismatch |
| `figure_10_training_losses.py` | Fig. S3: actual 1,000-update raw loss and trailing 125-update median |

Defaults verify the exact adopted exports, not secretly redraw from a legacy
actor. `--redraw --output-dir NEW_EMPTY_DIRECTORY` uses permitted public CSVs
for pipeline slots 6/7/8/9; it cannot overwrite adopted outputs implicitly.
For the final eight-panel loss figure, run
`python reproduce_all.py redraw --fig S3 --out ../S3-new` from the repository
root; the released per-update scalar history suffices and no checkpoint is needed.

Fig. 7 compares 36 contacts under the same frozen HUP060 model and 13-site mask.
Mean occupation distance rounds to 0.079 for both Full and tracking MPC.
Full gives a smaller pooled standard-deviation error at 26/36 contacts (median
0.036 vs 0.095); MPC uses less command RMS (0.518 vs 0.673). The shared 1.8
limit is a bound on command amplitude, not an equal-energy constraint. Panels 7c–d report the no-input noise scan and the **initial**
mismatch; the “Noise 0.2” bar in 7a is a no-input sensitivity setting, not a trained controller.
Use [the MPC replay and scoring instructions](TRACKING_MPC.md) for the solver;
the default figure command requires no private data. The older four-panel
baseline graphic, three-panel Fig. 7 and separate noise/mismatch export are historical.

Private current run inputs/results live at
`artifacts/part3_hup060_actor_wgan_v1/current_full_wgangp/`; comparisons are in
the sibling `current_comparisons/`. The untouched PartII/free-only saved source
remains separate. `train_full_wgangp.py` and `run_component_ablation.py` bind
the current original-project paths and require explicit new tags. To start a
fresh fit from the five pinned inputs included in a full clone, run
`python tools/prepare_hup060.py --mode paired` in the repository root and
follow [the handoff](../docs/METHODS_ZH.md) for an isolated working directory.
Exact replay of the originally selected actor additionally needs its authorized
checkpoint and training summary; neither is published in this release.

```powershell
python part3_mfc/part3_model.py train --new-tag NEW_UNIQUE_RUN --epochs 1000
```

Do not reuse the adopted tag. Evaluation is disabled unless explicitly called
with `--allow-evaluation`; component evaluation also requires `--ablation`.
No synchronization command retrains or opens a terminal/outer evaluation.
Original kernel helper definitions are retained for import compatibility;
historical teacher/40-update functions are not the current command dispatcher.
