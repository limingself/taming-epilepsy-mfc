# HUP065 and HUP080: current manuscript replays

The manuscript presents HUP060 first, followed by **HUP065 (S4)** and
**HUP080 (S5)**. The last two cases show the all-contact controlled amplitude
distributions. Both follow the HUP060 data processing, model and mean-field
control procedure: fit each patient's dynamics on run-01, calibrate noise and
input scales on run-01, and evaluate paired free/controlled simulations in a
preselected one-second window from run-02. See the
[shared training and replay instructions](single_window_replay/README.md).

| Figure | Controlled distributions | Per-contact metrics |
|---|---|---|
| S4, HUP065 (64 contacts; 32 direct inputs) | [PDF](single_window_replay/publication/HUP065/HUP065_run02_full_all64.pdf) · [PNG](single_window_replay/publication/HUP065/HUP065_run02_full_all64.png) | [CSV](single_window_replay/publication/HUP065/contact_metrics.csv) |
| S5, HUP080 (96 contacts; 76 direct inputs) | [PDF](single_window_replay/publication/HUP080/HUP080_run02_full_all96.pdf) · [PNG](single_window_replay/publication/HUP080/HUP080_run02_full_all96.png) | [CSV](single_window_replay/publication/HUP080/contact_metrics.csv) |

Verify the released figures and metrics from the repository root without patient recordings:

```powershell
python patient_extensions/single_window_replay/verify_publication.py
```

Raw recordings and external patient weights are not bundled. See [data access terms](../DATA_NOTICE.md).
