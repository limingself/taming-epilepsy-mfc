# Research data and clinical-use notice

The code and de-identified result tables support the final Physica D figures. See the [publication registry](publication/manifest.json) for the exact artifacts and [single-window replay guide](patient_extensions/single_window_replay/README.md) for the HUP065 and HUP080 input roles and training procedures.

The original EEG archives are **not** redistributed. Obtain OpenNeuro dataset `ds004100`, version 1.1.3 (DOI: `10.18112/openneuro.ds004100.v1.1.3`), independently and follow the dataset terms, ethics documentation and requested attribution. HUP060, HUP065 and HUP080 are de-identified subject codes. Channel labels and seizure-onset/resection annotations are retained only at the electrode level needed for the study. Do not add raw EDF/ZIP files, new patient arrays or access credentials to the repository.

The previously committed HUP060 files under `artifacts/` and `output/` include derived numerical data and some serialized models. They do not constitute a complete current Full700 training bundle. Only load trusted Joblib or PyTorch artifacts after checking the documented hashes. HUP065/HUP080 signal arrays, fitted models and complete training histories are not distributed. Their replay entry points instead prepare each case from separately obtained recordings.

Checking released plots against their hashes, recomputing metrics from tables and running an entire fit from recordings are different operations. Controlled trajectories are model simulations, not recorded stimulation responses. This software is for research and reproducibility only; it is not a medical device.
