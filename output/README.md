# Numerical source data and intermediate plots

Use [the final manuscript registry](../publication/manifest.json) for the numbered order of all 14 publication figures. The numbered directories under `part1`, `part2` and `part3` are *pipeline slots*, not manuscript numbers. The mapping is in [paper_figures.json](../paper_figures.json).

[Figures 2–4 (RPFa2 packet)](physicad/Figures_2-4_RPFa2.pdf) use RPFa3, RPFa2 and RAFa4. Run `python part2_rc_sde/verify_physicad_fig234.py` to check the plots and summary values. For the full final figure and released-table check, run `python verify_outputs.py` from the project root.
