# Skin-mounted inertial sensor error from skin motion

Code and result summaries for:

> P. O. Ajemba, "Predicting the error of a skin-mounted inertial sensor from how the skin under it moves," manuscript submitted to IEEE Transactions on Biomedical Engineering.

The paper derives the attitude, gyroscope and accelerometer errors of an inertial sensor bonded to a skin patch from the patch's rotation and displacement over its segment, reads the rotation from the surface gradients of the skin's displacement field, and checks the model on a simulated limb, foam-mounted sensors and people from two open data sets.

## Quick start

```
python3 -m pip install -r requirements.txt
./run_simulations.sh          # all simulated results and figures 2-5, no data needed
```

Developed with Python 3.13, NumPy 2.5, SciPy 1.18 and Matplotlib 3.11. Scripts are run with `python3 -I` from the repository root.

## Files and what they produce

| Paper item | Script | Output in `results/` |
| --- | --- | --- |
| Error model (Section II): exact and first-order errors, patch rotation from field gradients, finite (Procrustes) form, crossover frequency | `src/site_error_model.py` | used by all scripts |
| Simulated limb, Table I, Figs. 2-3, Supplementary Fig. S1 | `src/check_known_answer.py` via `run_simulations.sh`; figures by `src/make_figures.py` | `case_walk_slow.json`, `case_walk_impacts.json`, `sweep_f0_*.json` (first-order), `sweep_f1_*.json` (finite), `patch_*.json` (footprint); `figures/fig2`-`fig5` |
| Crossover frequency, Fig. 1 | `src/make_figures.py` | `figures/fig4_crossover.png` |
| Published by-site studies, Supplementary Table S1 | `src/check_published.py` | `published_check.json` |
| Foam-mounted sensors, Table II, Fig. 4 | `src/check_diodem.py`, `src/make_diodem_figure.py` | `diodem_check.json`, `figures/fig6_diodem.png` |
| People under impacts, Table III, Fig. 5 | `src/check_kuo.py`, `src/make_kuo_figure.py` | `kuo_check.json`, `figures/fig7_kuo.png` |
| Shank vs ankle sensor, Table IV, Fig. 6 | `src/check_warmerdam.py`, `src/make_warmerdam_figure.py` | `warmerdam_check.json`, `figures/fig8_warmerdam.png` |
| Sensor vs optical markers, Table IV, Supplementary Fig. S2 | `src/check_warmerdam_markers.py`, `src/make_markers_figure.py` | `warmerdam_markers_check.json`, `figures/fig9_markers.png` |
| 4D-scan check (Table V, Supplementary Section S6) | `src/dfaust_site_error.py --fps 60` (40 mm patches by default; add `--radius 25` for the 25 mm columns; needs Dynamic FAUST and the companion skin-coordinate loaders; `--selftest` runs without data) | `dfaust_script_selftest.json`; `dfaust/README.md` (summaries are in the paper only, under the data licence) |

Figure file numbers follow the order in which they were made, not the paper's figure numbers; the table above maps them.

The simulation settings for each result file are in `run_simulations.sh`. The real-data checks need the data sets listed in `data/README.md`, which are not included.

## Licences

Code: MIT (`LICENSE`). Result summaries and figures: CC BY 4.0, except those derived from CC BY-NC-SA data sets, which are shared under CC BY-NC-SA 4.0; see `results/LICENSE.md`. Please cite the original data sets when using the corresponding results.

## Citation

See `CITATION.cff`.
