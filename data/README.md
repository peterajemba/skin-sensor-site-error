# Data (not included)

Download each data set from its source and pass its folder to the script. None is redistributed here.

| Check | Data set | Licence | Where | Script |
| --- | --- | --- | --- | --- |
| Foam-mounted sensors | DIODEM (Bachhuber et al., Sci. Data 2025) | CC BY 4.0 | doi 10.5281/zenodo.15511880 | `python3 -I src/check_diodem.py DATASET_DIR`, then `src/make_diodem_figure.py DATASET_DIR` |
| People under impacts | Rong and Kuo (IEEE TBME 2024) | CC BY-NC-SA 4.0 | Borealis, doi 10.5683/SP3/ZMMSTD (unzip each "Participant p#" folder under one ROOT) | `python3 -I src/check_kuo.py ROOT`, then `src/make_kuo_figure.py` |
| People in slow movement and walking | Warmerdam et al. (Data 2022), public healthy-adult part | CC BY-NC-SA | figshare, doi 10.6084/m9.figshare.20238006 (RAR archives; extract `*/imu/*` and `*/optical/*` under one ROOT, e.g. with bsdtar) | `python3 -I src/check_warmerdam.py ROOT`, `python3 -I src/check_warmerdam_markers.py ROOT`, then `src/make_warmerdam_figure.py` and `src/make_markers_figure.py` |
| Moving skin from 4D scans (not run) | Dynamic FAUST (Bogo et al., CVPR 2017) | Non-commercial, no redistribution | dfaust.is.tue.mpg.de | `src/dfaust_site_error.py` needs the loaders of the companion skin-coordinate code; `--selftest` runs without data |
