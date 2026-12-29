# Check 8: Dynamic FAUST 4D scans (summary only)

Run in Peter's engineering-research workspace on Dec 26, 2026, next to the Dynamic FAUST data,
with src/dfaust_site_error.py (functions unchanged; the run used a wrapper that skipped segments
with no usable site, a fix now in the script). Dynamic FAUST is licensed for non-commercial
research and may not be shared, so only per-segment medians appear in the paper. No vertex
positions, scans or per-site values are kept here.

Main run: 55 hopping, running and jumping sequences, 10 people, 60 fps, 40 mm patches,
24 sites per segment, 12 Hz low-pass before derivatives. The script's default patch radius is now
40 mm; the 25 mm checks need --radius 25 (and --out, so each run keeps its own file). Checks: 25 mm patches, 6 Hz low-pass,
the same sequences cut to 10 fps.
