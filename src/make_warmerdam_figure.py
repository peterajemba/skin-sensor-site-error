"""Fig. 7: the slow regime on people (Check 6). Slope and correlation of the
gyro tilt against the accelerometer tilt between shank and ankle sensors,
0.2-1 Hz, against the ratio of the lever-arm term to the gravity-leakage term.
Reads results/warmerdam_check.json only. Run: python3 -I src/make_warmerdam_figure.py"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
COL = {"other": "#2a6fb0", "daily living": "#d9822b", "walking": "#888888"}
LAB = {"other": "chair rises, set movements", "daily living": "daily living", "walking": "walking"}

d = [r for r in json.load(open(os.path.join(ROOT, "results", "warmerdam_check.json")))
     if "slope_slow" in r and r["tilt_gyro_deg"] >= 0.2]
fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.7), constrained_layout=True)
for a, key, ylab, ylim in ((ax[0], "slope_slow", "slope (model: 1)", (-1, 2.5)),
                           (ax[1], "corr_slow", "correlation", (-0.5, 1.05))):
    for g in ("walking", "daily living", "other"):
        s = [r for r in d if r["group"] == g]
        a.scatter([r["lever_to_tilt"] for r in s], [r[key] for r in s], s=7, alpha=0.6,
                  color=COL[g], label=LAB[g], linewidths=0)
    for lo, hi in ((0.3, 2), (2, 5), (5, 30)):
        s = [r[key] for r in d if lo <= r["lever_to_tilt"] < hi]
        a.plot([lo, hi], [np.median(s)] * 2, color="black", lw=1.5)
    if key == "slope_slow":
        a.axhline(1, color="black", lw=0.6, ls=":")
    a.set_xscale("log"); a.set_xlim(0.3, 30); a.set_ylim(*ylim)
    a.set_xlabel("lever-arm term / gravity leakage"); a.set_ylabel(ylab)
ax[0].set_title("(a) slope, with bin medians", fontsize=9)
ax[1].set_title("(b) correlation", fontsize=9)
ax[1].legend(frameon=False, fontsize=7, loc="lower left", markerscale=2.5)
out = os.path.join(ROOT, "results", "figures", "fig8_warmerdam.png")
fig.savefig(out, dpi=200)
print(out)
