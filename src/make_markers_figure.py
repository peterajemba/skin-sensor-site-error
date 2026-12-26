"""Fig. 8: skin-mounted sensors against optical marker clusters (Check 7).
Slope and correlation of gyro tilt against accelerometer tilt, 0.2-1 Hz, by
segment and activity. Reads results/warmerdam_markers_check.json only.
Run: python3 -I src/make_markers_figure.py"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
d = [r for r in json.load(open(os.path.join(ROOT, "results", "warmerdam_markers_check.json")))
     if "slope_slow" in r and r["tilt_gyro_deg"] >= 0.2]
groups = [("walking", "walking"), ("daily living", "daily\nliving"), ("other", "chair rises,\nset moves")]
fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.8), constrained_layout=True)
for a, key, ylab, ylim in ((ax[0], "slope_slow", "slope (model: 1)", (-0.5, 2)),
                           (ax[1], "corr_slow", "correlation", (-0.3, 1.05))):
    pos, data, cols = [], [], []
    for i, (g, _) in enumerate(groups):
        for j, (seg, col) in enumerate((("thigh", "#2a6fb0"), ("shank", "#d9822b"))):
            data.append([r[key] for r in d if r["group"] == g and r["segment"] == seg])
            pos.append(i * 3 + j)
            cols.append(col)
    bp = a.boxplot(data, positions=pos, widths=0.8, patch_artist=True, showfliers=False,
                   medianprops=dict(color="black"))
    for patch, c in zip(bp["boxes"], cols):
        patch.set_facecolor(c); patch.set_alpha(0.7); patch.set_edgecolor(c)
    if key == "slope_slow":
        a.axhline(1, color="black", lw=0.6, ls=":")
    a.set_xticks([i * 3 + 0.5 for i in range(3)], [lab for _, lab in groups])
    a.set_ylim(*ylim); a.set_ylabel(ylab)
ax[0].set_title("(a) slope", fontsize=9); ax[1].set_title("(b) correlation", fontsize=9)
from matplotlib.patches import Patch  # noqa: E402
ax[0].legend(handles=[Patch(color="#2a6fb0", alpha=0.7, label="thigh (lever arm 23 mm)"),
                      Patch(color="#d9822b", alpha=0.7, label="shank (lever arm 114 mm)")],
             frameon=False, fontsize=7, loc="upper right", ncol=2)
out = os.path.join(ROOT, "results", "figures", "fig9_markers.png")
fig.savefig(out, dpi=200)
print(out)
