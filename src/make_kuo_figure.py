"""Fig. 6: the Rong and Kuo impact check (Check 5).
(a) error RMS at the calf vs the front of the shin, one point per trial;
(b) what makes up the error during impacts; (c) crossover f* vs the wobble peak.
Reads results/kuo_check.json only. Run: python3 -I src/make_kuo_figure.py"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
BLUE, ORANGE, GREY = "#2a6fb0", "#d9822b", "#888888"

d = [r for r in json.load(open(os.path.join(ROOT, "results", "kuo_check.json"))) if "err_rms" in r]
pairs = {}
for r in d:
    pairs.setdefault((r["participant"], r["trial"]), {})[r["site"]] = r
pairs = [v for v in pairs.values() if len(v) == 2]

fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.5), constrained_layout=True)
a = ax[0]
x = np.array([v["front"]["err_rms"] for v in pairs]); y = np.array([v["rear"]["err_rms"] for v in pairs])
lim = [0, 1.05 * max(x.max(), y.max())]
a.plot(lim, lim, color=GREY, lw=0.8)
a.scatter(x, y, s=10, color=BLUE)
a.set_xlim(lim); a.set_ylim(lim)
a.set_xlabel("front of shin, m/s² RMS"); a.set_ylabel("calf, m/s² RMS")
a.set_title(f"(a) calf worse in {int(np.sum(y > x))} of {len(x)} trials", fontsize=9)

b = ax[1]
sites = ["front", "rear"]
tilt = [100 * np.median([r["tilt_share"] for r in d if r["site"] == s]) for s in sites]
mot = [100 * np.median([r["motion_share"] for r in d if r["site"] == s]) for s in sites]
xs = np.arange(2)
b.bar(xs - 0.18, mot, 0.36, color=BLUE, label="patch translation")
b.bar(xs + 0.18, tilt, 0.36, color=ORANGE, label="gravity leakage")
for i in range(2):
    b.text(xs[i] + 0.18, tilt[i] + 2, f"{tilt[i]:.1f}%", ha="center", fontsize=8, color=ORANGE)
b.set_xticks(xs, ["front of shin", "calf"]); b.set_ylabel("share of error power, %")
b.set_ylim(0, 110); b.legend(frameon=False, fontsize=7, loc="upper right")
b.set_title("(b) what the impact error is", fontsize=9)

c = ax[2]
for s, col in (("front", BLUE), ("rear", ORANGE)):
    rr = [r for r in d if r["site"] == s]
    c.scatter([r["f_peak_hz"] for r in rr], [r["f_star_hz"] for r in rr], s=10, color=col,
              label="front of shin" if s == "front" else "calf")
c.plot([0, 20], [0, 20], color=GREY, lw=0.8)
c.set_xlim(0, 20); c.set_ylim(0, 20)
c.set_xlabel("wobble peak, Hz"); c.set_ylabel("crossover f*, Hz")
c.legend(frameon=False, fontsize=7, loc="upper left")
c.set_title("(c) f* below the wobble every time", fontsize=9)

out = os.path.join(ROOT, "results", "figures", "fig7_kuo.png")
fig.savefig(out, dpi=200)
print(out)
