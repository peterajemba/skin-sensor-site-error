"""Figures for the line 3 draft (from results/*.json; no external data)."""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES, FIG = os.path.join(ROOT, "results"), os.path.join(ROOT, "results", "figures")
os.makedirs(FIG, exist_ok=True)
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
BLUE, ORANGE, GREY, GREEN = "#2a6fb0", "#d9822b", "#888888", "#3c9a5f"


def load(n):
    with open(os.path.join(RES, n)) as fp:
        return json.load(fp)


# Fig 2: model against exact kinematics, walking with heel strikes
d = load("case_walk_impacts.json")["sites"]
fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.4))
for a, (ke, km, lab) in zip(ax, [("att_exact_deg", "att_model_deg", "attitude error (deg)"),
                                ("gyro_exact", "gyro_model", "gyro error (rad/s)"),
                                ("accel_exact", "accel_model", "accelerometer error (m/s²)")]):
    x, y = np.array([r[ke] for r in d]), np.array([r[km] for r in d])
    lim = [0, 1.08 * max(x.max(), y.max())]
    a.plot(lim, lim, color=GREY, lw=0.8)
    a.scatter(x, y, s=10, color=BLUE)
    a.set_xlim(lim), a.set_ylim(lim)
    a.set_xlabel("exact, " + lab.split(" (")[0].replace(" error", ""))
    a.set_ylabel("model")
    a.set_title(lab, fontsize=9)
fig.tight_layout()
fig.savefig(os.path.join(FIG, "fig2_model_vs_exact.png"), dpi=200)

# Fig 3: (a) first-order vs finite model as tilt grows; (b) footprint size
fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.6))
tilts, f0g, f1g, f0a, f1a = [], [], [], [], []
for k in (1, 3, 10, 20, 40):
    a0, a1 = load(f"sweep_f0_{k}.json"), load(f"sweep_f1_{k}.json")
    tilts.append(np.median([r["tilt_rms_deg"] for r in a1["sites"]]))
    f0g.append(a0["summary"]["gyro_rel_resid_median"]), f1g.append(a1["summary"]["gyro_rel_resid_median"])
    f0a.append(a0["summary"]["accel_rel_resid_median"]), f1a.append(a1["summary"]["accel_rel_resid_median"])
ax[0].plot(tilts, 100 * np.array(f0g), "o-", color=ORANGE, label="first order, gyro")
ax[0].plot(tilts, 100 * np.array(f0a), "s--", color=ORANGE, label="first order, accelerometer")
ax[0].plot(tilts, 100 * np.array(f1g), "o-", color=BLUE, label="finite rotation, gyro")
ax[0].plot(tilts, 100 * np.array(f1a), "s--", color=BLUE, label="finite rotation, accelerometer")
ax[0].set_xscale("log"), ax[0].set_yscale("log")
ax[0].set_xlabel("median skin patch tilt over sites (deg RMS)")
ax[0].set_ylabel("model residual (% of error, median)")
ax[0].legend(fontsize=7, frameon=False)
ax[0].set_title("(a) amplitude", fontsize=9)
radii, rg, ra = [], [], []
for a_ in (5, 15, 30, 45):
    s = load(f"patch_{a_}.json")["summary"]
    radii.append(a_), rg.append(s["gyro_rel_resid_median"]), ra.append(s["accel_rel_resid_median"])
ax[1].plot(radii, 100 * np.array(rg), "o-", color=BLUE, label="gyro")
ax[1].plot(radii, 100 * np.array(ra), "s--", color=GREEN, label="accelerometer")
rr = np.linspace(5, 45, 50)
ax[1].plot(rr, 100 * ra[1] * (rr / 15) ** 2, color=GREY, lw=0.8, label="∝ radius²")
ax[1].set_xlabel("sensor footprint radius (mm)")
ax[1].set_ylabel("model residual (% of error, median)")
ax[1].legend(fontsize=7, frameon=False)
ax[1].set_title("(b) footprint", fontsize=9)
fig.tight_layout()
fig.savefig(os.path.join(FIG, "fig3_validity.png"), dpi=200)

# Fig 4: crossover, illustrative sites (inputs stated in the caption)
f = np.logspace(-1, 1.5, 200)
fig, ax = plt.subplots(figsize=(3.6, 2.8))
for (U, P, lab, c) in [(5e-3, 2, "mid shank", BLUE), (11e-3, 6, "mid thigh", ORANGE), (15e-3, 9, "near a joint", GREEN)]:
    tilt = 9.81 * np.sin(np.radians(P)) * np.ones_like(f)
    mot = (2 * np.pi * f) ** 2 * U
    ax.plot(f, tilt, color=c, lw=1)
    ax.plot(f, mot, color=c, lw=1, ls="--")
    fs = np.sqrt(9.81 * np.radians(P) / U) / (2 * np.pi)
    ax.plot([fs], [9.81 * np.sin(np.radians(P))], "o", color=c, ms=4)
    ax.text(0.12, 9.81 * np.sin(np.radians(P)) * {"mid shank": 1.15, "mid thigh": 0.62, "near a joint": 1.15}[lab],
            f"{lab}, f* = {fs:.1f} Hz", fontsize=7, color=c)
ax.set_xscale("log"), ax.set_yscale("log")
ax.set_xlim(0.1, 30), ax.set_ylim(0.01, 100)
ax.set_xlabel("frequency of the skin's motion (Hz)")
ax.set_ylabel("accelerometer error (m/s²)")
ax.text(0.12, 20, "solid: gravity leakage g·sin(tilt)\ndashed: relative motion (2πf)²·U", fontsize=7)
fig.tight_layout()
fig.savefig(os.path.join(FIG, "fig4_crossover.png"), dpi=200)

# Fig 5: site maps on the simulated thigh: displacement vs sensor errors
for case, name in [("case_walk_impacts.json", "fig5_site_maps.png")]:
    d = load(case)["sites"]
    zs = sorted({r["z_mm"] for r in d})
    ps = sorted({r["psi_deg"] for r in d})
    fig, ax = plt.subplots(1, 4, figsize=(7.4, 2.5), sharey=True)
    for a, (k, lab) in zip(ax, [("disp_rms_mm", "skin displacement (mm)"), ("att_exact_deg", "attitude error (deg)"),
                                ("gyro_exact", "gyro error (rad/s)"), ("accel_exact", "accel. error (m/s²)")]):
        M = np.full((len(zs), len(ps)), np.nan)
        for r in d:
            M[zs.index(r["z_mm"]), ps.index(r["psi_deg"])] = r[k]
        im = a.imshow(M, origin="upper", aspect="auto", cmap="viridis",
                      extent=[-22.5, 337.5, zs[-1] + 25, zs[0] - 25])
        a.set_xticks([0, 90, 180, 270])
        a.set_xticklabels(["front", "side", "back", "side"], fontsize=7)
        a.set_title(lab, fontsize=8)
        fig.colorbar(im, ax=a, fraction=0.05, pad=0.03)
    ax[0].set_ylabel("distance from hip (mm)")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, name), dpi=200)
print("figures in", FIG, sorted(os.listdir(FIG)))
