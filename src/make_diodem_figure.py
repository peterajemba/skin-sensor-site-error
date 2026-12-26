"""Fig. 5: the DIODEM check. (a) one trace; (b) slope and correlation by motion group.
Run: python3 -I src/make_diodem_figure.py DATASET_DIR"""
import glob
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import check_diodem as C  # noqa: E402
from site_error_model import kabsch  # noqa: E402

ROOT = os.path.dirname(HERE)
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
BLUE, ORANGE, GREY = "#2a6fb0", "#d9822b", "#888888"


def trace(D, exp="exp02", motion="motion01", seg=4):
    p = glob.glob(os.path.join(D, "arm", exp, motion + "*", f"{exp}_{motion}_imu_rigid.csv"))[0]
    cr, Xr = C.read(p)
    cn, Xn = C.read(p.replace("_imu_rigid", "_imu_nonrigid"))
    fr, wr = C.seg_cols(cr, Xr, seg)
    fn, wn = C.seg_cols(cn, Xn, seg)
    mov = np.linalg.norm(wr, axis=1) > 0.3
    Rc, _ = kabsch(wn[mov], wr[mov])
    wn, fn = wn @ Rc.T, fn @ Rc.T
    still = np.linalg.norm(wr, axis=1) < 0.05
    b = np.median((wn - wr)[still], axis=0)
    phi = np.zeros_like(wr)
    for k in range(1, len(wr)):
        phi[k] = phi[k - 1] + ((wn[k] - b) - wr[k] - np.cross(wr[k], phi[k - 1])) / C.FS - phi[k - 1] / (3 * C.FS)
    d = fn - fr
    pa = -np.cross(fr, d) / np.sum(fr ** 2, 1, keepdims=True)
    Fu = fr / np.linalg.norm(fr, axis=1, keepdims=True)
    perp = lambda x: x - np.sum(x * Fu, 1, keepdims=True) * Fu  # noqa: E731
    return perp(C.bp(phi, 0.2, 1.0)), perp(C.bp(pa, 0.2, 1.0))


def main():
    D = sys.argv[1]
    pg, pa = trace(D)
    t = np.arange(len(pg)) / C.FS
    rows = json.load(open(os.path.join(ROOT, "results", "diodem_check.json")))
    ok = [r for r in rows if np.isfinite(r["corr_slow"]) and r["phi_gyro_deg"] > 0.2]

    def grp(m):
        m = m.lower()
        if "dangle" in m:
            return "dangling"
        if any(k in m for k in ("gait", "shak", "explosiv")):
            return "gait,\nshaking,\nexplosive"
        return "other\nmotions"
    groups = ["other\nmotions", "gait,\nshaking,\nexplosive", "dangling"]
    fig, ax = plt.subplots(1, 3, figsize=(7.4, 2.6), gridspec_kw={"width_ratios": [1.6, 1, 1]})
    w = (t > 60) & (t < 90)
    j = int(np.argmax(np.std(pg[w], 0)))
    ax[0].plot(t[w], np.degrees(pg[w, j]), color=BLUE, lw=1, label="from the gyros")
    ax[0].plot(t[w], np.degrees(pa[w, j]), color=ORANGE, lw=1, ls="--", label="from the accelerometers")
    ax[0].set_xlabel("time (s)"), ax[0].set_ylabel("foam sensor tilt, 0.2–1 Hz (deg)")
    ax[0].legend(fontsize=7, frameon=False), ax[0].set_title("(a) one segment, arm chain", fontsize=9)
    rng = np.random.default_rng(0)
    for a, key, lab, ref in [(ax[1], "slope_slow", "slope", 1.0), (ax[2], "corr_slow", "correlation", None)]:
        for i, g in enumerate(groups):
            v = np.array([r[key] for r in ok if grp(r["motion"]) == g])
            a.scatter(i + rng.uniform(-0.18, 0.18, len(v)), v, s=6, color=GREY, alpha=0.6)
            a.plot([i - 0.25, i + 0.25], [np.median(v)] * 2, color=BLUE, lw=2)
            a.text(i, a.get_ylim()[1] if False else 2.9 if key == "slope_slow" else 1.05, f"n={len(v)}", ha="center", fontsize=7)
        if ref is not None:
            a.axhline(ref, color=ORANGE, lw=0.8, ls="--")
        a.set_xticks(range(3)), a.set_xticklabels(groups, fontsize=7)
        a.set_ylabel(lab)
    ax[1].set_ylim(-1, 3.1), ax[2].set_ylim(-0.6, 1.12)
    ax[1].set_title("(b) gyro tilt vs accel. tilt", fontsize=9), ax[2].set_title("(c)", fontsize=9)
    fig.tight_layout()
    out = os.path.join(ROOT, "results", "figures", "fig6_diodem.png")
    fig.savefig(out, dpi=200)
    print(out)


if __name__ == "__main__":
    main()
