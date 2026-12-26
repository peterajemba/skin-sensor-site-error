"""Check 7: skin-mounted sensors against optical marker clusters on the same
segment (Warmerdam et al., Data 2022, figshare doi 10.6084/m9.figshare.20238006,
CC BY-NC-SA; 21 healthy adults, public part).

Each thigh and shank carries an IMU and four optical markers. The markers'
best rigid fit gives the cluster's pose; from it come the cluster's angular
velocity and the specific force at its centroid, in its own frame, as an
ideal sensor on the cluster would read them. The IMU and the cluster are two
bodies on the same skin, close together, so in the slow band (0.2-1 Hz) the
IMU's accelerometer difference from the cluster should be gravity leakage
through their relative rotation, plus a short lever arm. Test A of Check 4
is run as in Check 6 (gyro tilt vs accelerometer tilt, lever arm fitted in
the band and removed), with the IMU's axes aligned to the cluster's by the
best rotation between their angular velocities in the task.

Run: python3 -I src/check_warmerdam_markers.py ROOT  (ROOT holds
ppNNN/imu/*.mat and ppNNN/optical/*.mat) -> results/warmerdam_markers_check.json
"""
import glob
import json
import os
import re
import sys

import numpy as np
import scipy.io as sio
from scipy.signal import butter, sosfiltfilt

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from check_kuo import slow_test  # noqa: E402
from check_warmerdam import fill, group_of, SKIP  # noqa: E402
from site_error_model import kabsch  # noqa: E402

G = 9.81
OUT = os.path.join(os.path.dirname(HERE), "results", "warmerdam_markers_check.json")
SEGS = {"thigh": "th", "shank": "sk"}
SYNC = os.environ.get("SYNC", "1") == "1"


def cluster_pose(P):
    """P: (n, m, 3) marker positions in metres. Returns R (n,3,3) mapping the
    cluster frame (template shape) to the world, and the centroid c (n,3)."""
    c = P.mean(1)
    X = P - c[:, None, :]
    T = np.median(X, axis=0)          # template shape, world-aligned at its own pose
    T -= T.mean(0)
    H = np.einsum("mi,nmj->nij", T, X)  # sum over markers T_m X_m^T
    U, _, Vt = np.linalg.svd(H)
    D = np.ones((len(P), 3))
    D[:, 2] = np.sign(np.linalg.det(np.einsum("nij,njk->nik", U, Vt)))
    R = np.einsum("nji,nj,nkj->nik", Vt, D, U)  # R = V diag(D) U^T: X_m = R T_m
    return R, c


def cluster_signals(P, fs):
    sos = butter(4, 10 / (fs / 2), output="sos")
    P = sosfiltfilt(sos, P, axis=0)
    R, c = cluster_pose(P)
    dR = np.einsum("nji,njk->nik", R[:-1], R[1:])  # R_t^T R_{t+1}
    w = 0.5 * np.stack([dR[:, 2, 1] - dR[:, 1, 2], dR[:, 0, 2] - dR[:, 2, 0],
                        dR[:, 1, 0] - dR[:, 0, 1]], -1) * fs
    w = np.vstack([w, w[-1]])
    acc = np.gradient(np.gradient(c, 1 / fs, axis=0), 1 / fs, axis=0)
    F = np.einsum("nji,nj->ni", R, acc + np.array([0, 0, G]))
    return F, w


def best_lag(a, b, fs, maxlag=0.1):
    """Delay of b behind a in seconds (sub-sample), from the cross-correlation
    of the two angular-speed signals."""
    a = a - a.mean(); b = b - b.mean()
    L = int(maxlag * fs)
    c = np.array([np.sum(a[max(0, -k):len(a) - max(0, k)] * b[max(0, k):len(b) - max(0, -k)]) for k in range(-L, L + 1)])
    i = int(np.argmax(c))
    off = 0.0
    if 0 < i < len(c) - 1:
        den = c[i - 1] - 2 * c[i] + c[i + 1]
        off = 0.5 * (c[i - 1] - c[i + 1]) / den if den != 0 else 0.0
    return (i - L + off) / fs


def shift(x, dt, fs):
    """x(t + dt) by linear interpolation, edges held."""
    t = np.arange(len(x)) / fs
    return np.stack([np.interp(t + dt, t, x[:, j]) for j in range(x.shape[1])], 1)


def main():
    root = sys.argv[1]
    out = []
    for f in sorted(glob.glob(os.path.join(root, "**", "pp*", "imu", "imu_*.mat"), recursive=True)):
        pp = re.search(r"(pp\d+)", f).group(1)
        task = os.path.basename(f)[4:-4]
        fo = f.replace(os.sep + "imu" + os.sep + "imu_", os.sep + "optical" + os.sep + "omc_")
        if any(s in task for s in SKIP) or not os.path.exists(fo):
            continue
        try:
            d = sio.loadmat(f, squeeze_me=True, struct_as_record=False)["data"]
            o = sio.loadmat(fo, squeeze_me=True, struct_as_record=False)["data"]
        except Exception as e:  # noqa: BLE001
            print(pp, task, "unreadable:", e)
            continue
        fs = float(d.fs)
        n = d.acc.shape[0]
        if n / fs < 20:
            continue
        pos = np.asarray(o.pos, float)[:, :3, :] / 1000.0
        ratio = round(float(o.fs) / fs)
        if ratio > 1:
            pos = pos[::ratio]
        m = min(n, len(pos))
        loc = [str(s) for s in np.atleast_1d(d.imu_location)]
        mloc = [str(s) for s in np.atleast_1d(o.marker_location)]
        for side in ("left", "right"):
            for seg, tag in SEGS.items():
                name = f"{side}_{seg}"
                mk = [f"{side[0]}_{tag}{k}" for k in range(1, 5)]
                if name not in loc or not all(x in mloc for x in mk):
                    continue
                P = np.stack([pos[:m, :, mloc.index(x)] for x in mk], 1)
                if np.isnan(P).any(axis=2).mean(0).max() > 0.1:
                    continue
                P = np.stack([fill(P[:, j, :]) for j in range(4)], 1)
                rec = dict(participant=pp, task=task, group=group_of(task), side=side, segment=seg,
                           fs=fs, seconds=float(m / fs))
                try:
                    Fc, wc = cluster_signals(P, fs)
                    fi = fill(d.acc[:m, :, loc.index(name)] * G)
                    wi = fill(np.radians(d.gyro[:m, :, loc.index(name)]))
                    if np.isnan(fi).any() or np.isnan(Fc).any():
                        continue
                    lag = best_lag(np.linalg.norm(wc, axis=1), np.linalg.norm(wi, axis=1), fs)
                    rec["imu_lag_ms"] = 1000 * lag
                    if SYNC:
                        fi, wi = shift(fi, lag, fs), shift(wi, lag, fs)
                    mov = np.linalg.norm(wc, axis=1) > 0.3
                    if mov.sum() < 100:
                        continue
                    Rt, _ = kabsch(wi[mov], wc[mov])
                    resid = np.linalg.norm(wi[mov] @ Rt.T - wc[mov], axis=1) / np.linalg.norm(wc[mov], axis=1)
                    rec["gyro_match"] = float(np.median(resid))
                    rec.update(slow_test(Fc, wc, fi @ Rt.T, wi @ Rt.T, fs))
                except Exception as e:  # noqa: BLE001
                    rec["error"] = str(e)
                out.append(rec)
                print(f"{pp} {task:20s} {side:5s} {seg:5s} slope {rec.get('slope_slow', np.nan):5.2f} "
                      f"corr {rec.get('corr_slow', np.nan):5.2f} L/T {rec.get('lever_to_tilt', np.nan):5.1f} "
                      f"lag {rec.get('imu_lag_ms', np.nan):5.1f} ms tilt {rec.get('tilt_gyro_deg', np.nan):4.2f} match {rec.get('gyro_match', np.nan):4.2f} lever "
                      f"{np.round(rec.get('lever_mm_slow', [np.nan] * 3)).astype(int)}", flush=True)
        with open(OUT, "w") as fp:
            json.dump(out, fp, indent=1)


if __name__ == "__main__":
    main()
