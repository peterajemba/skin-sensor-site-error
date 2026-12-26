"""Check 4: the model on real sensors (DIODEM, Bachhuber et al., Sci. Data 2025,
CC BY 4.0, data doi 10.7910/DVN/SGJLZA / 10.5281/zenodo.15511880).

Each segment of two 3D-printed kinematic chains carries two inertial sensors:
one on a rigid holder and one on foam ("nonrigid"), 40 Hz, both expressed in
the segment's body frame. The foam lets the second sensor turn and shift over
its segment, as skin lets a worn sensor move over its bone.

Test (the model's central claim): the accelerometer difference between the
foam and rigid sensors is gravity leakage through the foam sensor's tilt,
F x phi, plus relative motion. phi is found from the GYROS ONLY (integrating
the relative rate), so it is independent of the accelerometers it predicts.

Per motion file and segment:
 1. constant alignment of the foam sensor to the rigid one: best rotation of
    foam gyro onto rigid gyro (Kabsch) over moving samples;
 2. relative rotation phi from the gyros only (small-angle integration of
    the relative rate, still-period bias removed, 3 s leak against drift);
 3. Test A, slow band 0.2-1 Hz: phi from the gyros against the tilt implied
    by reading the accelerometer difference as gravity leakage
    (phi_perp = -F x d / |F|^2); the model says slope 1;
 4. Test B: d = F x phi + [alpha]x r + [w]x^2 r + residual, r the unknown
    offset between the two sensors (least squares); variance explained
    overall and below 1 Hz; crossover from amplitudes,
    f* = sqrt(g P / U) / 2 pi, U from the residual double-integrated in
    0.5-15 Hz, compared with the frequency where the tilt and residual
    spectra cross.

Run: python3 -I src/check_diodem.py DATASET_DIR -> results/diodem_check.json
DATASET_DIR is the folder holding arm/ and gait/ (downloaded, not stored here).
"""
import glob
import json
import os
import sys

import numpy as np
from scipy.signal import butter, filtfilt, welch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from site_error_model import kabsch, rot_log, rotvec_to_matrix  # noqa: E402

FS = 40.0
G = 9.81
OUT = os.path.join(os.path.dirname(HERE), "results", "diodem_check.json")


def read(path):
    with open(path) as fp:
        lines = [next(fp) for _ in range(3)]
    cols = lines[2].strip().split(",")
    X = np.loadtxt(path, delimiter=",", skiprows=3)
    return cols, X


def seg_cols(cols, X, s):
    idx = {c: i for i, c in enumerate(cols)}
    a = X[:, [idx[f"seg{s}_acc_{k}"] for k in "xyz"]]
    w = X[:, [idx[f"seg{s}_gyr_{k}"] for k in "xyz"]]
    return a, w


def hp(x, fc=0.2):
    b, a = butter(2, fc / (FS / 2), "high")
    return filtfilt(b, a, x, axis=0)


def lp(x, fc):
    b, a = butter(4, fc / (FS / 2))
    return filtfilt(b, a, x, axis=0)


def bp(x, lo, hi):
    b, a = butter(2, [lo / (FS / 2), hi / (FS / 2)], "band")
    return filtfilt(b, a, x, axis=0)


def r2(y, yhat):
    return float(1 - np.sum((y - yhat) ** 2) / np.sum((y - y.mean(0)) ** 2))


def one(fr, wr, fn, wn, lo_band=(0.2, 1.0), leak_s=3.0):
    T = len(fr)
    dt = 1 / FS
    mov = np.linalg.norm(wr, axis=1) > 0.3
    if mov.sum() < 80:
        return None
    Rc, _ = kabsch(wn[mov], wr[mov])           # maps foam axes onto rigid axes
    wn, fn = wn @ Rc.T, fn @ Rc.T
    still = np.linalg.norm(wr, axis=1) < 0.05
    bias = np.median((wn - wr)[still], axis=0) if still.sum() > 20 else np.zeros(3)
    # relative rotation from the GYROS ONLY, small-angle form of
    # w_n = R_d^T w_r + w_d:  phi_dot = (w_n - bias) - w_r - w_r x phi,
    # with a slow leak (time constant leak_s) against drift
    phi = np.zeros((T, 3))
    for k in range(1, T):
        dphi = (wn[k] - bias) - wr[k] - np.cross(wr[k], phi[k - 1])
        phi[k] = phi[k - 1] + dt * dphi - dt / leak_s * phi[k - 1]
    d = fn - fr
    F = fr
    Fu = F / np.linalg.norm(F, axis=1, keepdims=True)
    al = np.gradient(wr, dt, axis=0)
    k = slice(int(2 * FS), T - int(2 * FS))         # drop filter and leak edges

    def perp(x):
        return x - np.sum(x * Fu, 1, keepdims=True) * Fu

    def rms(x):
        return float(np.sqrt(np.mean(np.sum(x ** 2, 1))))
    # Test A: in the slow band, the tilt the gyros see vs the tilt implied
    # by the accelerometer difference read as gravity leakage (d = F x phi
    # gives phi_perp = -F x d / |F|^2)
    phi_acc = -np.cross(F, d) / np.sum(F ** 2, 1, keepdims=True)
    pg = perp(bp(phi, *lo_band))[k]
    pa = perp(bp(phi_acc, *lo_band))[k]
    corr = float(np.sum(pg * pa) / np.sqrt(np.sum(pg ** 2) * np.sum(pa ** 2)))
    slope = float(np.sum(pg * pa) / np.sum(pg ** 2))
    # Test B: decomposition of the accelerometer difference over all bands
    tilt = np.cross(F, hp(phi, 0.1))
    dh = hp(d, 0.1)
    M = np.zeros((T, 3, 3))
    for j in range(3):
        e = np.zeros(3)
        e[j] = 1
        M[:, :, j] = np.cross(al, e) + np.cross(wr, np.cross(wr, e))
    M = hp(M.reshape(T, 9), 0.1).reshape(T, 3, 3)
    # nuisance terms fitted by least squares: the offset r between the two
    # sensors (lever arm) and a 3x3 accelerometer calibration mismatch C
    # (d_cal = C F), which is a sensor error the paper leaves out
    Fh = hp(F, 0.1)
    Cr = np.zeros((T, 3, 9))
    for i in range(3):
        Cr[:, i, 3 * i:3 * i + 3] = Fh
    A = np.concatenate([M, Cr], axis=2)[k].reshape(-1, 12)
    coef, *_ = np.linalg.lstsq(A, (dh - tilt)[k].reshape(-1), rcond=None)
    r, Cm = coef[:3], coef[3:]
    lever = np.einsum("tij,j->ti", M, r)
    cal = np.einsum("tij,j->ti", Cr, Cm)
    resid = dh - tilt - lever - cal
    P = float(np.sqrt(np.mean(np.sum(perp(hp(phi, 0.1))[k] ** 2, 1))))
    rb = bp(resid, 0.5, 15.0)
    X = np.fft.rfft(rb, axis=0)
    f = np.fft.rfftfreq(T, dt)
    Xd = np.where(f[:, None] > 0.5, X / -(2 * np.pi * np.maximum(f, 1e-9))[:, None] ** 2, 0)
    disp = np.fft.irfft(Xd, n=T, axis=0)
    U = float(np.sqrt(np.mean(np.sum(disp[k] ** 2, 1))))
    f_star = float(np.sqrt(G * P / U) / (2 * np.pi)) if U > 0 else float("nan")
    fw, Pt = welch(tilt[k], fs=FS, nperseg=min(256, (T - 4 * int(FS)) // 4), axis=0)
    _, Pr = welch(resid[k], fs=FS, nperseg=min(256, (T - 4 * int(FS)) // 4), axis=0)
    Pt, Pr = np.convolve(Pt.sum(1), np.ones(3) / 3, "same"), np.convolve(Pr.sum(1), np.ones(3) / 3, "same")
    band = (fw > 0.3) & (fw < 15)
    idx = np.nonzero(band & (Pt < Pr))[0]
    cross = float(fw[idx[0]]) if len(idx) else float("nan")
    lo1 = lambda x: lp(x, 1.0)[k]                  # noqa: E731
    return dict(phi_gyro_deg=float(np.degrees(np.sqrt(np.mean(np.sum(pg ** 2, 1))))),
                phi_acc_deg=float(np.degrees(np.sqrt(np.mean(np.sum(pa ** 2, 1))))),
                corr_slow=corr, slope_slow=slope,
                phi_deg=float(np.degrees(P)), offset_mm=(1000 * r).tolist(),
                diff_rms=rms(dh[k]), tilt_rms=rms(tilt[k]), lever_rms=rms(lever[k]), resid_rms=rms(resid[k]),
                cal_rms=rms(cal[k]),
                r2_model_all=r2(dh[k], (tilt + lever + cal)[k]),
                r2_tilt_below_1hz=r2(lo1(dh - cal), lo1(tilt)),
                r2_band_tilt=r2(bp(dh - cal - lever, *lo_band)[k], bp(tilt, *lo_band)[k]),
                disp_mm=1000 * U, f_star_amp=f_star, f_star_psd=cross,
                w_rms=rms(wr[k]), seconds=T / FS)


def main():
    root = sys.argv[1]
    rows = []
    for path in sorted(glob.glob(os.path.join(root, "*", "exp*", "motion*", "*_imu_rigid.csv"))):
        exp = path.split(os.sep)[-3]
        motion = path.split(os.sep)[-2]
        cr, Xr = read(path)
        cn, Xn = read(path.replace("_imu_rigid.csv", "_imu_nonrigid.csv"))
        n = min(len(Xr), len(Xn))
        for s in range(1, 6):
            if exp == "exp01" and s == 3:
                continue        # foam sensor loosened and turned 90 deg (dataset paper)
            fr, wr = seg_cols(cr, Xr[:n], s)
            fn, wn = seg_cols(cn, Xn[:n], s)
            if n < 8 * FS:
                continue
            try:
                res = one(fr, wr, fn, wn)
            except Exception as e:  # noqa: BLE001
                print(exp, motion, s, "failed", e)
                continue
            if res is None:
                continue
            res.update(chain=path.split(os.sep)[-4], exp=exp, motion=motion, seg=s)
            rows.append(res)
            print(f"{exp} {motion:28s} s{s} tilt gyro/acc {res['phi_gyro_deg']:5.2f}/{res['phi_acc_deg']:5.2f} deg "
                  f"corr {res['corr_slow']:5.2f} slope {res['slope_slow']:5.2f} | R2 model {res['r2_model_all']:5.2f} "
                  f"<1Hz {res['r2_tilt_below_1hz']:5.2f} | f* {res['f_star_amp']:4.1f}/{res['f_star_psd']:4.1f}")
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w") as fp:
        json.dump(rows, fp, indent=1)


if __name__ == "__main__":
    main()
