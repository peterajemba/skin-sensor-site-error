"""Check 5: the model on people (Rong and Kuo, Borealis 2024, doi
10.5683/SP3/ZMMSTD, CC BY-NC-SA 4.0; non-commercial research use).

Ten participants; three inertial sensors on one leg at 1 kHz: IMU1 over the
ankle (the reference, little soft tissue), IMU2 on the front of the shank over
the tibia, IMU3 on the back of the shank over the calf. In five trials the
front and rear sensors carried added masses (0, 8, 16, 24, 32 g); in each
trial the participant lifted the leg and dropped the heel onto a force plate
about 20 times, and shifted the foot back and forth at the start and end.

Two tests, front and rear sensor each against the ankle sensor:

A. Slow band (0.2-1 Hz), whole trial: tilt over the segment from the gyros
   alone (small-angle relative rate, still-period bias, 3 s leak) against the
   tilt implied by reading the accelerometer difference as gravity leakage.
   The model says slope 1. A lever arm is fitted in the band and removed
   first. Result: this test has no power on these trials (about 1.5 deg of
   slow tilt; fitted lever arms in metres), so only test B is reported.

B. Impacts (0.05 s before to 0.5 s after each ankle peak over 20 m/s^2):
   accelerometer difference split into gravity leakage F x phi (phi from the
   gyros, integrated over the window), a lever arm (fitted once per trial) and
   relative motion (the rest). Reported: RMS of each, the motion's dominant
   frequency, its displacement amplitude U (double integration, 5-100 Hz),
   the tilt amplitude P, and f* = sqrt(g P / U) / 2 pi. The model says the
   error after impacts is relative motion, far above f*.

Run: python3 -I src/check_kuo.py ROOT  (ROOT holds "Participant p#" folders, at any one
level down; p9 ships processed_clean_IMU.mat, which is used in its place)
-> results/kuo_check.json (summaries only)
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
from site_error_model import kabsch  # noqa: E402

G = 9.81
OUT = os.path.join(os.path.dirname(HERE), "results", "kuo_check.json")


def trial_map(pdir, p):
    """trial number -> (data field, front grams, rear grams) from the
    participant's own processing script."""
    src = open(glob.glob(os.path.join(pdir, f"plot_gain{p}_rot.m"))[0], errors="ignore").read()
    masses = {}
    for m in re.finditer(r"Trial\s*(\d)\s*-\s*Front\s*(\d+)\s*g,\s*Rear\s*(\d+)\s*g", src, re.I):
        masses[int(m.group(1))] = (int(m.group(2)), int(m.group(3)))
    files = {}
    for m in re.finditer(r"Rotation\(\s*lk(\d)_1\s*,\s*processed_data\.(\w+)", src):
        files[int(m.group(1))] = m.group(2)
    return {t: (files[t], *masses[t]) for t in files if t in masses}


def bp_sos(lo, hi, fs, order=2):
    return butter(order, [lo / (fs / 2), hi / (fs / 2)], "band", output="sos")


def leaky_phi(wn, wr, fs, bias, leak_s=3.0):
    phi = np.zeros_like(wr)
    dt = 1 / fs
    for k in range(1, len(wr)):
        dphi = (wn[k] - bias) - wr[k] - np.cross(wr[k], phi[k - 1])
        phi[k] = phi[k - 1] + dt * dphi - dt / leak_s * phi[k - 1]
    return phi


def slow_test(fa, wa, fs_, ws_, fs):
    """Test A at 100 Hz, 0.2-1 Hz, with the lever arm removed.

    The sensors sit on the shank some way from the ankle reference, so the
    slow-band acceleration difference carries a lever-arm part
    (alpha x r + omega x (omega x r)) as well as gravity leakage F x phi.
    Both are fitted together; the slope is then read from the
    accelerometer-implied tilt of what is left after the lever arm."""
    sos = butter(4, 20 / (fs / 2), output="sos")
    q = int(fs // 100)
    fa, wa, fs_, ws_ = [sosfiltfilt(sos, x, axis=0)[::q] for x in (fa, wa, fs_, ws_)]
    f2 = fs / q
    still = (np.linalg.norm(wa, axis=1) < 0.05) & (np.linalg.norm(ws_, axis=1) < 0.05)
    bias = np.median((ws_ - wa)[still], axis=0) if still.sum() > 50 else np.zeros(3)
    phi = leaky_phi(ws_, wa, f2, bias)
    d = fs_ - fa
    F = fa
    al = np.gradient(wa, 1 / f2, axis=0)
    Fu = F / np.linalg.norm(F, axis=1, keepdims=True)
    perp = lambda x: x - np.sum(x * Fu, 1, keepdims=True) * Fu  # noqa: E731
    sos2 = bp_sos(0.2, 1.0, f2)
    bp = lambda x: sosfiltfilt(sos2, x, axis=0)  # noqa: E731
    k = slice(int(5 * f2), len(F) - int(5 * f2))
    # lever-arm design: column j is alpha x e_j + omega x (omega x e_j)
    cols = []
    for j in range(3):
        e = np.zeros(3); e[j] = 1.0
        cols.append(np.cross(al, e) + np.cross(wa, np.cross(wa, e)))
    X = np.stack([bp(np.cross(F, phi))[k]] + [bp(c)[k] for c in cols], axis=-1)  # (n,3,4)
    y = bp(d)[k]
    coef, *_ = np.linalg.lstsq(X.reshape(-1, 4), y.reshape(-1), rcond=None)
    r = coef[1:]
    lev = sum(r[j] * cols[j] for j in range(3))
    out = {}
    for tag, dd in (("raw", d), ("lever_removed", d - lev)):
        pa = -np.cross(F, dd) / np.sum(F ** 2, 1, keepdims=True)
        pg, pa_ = perp(bp(phi))[k], perp(bp(pa))[k]
        out[tag] = dict(corr=float(np.sum(pg * pa_) / np.sqrt(np.sum(pg ** 2) * np.sum(pa_ ** 2))),
                        slope=float(np.sum(pg * pa_) / np.sum(pg ** 2)))
    rmsv = lambda x: float(np.sqrt(np.mean(np.sum(x ** 2, 1))))  # noqa: E731
    lever_to_tilt = rmsv(bp(lev)[k]) / max(rmsv(bp(np.cross(F, phi))[k]), 1e-12)  # model leakage, slope 1
    return dict(lever_to_tilt=lever_to_tilt, corr_slow=out["lever_removed"]["corr"], slope_slow=out["lever_removed"]["slope"],
                corr_slow_raw=out["raw"]["corr"], slope_slow_raw=out["raw"]["slope"],
                slope_joint=float(coef[0]), lever_mm_slow=[float(1000 * x) for x in r],
                tilt_gyro_deg=float(np.degrees(np.sqrt(np.mean(np.sum(perp(bp(phi))[k] ** 2, 1)))))) 


def impact_test(fa, wa, fs_, ws_, fs, peaks, pre=0.05, post=0.5):
    n0, n1 = int(pre * fs), int(post * fs)
    wins = [(p - n0, p + n1) for p in peaks if p - n0 - 200 > 0 and p + n1 < len(fa)]
    if len(wins) < 5:
        return None
    dt = 1 / fs
    rows = []
    D, M, T, PH = [], [], [], []
    for a, b in wins:
        # gyro tilt over the window, from zero at its start (bias from the
        # 0.2 s before the window)
        bias = np.median((ws_ - wa)[a - 200:a], axis=0)
        phi = np.zeros((b - a, 3))
        for k in range(1, b - a):
            j = a + k
            phi[k] = phi[k - 1] + dt * ((ws_[j] - bias) - wa[j] - np.cross(wa[j], phi[k - 1]))
        F = fa[a:b]
        d = fs_[a:b] - fa[a:b]
        d = d - d[:n0 // 2].mean(0)          # remove pre-impact static offset
        al = np.gradient(wa[a:b], dt, axis=0)
        Mw = np.zeros((b - a, 3, 3))
        for j in range(3):
            e = np.zeros(3)
            e[j] = 1
            Mw[:, :, j] = np.cross(al, e) + np.cross(wa[a:b], np.cross(wa[a:b], e))
        D.append(d), M.append(Mw), T.append(np.cross(F, phi)), PH.append(phi)
    D, M, T = np.array(D), np.array(M), np.array(T)
    r, *_ = np.linalg.lstsq(M.reshape(-1, 3), (D - T).reshape(-1), rcond=None)
    L = np.einsum("wtij,j->wti", M, r)
    R = D - T - L
    sos = bp_sos(5, 100, fs, order=2)
    U, P, fpk = [], [], []
    for w in range(len(D)):
        rb = sosfiltfilt(sos, R[w], axis=0)
        X = np.fft.rfft(rb, n=4 * len(rb), axis=0)
        f = np.fft.rfftfreq(4 * len(rb), dt)
        amp = np.sqrt(np.sum(np.abs(X) ** 2, 1))
        band = (f > 5) & (f < 100)
        fpk.append(float(f[band][np.argmax(amp[band])]))
        Xd = np.where(band[:, None], X / -(2 * np.pi * np.maximum(f, 1e-9))[:, None] ** 2, 0)
        disp = np.fft.irfft(Xd, n=4 * len(rb), axis=0)[:len(rb)]
        U.append(np.sqrt(np.mean(np.sum(disp[n0:] ** 2, 1))))
        P.append(np.sqrt(np.mean(np.sum(PH[w][n0:] ** 2, 1))))
    rms = lambda x: float(np.sqrt(np.mean(np.sum(x[:, n0:] ** 2, -1))))  # noqa: E731
    Um, Pm = float(np.median(U)), float(np.median(P))
    return dict(impacts=len(D), err_rms=rms(D), tilt_rms=rms(T), lever_rms=rms(L), motion_rms=rms(R),
                tilt_share=float(rms(T) ** 2 / rms(D) ** 2), motion_share=float(rms(R) ** 2 / rms(D) ** 2),
                f_peak_hz=float(np.median(fpk)), disp_mm=1000 * Um, tilt_deg=float(np.degrees(Pm)),
                f_star_hz=float(np.sqrt(G * Pm / Um) / (2 * np.pi)), offset_mm=(1000 * r).tolist())


def main():
    root = sys.argv[1]
    out = []
    for pdir in sorted(glob.glob(os.path.join(root, "*", "Participant p*")) + glob.glob(os.path.join(root, "Participant p*"))):
        p = int(re.search(r"p(\d+)$", pdir).group(1))
        try:
            tm = trial_map(pdir, p)
            mat = os.path.join(pdir, "processed_IMU.mat")
            if not os.path.exists(mat):  # p9 ships it as processed_clean_IMU.mat
                mat = os.path.join(pdir, "processed_clean_IMU.mat")
            data = sio.loadmat(mat, squeeze_me=True,
                               struct_as_record=False)["processed_data"]
        except Exception as e:  # noqa: BLE001
            print("p", p, "skipped:", e)
            continue
        for t, (field, gf, gr) in sorted(tm.items()):
            S = getattr(data, field)
            I1, I2, I3 = (np.asarray(getattr(S, k), float) for k in ("IMU1", "IMU2", "IMU3"))
            n = min(len(I1), len(I2), len(I3))
            fs = 1000.0
            fa, wa = I1[:n, 1:4], np.radians(I1[:n, 4:7])
            # impacts: ankle vertical-ish acceleration magnitude peaks
            amag = np.linalg.norm(fa, axis=1)
            from scipy.signal import find_peaks
            peaks, _ = find_peaks(amag, height=20 + G, distance=int(3 * fs))
            for site, grams, I in (("front", gf, I2), ("rear", gr, I3)):
                fs_, ws_ = I[:n, 1:4], np.radians(I[:n, 4:7])
                mov = np.linalg.norm(wa, axis=1) > 0.3
                Rc, _ = kabsch(ws_[mov], wa[mov])
                fs2, ws2 = fs_ @ Rc.T, ws_ @ Rc.T
                rec = dict(participant=p, trial=t, site=site, added_g=grams,
                           align_deg=float(np.degrees(np.arccos(np.clip((np.trace(Rc) - 1) / 2, -1, 1)))))
                try:
                    rec.update(slow_test(fa, wa, fs2, ws2, fs))
                    imp = impact_test(fa, wa, fs2, ws2, fs, peaks)
                    if imp:
                        rec.update(imp)
                except Exception as e:  # noqa: BLE001
                    rec["error"] = str(e)
                out.append(rec)
                print(f"p{p} t{t} {site:5s} {grams:2d} g | slow slope {rec.get('slope_slow', np.nan):5.2f} "
                      f"corr {rec.get('corr_slow', np.nan):5.2f} raw {rec.get('slope_slow_raw', np.nan):5.2f} r {np.round(rec.get('lever_mm_slow', [np.nan]*3)).astype(int)} | impacts {rec.get('impacts', 0):2d} err "
                      f"{rec.get('err_rms', np.nan):5.2f} tilt {rec.get('tilt_share', np.nan):5.3f} motion "
                      f"{rec.get('motion_share', np.nan):5.2f} fpk {rec.get('f_peak_hz', np.nan):5.1f} "
                      f"U {rec.get('disp_mm', np.nan):5.2f} mm P {rec.get('tilt_deg', np.nan):5.2f} "
                      f"f* {rec.get('f_star_hz', np.nan):4.1f}")
        with open(OUT, "w") as fp:
            json.dump(out, fp, indent=1)


if __name__ == "__main__":
    main()
