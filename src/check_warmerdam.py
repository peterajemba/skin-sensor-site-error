"""Check 6: the slow regime on people (Warmerdam et al., Data 2022, figshare
doi 10.6084/m9.figshare.20238006, CC BY-NC-SA; 21 healthy adults, public part).

Each person wears Noraxon IMUs (200 Hz, some 100 Hz) on, among others, each
shank (mid-shank) and each ankle (distal shank, little soft tissue). The two
sit on the same bone, so their accelerometer difference in the slow band
(0.2-1 Hz) should be gravity leakage through their relative rotation, plus a
lever arm. Test A of Checks 4 and 5 is run on each shank-ankle pair and each
task of 20 s or more: the tilt between the sensors read from the gyros alone
against the tilt read from the accelerometer difference, with the lever arm
fitted in the band and removed. The model says slope 1.

The shank sensor's axes are aligned with the ankle sensor's by the best
rotation between their gyro readings in the task (the calibration recordings
are nearly still, so they cannot be used for this). Each record also gives
the ratio of the fitted lever-arm term to the gravity-leakage term in the
band: where the lever arm dominates, small sensor errors swamp the test, so
results are reported by that ratio.

Run: python3 -I src/check_warmerdam.py ROOT  (ROOT holds ppNNN/imu/*.mat, at
any depth) -> results/warmerdam_check.json (summaries only).
"""
import glob
import json
import os
import re
import sys

import numpy as np
import scipy.io as sio

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from check_kuo import slow_test  # noqa: E402
from site_error_model import kabsch  # noqa: E402

G = 9.81
OUT = os.path.join(os.path.dirname(HERE), "results", "warmerdam_check.json")
SKIP = ("calibration", "balance")
GROUP = {"walking": ("splitbelt", "walk_", "gait", "slalom", "obstacle", "backwards", "sideways"),
         "daily living": ("home",),
         "other": ("choreo", "chairrise", "tug", "updrs", "reaction", "stroop")}


def group_of(task):
    for g, keys in GROUP.items():
        if any(task.startswith(k) or k in task for k in keys):
            return g
    return "other"


def fill(x):
    x = x.copy()
    for j in range(x.shape[1]):
        m = np.isnan(x[:, j])
        if m.any() and (~m).sum() > 2:
            x[m, j] = np.interp(np.flatnonzero(m), np.flatnonzero(~m), x[~m, j])
    return x


def main():
    root = sys.argv[1]
    out = []
    files = sorted(glob.glob(os.path.join(root, "**", "pp*", "imu", "imu_*.mat"), recursive=True))
    seen = set()
    for f in files:
        pp = re.search(r"(pp\d+)", f).group(1)
        task = os.path.basename(f)[4:-4]
        if (pp, task) in seen or any(s in task for s in SKIP):
            continue
        seen.add((pp, task))
        try:
            d = sio.loadmat(f, squeeze_me=True, struct_as_record=False)["data"]
        except Exception as e:  # noqa: BLE001
            print(pp, task, "unreadable:", e)
            continue
        fs = float(d.fs)
        if d.acc.shape[0] / fs < 20:
            continue
        loc = [str(s) for s in np.atleast_1d(d.imu_location)]
        for side in ("left", "right"):
            if f"{side}_shank" not in loc or f"{side}_ankle" not in loc:
                continue
            a, s = loc.index(f"{side}_ankle"), loc.index(f"{side}_shank")
            fa, wa = fill(d.acc[:, :, a] * G), fill(np.radians(d.gyro[:, :, a]))
            fsh, wsh = fill(d.acc[:, :, s] * G), fill(np.radians(d.gyro[:, :, s]))
            if np.isnan(fa).any() or np.isnan(fsh).any():
                continue
            rec = dict(participant=pp, task=task, group=group_of(task), side=side, fs=fs,
                       seconds=float(len(fa) / fs))
            try:
                mov = np.linalg.norm(wa, axis=1) > 0.3
                if mov.sum() < 100:
                    continue
                Rt, _ = kabsch(wsh[mov], wa[mov])
                rec.update(slow_test(fa, wa, fsh @ Rt.T, wsh @ Rt.T, fs))
            except Exception as e:  # noqa: BLE001
                rec["error"] = str(e)
            out.append(rec)
            print(f"{pp} {task:22s} {side:5s} slope {rec.get('slope_slow', np.nan):5.2f} corr "
                  f"{rec.get('corr_slow', np.nan):5.2f} L/T {rec.get('lever_to_tilt', np.nan):4.1f} raw {rec.get('slope_slow_raw', np.nan):5.2f} "
                  f"tilt {rec.get('tilt_gyro_deg', np.nan):4.2f} deg lever "
                  f"{np.round(rec.get('lever_mm_slow', [np.nan] * 3)).astype(int)}", flush=True)
        with open(OUT, "w") as fp:
            json.dump(out, fp, indent=1)


if __name__ == "__main__":
    main()
