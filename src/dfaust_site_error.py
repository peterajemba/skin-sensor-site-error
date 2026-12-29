"""Line 3 on real moving skin: predicted inertial sensor error at every site
of a registered 4D body sequence (Dynamic FAUST).

Where to run: next to Paper 4b's code (engineering-research
rebuild/experiments), where the Dynamic FAUST parts and the trunk and limb
labels already are. Copy this file and site_error_model.py there and run

    python3 dfaust_site_error.py --fps 10            # Paper 4b's parts (every 6th frame)
    python3 dfaust_site_error.py --fps 60 PART.zip   # parts re-extracted with --step 1
    python3 dfaust_site_error.py --fps 60 --radius 25 PART.zip   # the 25 mm check

or, anywhere, run the built-in check on a made-up limb with a known answer:

    python3 dfaust_site_error.py --selftest

Licence: Dynamic FAUST is for non-commercial research and may not be shared.
This script writes summaries only (per segment and per site class, no vertex
positions), to results/v2/line3_site_error.json next to Paper 4b's results.
Keep that file private as well.

What it computes, per sequence and segment:
* a segment frame from the segment's own skin: the best rigid fit of all its
  skin points from frame 0 to frame t (Paper 4b's "best rigid" frame). With
  no bone in the data, this frame stands in for the bone, so the errors here
  count only the skin's non-rigid motion over its segment. The rigid part of
  soft tissue artefact, the whole skin envelope turning on the bone, is not
  seen and adds to these numbers in a real person.
* sites spread over the segment (farthest-point sampling); each site is a
  patch of skin within --radius mm (default 40), followed by its best rigid fit in the
  segment frame (patch rotation phi and centroid shift tau);
* the sensor errors of a device bonded to that patch, from the line 3 model
  (site_error_model.predicted_errors_finite): attitude, gyro and
  accelerometer, the accelerometer split into gravity leakage from tilt and
  relative motion; the crossover frequency f* = sqrt(g P / U) / (2 pi).
Positions are low-pass filtered (zero phase, --cutoff Hz) before any
derivative, because registration jitter dominates second differences.
"""
import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from site_error_model import (G, crossover_frequency, kabsch,  # noqa: E402
                              predicted_errors_finite, rot_log, body_rates)

GRAV = np.array([0.0, 0.0, -G])          # Paper 4b's axes: z up, metres here


def lowpass(X, fps, fc):
    if fc is None or fc >= 0.45 * fps:
        return X
    from scipy.signal import butter, filtfilt
    b, a = butter(4, fc / (fps / 2))
    return filtfilt(b, a, X, axis=0)


def farthest_points(P, k, seed=0):
    rng = np.random.default_rng(seed)
    idx = [int(rng.integers(len(P)))]
    d = np.linalg.norm(P - P[idx[0]], axis=1)
    for _ in range(k - 1):
        idx.append(int(np.argmax(d)))
        d = np.minimum(d, np.linalg.norm(P - P[idx[-1]], axis=1))
    return np.array(idx)


def segment_site_errors(V, seg_idx, sites, fps, radius_mm=40.0, cutoff=6.0, min_pts=4):
    """V: (T, N, 3) positions in mm, z up. seg_idx: vertex indices of the
    segment. sites: vertex indices (subset of seg_idx). Returns one dict per
    site with RMS errors, or None where the patch has too few points."""
    dt = 1.0 / fps
    Vm = lowpass(V.astype(float), fps, cutoff) / 1000.0        # metres
    S0 = Vm[0, seg_idx]
    R_seg, t_seg = kabsch(np.broadcast_to(S0, (len(Vm),) + S0.shape), Vm[:, seg_idx])
    # segment pose in the world: x_world = R_seg x0 + t_seg (x0 at frame 0)
    om = body_rates(R_seg, dt)                                   # body frame
    al = np.gradient(om, dt, axis=0)
    out = []
    for s in sites:
        d0 = np.linalg.norm(Vm[0] - Vm[0, s], axis=1) * 1000.0
        patch = np.nonzero(d0 <= radius_mm)[0]
        patch = np.intersect1d(patch, seg_idx)
        if len(patch) < min_pts:
            out.append(None)
            continue
        P0 = Vm[0, patch]
        # patch in the segment frame (frame-0 coordinates)
        Pt = np.einsum("tji,tnj->tni", R_seg, Vm[:, patch] - t_seg[:, None, :])
        R_d, _ = kabsch(np.broadcast_to(P0, Pt.shape), Pt)
        phi = rot_log(R_d)
        c0 = P0.mean(0)
        tau = Pt.mean(1) - c0
        # ideal segment-fixed sensor at c0: world position and specific force
        p_i = np.einsum("tij,j->ti", R_seg, c0) + t_seg
        a_i = np.gradient(np.gradient(p_i, dt, axis=0), dt, axis=0)
        F_b = np.einsum("tji,tj->ti", R_seg, a_i - GRAV)
        e_g, e_f, tilt, mot = predicted_errors_finite(phi, tau, om, al, F_b, dt, np.eye(3))
        k = slice(2, len(Vm) - 2)

        def rms(x):
            return float(np.sqrt(np.mean(np.sum(x[k] ** 2, -1))))
        U = rms(tau)
        P = rms(phi)
        out.append(dict(n_patch=int(len(patch)), att_deg=float(np.degrees(P)),
                        gyro=rms(e_g), accel=rms(e_f), accel_tilt=rms(tilt),
                        accel_motion=rms(mot), disp_mm=1000 * U,
                        f_star_hz=float(crossover_frequency(max(U, 1e-9), max(P, 1e-12)))))
    return out


def summarize(rows):
    from scipy.stats import spearmanr
    ok = [r for r in rows if r is not None]
    if not ok:
        return None
    keys = ("att_deg", "gyro", "accel", "accel_tilt", "accel_motion", "disp_mm", "f_star_hz")
    s = {k: dict(median=float(np.median([r[k] for r in ok])),
                 p90=float(np.percentile([r[k] for r in ok], 90))) for k in keys}
    if len(ok) >= 5:
        s["spearman_disp_vs_att"] = float(spearmanr([r["disp_mm"] for r in ok], [r["att_deg"] for r in ok])[0])
        s["spearman_disp_vs_accel"] = float(spearmanr([r["disp_mm"] for r in ok], [r["accel"] for r in ok])[0])
    s["sites"] = len(ok)
    return s


def selftest():
    """Made-up limb with a known answer: the skin of a cylinder slides and
    bulges over a rigid core that swings; compare the script's site errors
    with the errors of the same patches computed from the known field."""
    import check_known_answer as C
    th_h, th_k, ab, p_h, xw = C.kinematics()
    R_B = C.bone_pose(th_h, ab)
    zz, pp = np.meshgrid(np.linspace(0.02, 0.40, 39), np.arange(36) * 2 * np.pi / 36)
    zz, pp = zz.ravel(), pp.ravel()
    P0 = C.rest_point(zz, pp)
    U = C.field(zz, pp, th_h, th_k, xw)
    X = np.einsum("tij,tnj->tni", R_B, P0[None] + U) + p_h[:, None, :]
    V = X * 1000.0
    # the segment frame here is the best rigid fit of all the skin, as in the
    # real-data run, so it is not exactly the bone; compare with the same
    # quantity computed without filtering at full rate
    seg = np.arange(len(zz))
    sites = farthest_points(P0, 12)
    # 25 mm patches here, as in results/dfaust_script_selftest.json (this limb's
    # skin points are dense enough for small patches)
    rows_full = segment_site_errors(V, seg, sites, fps=1000.0, radius_mm=25.0, cutoff=None)
    V100 = V[::10]
    rows_100 = segment_site_errors(V100, seg, sites, fps=100.0, radius_mm=25.0, cutoff=None)
    rows_10 = segment_site_errors(V[::100], seg, sites, fps=10.0, radius_mm=25.0, cutoff=None)
    res = []
    for a, b, c in zip(rows_full, rows_100, rows_10):
        if a and b and c:
            res.append((a["att_deg"], b["att_deg"], c["att_deg"], a["accel"], b["accel"], c["accel"],
                        a["accel_tilt"], c["accel_tilt"]))
    res = np.array(res)
    print("site attitude error (deg) at 1000 / 100 / 10 fps, accel error (m/s2) at 1000 / 100 / 10 fps, tilt part 1000 / 10 fps")
    for r in res:
        print("  " + "  ".join(f"{x:7.3f}" for x in r))
    att_rel = np.median(np.abs(res[:, 2] - res[:, 0]) / res[:, 0])
    tilt_rel = np.median(np.abs(res[:, 7] - res[:, 6]) / res[:, 6])
    print(f"median relative change at 10 fps: attitude {att_rel:.3f}, tilt part of accel {tilt_rel:.3f}")
    return dict(att_rel_10fps=float(att_rel), tilt_rel_10fps=float(tilt_rel),
                accel_ratio_10fps=float(np.median(res[:, 5] / res[:, 3])))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("parts", nargs="*")
    ap.add_argument("--fps", type=float, default=10.0)
    ap.add_argument("--radius", type=float, default=40.0,
                    help="patch radius, mm (default 40: the mesh's edges are 15-19 mm, so at 25 mm most trunk and thigh patches hold under 4 points and are dropped)")
    ap.add_argument("--cutoff", type=float, default=None, help="low-pass before derivatives, Hz (default fps/5)")
    ap.add_argument("--sites", type=int, default=24, help="sites per segment")
    ap.add_argument("--out", default=None, help="output JSON (default results/v2/line3_site_error[_<fps>fps].json)")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        r = selftest()
        out = os.path.join(os.path.dirname(HERE), "results", "dfaust_script_selftest.json")
        os.makedirs(os.path.dirname(out), exist_ok=True)
        with open(out, "w") as fp:
            json.dump(r, fp, indent=1)
        return
    # Paper 4b's loaders and labels (engineering-research rebuild/experiments)
    import dfaust_skin as D
    import dfaust_limbs as DL
    parts = args.parts or D.find_parts()
    trunk = np.load(D.TRUNK_LABEL)
    L = dict(np.load(DL.LIMB_LABEL))
    segs = {"trunk": np.nonzero(trunk)[0]}
    segs.update({k: np.nonzero(v)[0] for k, v in L.items() if not k.endswith("fraction")})
    cutoff = args.cutoff if args.cutoff is not None else args.fps / 5.0
    results = []
    for name, V, F in D.sequences(parts):
        rec = dict(sequence=name, frames=int(len(V)), fps=args.fps, cutoff_hz=cutoff, segments={})
        for sg, idx in segs.items():
            sites = idx[farthest_points(V[0, idx], min(args.sites, len(idx)))]
            rows = segment_site_errors(V, idx, sites, args.fps, args.radius, cutoff)
            rec["segments"][sg] = summarize(rows)
        results.append(rec)
        tr = rec["segments"]["trunk"]
        if tr is None:   # no trunk site had enough patch points in this sequence
            print(f"{name:32s} trunk: no usable site")
        else:
            print(f"{name:32s} trunk att {tr['att_deg']['median']:.1f} deg, accel {tr['accel']['median']:.2f} m/s2 "
                  f"(tilt {tr['accel_tilt']['median']:.2f}), f* {tr['f_star_hz']['median']:.1f} Hz")
    tag = "" if args.fps == 10 else f"_{int(args.fps)}fps"
    out = args.out or os.path.join(D.ROOT, "results", "v2", f"line3_site_error{tag}.json")
    with open(out, "w") as fp:
        json.dump(results, fp, indent=1)
    print("written", out, "(summaries only; keep private under the Dynamic FAUST licence)")


if __name__ == "__main__":
    main()
