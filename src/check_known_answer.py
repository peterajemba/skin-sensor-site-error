"""Known-answer check of the first-order site error model.

A thigh-like segment (rigid bone, cylinder of skin, radius 70 mm, length
420 mm) swings at the hip and bounces with heel-strike impacts. Skin moves
relative to the bone by a made-up but plausible field:
  * slide along the limb driven by hip and knee angles, decaying away from
    each joint (as in joint-driven soft tissue artefact models, Bonci et al.
    2014), stronger on the front;
  * a slow spin of the skin envelope about the limb axis with hip flexion
    (the "rigid component" of soft tissue artefact);
  * a wobbling-mass bulge over the muscle belly, a damped 12 Hz oscillator
    driven by the impacts.
At 56 sites a 30 mm sensor patch is followed exactly (best rigid fit of the
patch's skin points, then exact gyro and accelerometer readings from the
patch pose) and compared with an ideal bone-fixed sensor. The model's
predictions use only the field's value and surface gradients at the site.

This tests the algebra of the model under its own assumptions. It says
nothing about how real skin moves.

Run: python3 src/check_known_answer.py  -> results/known_answer.json
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from site_error_model import (G, crossover_frequency, imu_signals, kabsch,  # noqa: E402
                              patch_rotation_finite, patch_rotation_from_gradients,
                              predicted_errors, predicted_errors_finite, rot_log)
FINITE = os.environ.get("FINITE", "1") == "1"

OUT = os.path.join(os.path.dirname(HERE), "results", os.environ.get("OUT_NAME", "known_answer.json"))
FS, DUR = 1000.0, 8.0
DT = 1 / FS
T = np.arange(0, DUR, DT)
L, RAD = 0.42, 0.07          # m
LAM = 0.08                   # decay length of joint-driven slide (m)
PSI_FRONT = 0.0              # front of the limb at psi = 0
SCALE = float(os.environ.get("FIELD_SCALE", "1"))   # validity sweep (whole field)
SLIDE = float(os.environ.get("SLIDE_SCALE", "1"))   # joint-driven slide and spin only
WOBBLE = float(os.environ.get("WOBBLE_SCALE", "1"))  # wobbling-mass part only


def kinematics():
    f0 = 0.9                                  # stride frequency (Hz)
    th_h = 0.35 * np.sin(2 * np.pi * f0 * T) + 0.08 * np.sin(4 * np.pi * f0 * T + 1.0)
    th_k = 0.55 * (1 + np.sin(2 * np.pi * f0 * T - 1.2)) / 2
    ab = 0.06 * np.sin(2 * np.pi * f0 * T + 0.4)
    # heel strikes: short dips of the hip (Gaussian, sigma 8 ms, depth 2 mm)
    z = 0.015 * np.sin(4 * np.pi * f0 * T)
    for tk in np.arange(0.3, DUR, 1 / f0):
        z -= 0.002 * np.exp(-0.5 * ((T - tk) / 0.008) ** 2)
    p_h = np.column_stack([0.0 * T, 0.0 * T, 0.9 + z])
    a_z = np.gradient(np.gradient(z, DT), DT)
    # wobbling mass: x'' + 2 z w x' + w^2 x = -a_z (semi-implicit Euler)
    wn, ze = 2 * np.pi * 12.0, 0.25
    x = np.zeros_like(T)
    v = 0.0
    for i in range(1, len(T)):
        acc = -a_z[i - 1] - 2 * ze * wn * v - wn ** 2 * x[i - 1]
        v += acc * DT
        x[i] = x[i - 1] + v * DT
    return th_h, th_k, ab, p_h, x


def bone_pose(th_h, ab):
    c, s = np.cos(th_h), np.sin(th_h)
    Ry = np.zeros((len(T), 3, 3))
    Ry[:, 0, 0], Ry[:, 0, 2], Ry[:, 1, 1], Ry[:, 2, 0], Ry[:, 2, 2] = c, s, 1, -s, c
    ca, sa = np.cos(ab), np.sin(ab)
    Rx = np.zeros((len(T), 3, 3))
    Rx[:, 0, 0], Rx[:, 1, 1], Rx[:, 1, 2], Rx[:, 2, 1], Rx[:, 2, 2] = 1, ca, -sa, sa, ca
    R_std = np.diag([1.0, -1.0, -1.0])        # limb axis e3 points down at rest
    return Ry @ Rx @ R_std


def frame(z, psi):
    t1 = np.array([0.0, 0.0, 1.0])
    t2 = np.array([np.sin(psi), -np.cos(psi), 0.0])        # t1 x t2 = n
    n = np.array([np.cos(psi), np.sin(psi), 0.0])
    return t1, t2, n


def rest_point(z, psi):
    return np.stack([RAD * np.cos(psi), RAD * np.sin(psi), z + 0 * psi], -1)


def field(z, psi, th_h, th_k, xw):
    """Skin displacement relative to the bone, as 3D vectors in B.
    z, psi: arrays (P,); th_h, th_k, xw: arrays (T,). Returns (T, P, 3)."""
    z, psi = np.atleast_1d(z), np.atleast_1d(psi)
    front = 1 + 0.6 * np.cos(psi - PSI_FRONT)
    u1 = SLIDE * (0.030 * np.exp(-z / LAM)[None] * th_h[:, None]
                  + 0.025 * np.exp(-(L - z) / LAM)[None] * th_k[:, None]) * front[None]
    belly = np.sin(np.pi * z / L)
    u1 = u1 + WOBBLE * 0.4 * belly[None] * xw[:, None]
    u2 = SLIDE * RAD * 0.05 * (1 - z / L)[None] * th_h[:, None]  # envelope spin
    un = WOBBLE * belly[None] * (1 + 0.5 * np.cos(psi - PSI_FRONT))[None] * xw[:, None]
    t1 = np.array([0.0, 0.0, 1.0])
    t2 = np.stack([np.sin(psi), -np.cos(psi), 0 * psi], -1)
    n = np.stack([np.cos(psi), np.sin(psi), 0 * psi], -1)
    return SCALE * (u1[..., None] * t1 + u2[..., None] * t2[None] + un[..., None] * n[None])


def main():
    th_h, th_k, ab, p_h, xw = kinematics()
    R_B = bone_pose(th_h, ab)
    # segment kinematics in B
    from site_error_model import body_rates
    om = body_rates(R_B, DT)
    al = np.gradient(om, DT, axis=0)
    acc_h = np.gradient(np.gradient(p_h, DT, axis=0), DT, axis=0)
    sites = [(z, psi) for z in np.linspace(0.06, 0.36, 7) for psi in np.arange(8) * np.pi / 4]
    a_patch = float(os.environ.get("PATCH_MM", "15")) / 1000
    dz, dl = np.meshgrid(np.linspace(-a_patch, a_patch, 7), np.linspace(-a_patch, a_patch, 7))
    keep = dz ** 2 + dl ** 2 <= a_patch ** 2 + 1e-12
    dz, dl = dz[keep], dl[keep]
    rows = []
    sl = slice(int(0.5 * FS), int((DUR - 0.5) * FS))          # drop edges
    for (z0, psi0) in sites:
        t1, t2, n = frame(z0, psi0)
        R0 = np.column_stack([t1, t2, n])
        zp, pp = z0 + dz, psi0 + dl / RAD
        P0 = rest_point(zp, pp)                                # (N, 3)
        Up = field(zp, pp, th_h, th_k, xw)                     # (T, N, 3)
        Pt = P0[None] + Up
        R_d, _ = kabsch(np.broadcast_to(P0, Pt.shape), Pt)
        cen = Pt.mean(1)
        c0 = P0.mean(0)
        tau = cen - c0
        # exact sensor and ideal sensor in the world
        R_s = R_B @ R_d @ R0
        p_s = p_h + np.einsum("tij,tj->ti", R_B, cen)
        R_i = np.broadcast_to(R_B @ R0, R_s.shape)
        p_i = p_h + np.einsum("tij,j->ti", R_B, c0)
        w_s, f_s = imu_signals(R_s, p_s, DT)
        w_i, f_i = imu_signals(R_i, p_i, DT)
        e_g, e_f = w_s - w_i, f_s - f_i
        phi_exact = rot_log(R_d)
        # model: field value and surface gradients at the site centre only
        h = 1e-4
        Gz = (field(z0 + h, psi0, th_h, th_k, xw) - field(z0 - h, psi0, th_h, th_k, xw))[:, 0] / (2 * h)
        # moving along +t2 decreases psi (t2 = -d(rest point)/d(psi) / R)
        Gp = (field(z0, psi0 - h / RAD, th_h, th_k, xw) - field(z0, psi0 + h / RAD, th_h, th_k, xw))[:, 0] / (2 * h)
        # the patch's own points move with the surface frame, so the derivative
        # of the displaced position includes the rest surface's own turning;
        # G_k is the derivative of the displacement u alone
        phi_m = (patch_rotation_finite if FINITE else patch_rotation_from_gradients)(Gz, Gp, t1, t2, n)
        tau_m = field(z0, psi0, th_h, th_k, xw)[:, 0]
        F_b = np.einsum("tji,tj->ti", R_B, acc_h - np.array([0, 0, -G])) \
            + np.cross(al, c0) + np.cross(om, np.cross(om, c0))
        pg, pf, ptilt, pmot = (predicted_errors_finite if FINITE else predicted_errors)(phi_m, tau_m, om, al, F_b, DT, R0)

        def rms(x):
            return float(np.sqrt(np.mean(np.sum(x[sl] ** 2, -1))))
        # crossover: rms tilt amplitude and rms tangential+normal displacement
        U, P = rms(tau_m), rms(phi_m - (phi_m @ n)[:, None] * n)
        rows.append(dict(z_mm=round(z0 * 1000), psi_deg=round(np.degrees(psi0)),
                         att_exact_deg=float(np.degrees(rms(phi_exact))),
                         att_model_deg=float(np.degrees(rms(phi_m))),
                         gyro_exact=rms(e_g), gyro_model=rms(pg),
                         accel_exact=rms(e_f), accel_model=rms(pf),
                         accel_model_tilt=rms(ptilt), accel_model_motion=rms(pmot),
                         accel_resid=rms(e_f - pf), gyro_resid=rms(e_g - pg),
                         disp_rms_mm=1000 * U, tilt_rms_deg=float(np.degrees(P)),
                         f_star_hz=float(crossover_frequency(U, P))))
        r = rows[-1]
        if os.environ.get("QUIET"):
            continue
        print(f"z={r['z_mm']:3d} psi={r['psi_deg']:3d} att {r['att_exact_deg']:.2f}/{r['att_model_deg']:.2f} deg "
              f"gyro {r['gyro_exact']:.3f}/{r['gyro_model']:.3f} rad/s accel {r['accel_exact']:.3f}/{r['accel_model']:.3f} "
              f"(tilt {r['accel_model_tilt']:.3f}, motion {r['accel_model_motion']:.3f}) m/s2 disp {r['disp_rms_mm']:.1f} mm f* {r['f_star_hz']:.1f} Hz")
    # summaries
    ae = np.array([r["accel_exact"] for r in rows])
    am = np.array([r["accel_model"] for r in rows])
    ge = np.array([r["gyro_exact"] for r in rows])
    gm = np.array([r["gyro_model"] for r in rows])
    te = np.array([r["att_exact_deg"] for r in rows])
    tm = np.array([r["att_model_deg"] for r in rows])
    disp = np.array([r["disp_rms_mm"] for r in rows])
    from scipy.stats import spearmanr
    summ = dict(
        sites=len(rows),
        accel_rel_resid_median=float(np.median([r["accel_resid"] / r["accel_exact"] for r in rows])),
        gyro_rel_resid_median=float(np.median([r["gyro_resid"] / r["gyro_exact"] for r in rows])),
        att_rel_err_median=float(np.median(np.abs(tm - te) / te)),
        r2_accel=float(np.corrcoef(ae, am)[0, 1] ** 2),
        r2_gyro=float(np.corrcoef(ge, gm)[0, 1] ** 2),
        r2_att=float(np.corrcoef(te, tm)[0, 1] ** 2),
        spearman_disp_vs_att=float(spearmanr(disp, te)[0]),
        spearman_disp_vs_gyro=float(spearmanr(disp, ge)[0]),
        spearman_disp_vs_accel=float(spearmanr(disp, ae)[0]),
        tilt_share_of_accel_model_median=float(np.median([r["accel_model_tilt"] ** 2 / (r["accel_model_tilt"] ** 2 + r["accel_model_motion"] ** 2) for r in rows])),
    )
    print(json.dumps(summ, indent=1))
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w") as fp:
        json.dump(dict(summary=summ, sites=rows), fp, indent=1)


if __name__ == "__main__":
    main()
