"""Line 3: what a skin-mounted inertial sensor gets wrong, from where it sits.

First-order error model for a sensor bonded to a skin patch that moves
relative to the underlying segment (bone, or a frame read from the skin
surface such as Paper 4b's skin address frame).

Notation (all vectors in the segment frame B unless said otherwise)
  omega_b, alpha_b : segment angular velocity and acceleration
  F_b              : specific force an ideal segment-fixed sensor would read
                     at the patch's rest centre (includes -g)
  tau(t)           : patch centroid displacement relative to the segment
  phi(t)           : small rotation vector of the patch relative to the segment
  R0               : sensor axes at rest, expressed in B (columns t1, t2, n)

Errors (sensor frame) of the skin sensor against the ideal segment-fixed one:
  e_gyro  = R0^T ( phi_dot + omega_b x phi )
  e_accel = R0^T ( F_b x phi + tau_ddot + 2 omega_b x tau_dot
                   + alpha_b x tau + omega_b x (omega_b x tau) )
  e_att   = phi   (an attitude filter tracks the sensor, so its estimate of
                   the segment's attitude is off by the patch rotation)

Patch rotation from a skin displacement field u(x) on the surface, with
local frame (t1, t2, n), right-handed (t1 x t2 = n) and surface arc-length derivatives G_k = du/ds_k
(full 3D derivatives, so curvature terms are included):
  delta_n = -sum_k (n . G_k) t_k           (tilt of the patch normal)
  phi_n   = (t2 . G1 - t1 . G2) / 2         (spin about the normal)
  phi     = n x delta_n + phi_n n

Crossover: for relative motion at angular frequency W with displacement
amplitude U and tilt amplitude P, gravity leakage ~ g P and translation
~ W^2 U, equal at W* = sqrt(g P / U) = sqrt(g / l), l = U / P (the skin
field's rotation length). Below f* = W*/(2 pi) the accelerometer error is
mostly tilt; above it, mostly translation.
"""
import numpy as np

G = 9.81


def skew(v):
    v = np.asarray(v)
    O = np.zeros(v.shape[:-1] + (3, 3))
    O[..., 0, 1], O[..., 0, 2] = -v[..., 2], v[..., 1]
    O[..., 1, 0], O[..., 1, 2] = v[..., 2], -v[..., 0]
    O[..., 2, 0], O[..., 2, 1] = -v[..., 1], v[..., 0]
    return O


def patch_rotation_from_gradients(G1, G2, t1, t2, n):
    """phi from the arc-length derivatives of the displacement field.
    G1, G2: (..., 3); t1, t2, n: (3,). Returns (..., 3)."""
    dn = -(G1 @ n)[..., None] * t1 - (G2 @ n)[..., None] * t2
    phin = 0.5 * (G1 @ t2 - G2 @ t1)
    return np.cross(n, dn) + phin[..., None] * n


def predicted_errors(phi, tau, omega_b, alpha_b, F_b, dt, R0):
    """First-order sensor errors from patch motion (phi, tau) and segment
    kinematics, all (T, 3) in frame B. Returns gyro, accel errors (T, 3) in
    the sensor frame, plus the accel error split into tilt and motion parts."""
    phid = np.gradient(phi, dt, axis=0)
    taud = np.gradient(tau, dt, axis=0)
    taudd = np.gradient(taud, dt, axis=0)
    e_g = phid + np.cross(omega_b, phi)
    tilt = np.cross(F_b, phi)
    motion = taudd + 2 * np.cross(omega_b, taud) + np.cross(alpha_b, tau) \
        + np.cross(omega_b, np.cross(omega_b, tau))
    return e_g @ R0, (tilt + motion) @ R0, tilt @ R0, motion @ R0


def crossover_frequency(U, P):
    """f* (Hz) where gravity leakage of tilt P (rad) equals translation of
    amplitude U (m) at the same frequency."""
    return np.sqrt(G * P / U) / (2 * np.pi)


# ---------- exact rigid-body kinematics, for checking the model ----------

def kabsch(P, Q):
    """Best rotation and translation mapping rows of P onto Q (batched over a
    leading axis). P, Q: (..., N, 3)."""
    cp, cq = P.mean(-2, keepdims=True), Q.mean(-2, keepdims=True)
    H = np.swapaxes(P - cp, -1, -2) @ (Q - cq)
    U, _, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(np.swapaxes(Vt, -1, -2) @ np.swapaxes(U, -1, -2)))
    D = np.zeros(H.shape)
    D[..., 0, 0] = 1
    D[..., 1, 1] = 1
    D[..., 2, 2] = d
    R = np.swapaxes(Vt, -1, -2) @ D @ np.swapaxes(U, -1, -2)
    t = cq[..., 0, :] - np.einsum("...ij,...j->...i", R, cp[..., 0, :])
    return R, t                                   # Q ~ P R^T + t


def rot_log(R):
    """Rotation vector of rotation matrices (..., 3, 3)."""
    c = np.clip((np.trace(R, axis1=-2, axis2=-1) - 1) / 2, -1, 1)
    th = np.arccos(c)
    w = np.stack([R[..., 2, 1] - R[..., 1, 2], R[..., 0, 2] - R[..., 2, 0],
                  R[..., 1, 0] - R[..., 0, 1]], -1)
    s = np.where(th < 1e-9, 1.0, th / (2 * np.sin(np.maximum(th, 1e-12))))
    s = np.where(th < 1e-9, 0.5, s)
    return w * s[..., None]


def body_rates(R, dt):
    """Body-frame angular velocity of a rotation sequence R (T, 3, 3) by
    central differences of the relative rotation."""
    w = np.zeros(R.shape[:-2] + (3,))
    rel = np.swapaxes(R[:-2], -1, -2) @ R[2:]
    w[1:-1] = rot_log(rel) / (2 * dt)
    w[0], w[-1] = w[1], w[-2]
    return w


def imu_signals(R_s, p_s, dt):
    """Ideal gyro and accelerometer readings of a sensor with world pose
    (R_s (T,3,3), p_s (T,3)); gravity along world -z."""
    w = body_rates(R_s, dt)
    a = np.gradient(np.gradient(p_s, dt, axis=0), dt, axis=0)
    f = np.einsum("tji,tj->ti", R_s, a - np.array([0, 0, -G]))
    return w, f


def patch_rotation_finite(G1, G2, t1, t2, n):
    """Finite-strain version: the rotation of the polar decomposition of the
    surface deformation gradient, i.e. the rotation that best maps the rest
    tangents (t1, t2) onto the deformed tangents (t1 + G1, t2 + G2), with the
    normal following their cross product. Returns rotation vectors (..., 3)
    in the same frame as the inputs; equals patch_rotation_from_gradients to
    first order."""
    a1, a2 = t1 + G1, t2 + G2
    a3 = np.cross(a1, a2)
    a3 = a3 / np.linalg.norm(a3, axis=-1, keepdims=True)
    B = np.stack([a1, a2, a3], -2)                       # rows: deformed
    A = np.broadcast_to(np.stack([t1, t2, n], 0), B.shape)
    H = np.swapaxes(A, -1, -2) @ B
    U, _, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(np.swapaxes(Vt, -1, -2) @ np.swapaxes(U, -1, -2)))
    D = np.zeros(H.shape)
    D[..., 0, 0] = D[..., 1, 1] = 1
    D[..., 2, 2] = d
    R = np.swapaxes(Vt, -1, -2) @ D @ np.swapaxes(U, -1, -2)
    return rot_log(R)


def rotvec_to_matrix(phi):
    th = np.linalg.norm(phi, axis=-1, keepdims=True)
    k = np.where(th > 1e-12, phi / np.maximum(th, 1e-12), 0.0)
    K = skew(k)
    th = th[..., None]
    return np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * (K @ K)


def predicted_errors_finite(phi, tau, omega_b, alpha_b, F_b, dt, R0):
    """Same as predicted_errors but keeping the patch rotation finite:
    e_gyro = R0^T (R_d^T omega_b + omega_d - omega_b),
    e_accel = R0^T (R_d^T (F_b + m) - F_b), m = relative motion terms."""
    R_d = rotvec_to_matrix(phi)
    w_d = body_rates(R_d, dt)
    taud = np.gradient(tau, dt, axis=0)
    taudd = np.gradient(taud, dt, axis=0)
    m = taudd + 2 * np.cross(omega_b, taud) + np.cross(alpha_b, tau) \
        + np.cross(omega_b, np.cross(omega_b, tau))
    RdT = np.swapaxes(R_d, -1, -2)
    e_g = np.einsum("tij,tj->ti", RdT, omega_b) + w_d - omega_b
    tilt = np.einsum("tij,tj->ti", RdT, F_b) - F_b
    e_f = np.einsum("tij,tj->ti", RdT, F_b + m) - F_b
    return e_g @ R0, e_f @ R0, tilt @ R0, (e_f - tilt) @ R0
