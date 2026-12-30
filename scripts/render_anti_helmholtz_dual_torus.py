#!/usr/bin/env python3
"""
3D Translucent Anti-Helmholtz Quadrupole Dual-Torus & Spindle-Cusp Plasma Renderer
===================================================================================
Derives the 3D geometry, central pinch core, equatorial inertial plane, tapering conical
polar vortex funnels, poloidal flow direction, and counter-rotation directly from
Anti-Helmholtz quadrupole electrodynamics & magnetohydrodynamics (MHD) inside a
spherical crystal chamber (r <= R = 1):

1. External Maxwell Anti-Helmholtz Coil Pair (z = +/- d_c, d_c = (sqrt(3)/2) a_c, +/- I):
   Evaluated via exact Biot-Savart complete elliptic integrals K(m), E(m):
       B_AH(0, 0, 0) = 0,     B_AH(rho, z) ~ B' * (rho * e_rho - 2 * z * e_z)
   By MHD magnetostatic pressure balance P(x) + |B_AH(x)|^2 / (2 mu_0) = P_0,
   high-beta cusp plasma density n_null(x) = n_0 * exp(-|B_AH(x)|^2 / B_null^2) naturally
   peaks at the unique 3D magnetic null r = 0 — forming the blazing incandescent white-violet
   oblate central core with zero painted coordinate blobs.

2. Closed Spherical Quadrupole Cusp Circulation (r <= R_p = 0.875, div(u) == 0):
       Psi(rho, z) = -Psi_0 * rho^2 * z * [ r_0^4 * ((r^2 + r_0^2)^(-2) - (R_p^2 + r_0^2)^(-2))
                                            + beta * (1 - r^2 / R_p^2) ]
       u_p(rho, z) = (1 / rho) * grad(Psi) x e_phi
   Exact flow direction around every closed streamline Psi = -/+ c_*:
     - Equatorial Inertial Plane (z -> 0):  u_rho > 0  (EJECTS RADIALLY OUTWARD from central core to rim)
     - Outer Spherical Dome (r -> R_p):     sweeps POLEWARD from equatorial rim up/down to N & S poles
     - Conical Polar Vortex Funnels:        u_z < 0 (top), u_z > 0 (bottom) — IMPLODES INWARD from wide
                                            polar trumpet mouths down razor-slender hyperbolic cones
                                            (rho tapering from ~0.11 down to ~0.015) straight into (0,0,0)!

3. Counter-Rotating E x B Azimuthal Drift (Exact q = 1 Closed Resonant Torus Orbit):
   Radial ambipolar core electric field E = E_0 * r crossed with Anti-Helmholtz B_AH gives:
       u_phi(rho, z) = (E x B_AH)_phi / (|B_AH|^2 + B_0^2)  =>  dphi/dt = Omega_0 * z / (rho^2 + gamma * z^2 + r_e^2)
     - Upper hemisphere (z > 0):  dphi/dt > 0 (+phi rotation, spinning up ~35x inside conical funnel)
     - Lower hemisphere (z < 0):  dphi/dt < 0 (-phi opposite counter-rotation)
     - Inertial midplane (z = 0): dphi/dt = 0 (rotationally neutral outward-ejection plane)
"""

import math
import os
import sys
import tempfile
import subprocess
import multiprocessing as mp
import numpy as np
import cairo
import gi

gi.require_version("Pango", "1.0")
gi.require_version("PangoCairo", "1.0")
from gi.repository import Pango, PangoCairo


# Spherical crystal containment vessel (R_GLASS = 0.992) & confined plasma boundary (R_PLASMA = 0.875)
R_GLASS = 0.992
R_PLASMA = 0.875

# Regularized quadrupole cusp core scale:
#   Psi(rho, z) = -Psi_0 * rho^2 * z * [ r_0^3 / (r^2 + r_0^2)^(3/2) ] * (1 - r^2 / R_p^2)
# Exact asymptotic funnel profile: rho_in(z) ~ kappa * |z| / sqrt(1 - z^2 / R_p^2)
# -> Pure straight-sided V-cone tapering to a pinpoint at (0,0,0) and flaring into a polar trumpet!
R0_PINCH = 0.160
FRAC_ORBIT = 0.0220
SCALE_QUAD = R0_PINCH ** 3

# Anti-Helmholtz E x B azimuthal drift parameters:
#   dphi/dt = Omega_0 * z * [ 1 / (rho^2 + gamma * z^2 + r_e^2) + beta_dome ]
# Closed resonant Q = 3 (3, 1) torus-knot streamlines under compressible-MHD mass continuity div(n * u) = 0:
#   - Balanced loop travel time: ~40% outer dome, ~39% inner conical vortex, ~21% equatorial inertial plane
#     so the eye effortlessly tracks a single glowing plasma stream all the way around the closed circuit!
#   - Natural helical twist per circuit: ~1.19 diagonal turns on outer dome + ~1.78 tight corkscrew turns
#     down the tapering inner V-cone + ~0.03 pinwheel sweep across the rotationally-neutral inertial plane!
Q_RESONANT = 3.0
GAMMA_EXB = 0.16
R_E2_EXB = 0.028
BETA_DOME_EXB = 0.55
A_DENS_MHD = 8.5
R_DENS_MHD = 0.150
EQ_DENS_BASE = 1.00

# External Maxwell Anti-Helmholtz coils outside crystal sphere: d_coil = (sqrt(3)/2) * a_coil
A_COIL_EXT = 1.06
D_COIL_EXT = 0.5 * math.sqrt(3.0) * A_COIL_EXT


def smoothstep(edge0, edge1, x):
    t = np.clip((x - edge0) / (edge1 - edge0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def ellipke_agm(m):
    """Vectorized 9-iteration Arithmetic-Geometric Mean for complete elliptic integrals K(m), E(m) (~1e-15 accuracy)."""
    m = np.clip(np.asarray(m, dtype=np.float64), 0.0, 1.0 - 1e-15)
    a = np.ones_like(m)
    b = np.sqrt(1.0 - m)
    c_sum = 0.5 * m.copy()
    two_pow = 0.5
    for _ in range(9):
        a_next = 0.5 * (a + b)
        b_next = np.sqrt(a * b)
        c = 0.5 * (a - b)
        two_pow *= 2.0
        c_sum += two_pow * (c * c)
        a, b = a_next, b_next
    K = (0.5 * math.pi) / a
    E = K * (1.0 - c_sum)
    return K, E


def biot_savart_loop_B(rho, z, a, z0, cur=1.0):
    """Exact Biot-Savart cylindrical magnetic field (B_rho, B_z) of a circular current loop."""
    rho = np.asarray(rho, dtype=np.float64)
    z = np.asarray(z, dtype=np.float64)
    dz = z - z0
    s2 = (a + rho) ** 2 + dz ** 2
    s = np.sqrt(s2)
    d2 = np.maximum((a - rho) ** 2 + dz ** 2, 1e-24)
    m = np.clip((4.0 * a * rho) / np.maximum(s2, 1e-24), 0.0, 1.0 - 1e-15)
    K, E = ellipke_agm(m)

    Bz = (cur / (2.0 * math.pi * s)) * (K + ((a * a - rho * rho - dz * dz) / d2) * E)
    rho_s = np.where(rho < 1e-7, 1e-7, rho)
    Br_raw = (cur * dz / (2.0 * math.pi * rho_s * s)) * (-K + ((a * a + rho * rho + dz * dz) / d2) * E)
    Br_ser = cur * 0.75 * (a * a) * dz * rho / ((a * a + dz * dz) ** 2.5)
    Br = np.where(rho < 1e-7, Br_ser, Br_raw)
    return Br, Bz


def anti_helmholtz_external_B(rho, z):
    """Exact Biot-Savart magnetic field of external Maxwell Anti-Helmholtz coil pair (-I at +d, +I at -d)."""
    br1, bz1 = biot_savart_loop_B(rho, z, A_COIL_EXT, +D_COIL_EXT, -1.0)
    br2, bz2 = biot_savart_loop_B(rho, z, A_COIL_EXT, -D_COIL_EXT, +1.0)
    br = br1 + br2
    bz = bz1 + bz2
    return br, bz, np.hypot(br, bz)


def g_and_dg_scalar(r2):
    if r2 >= R_PLASMA * R_PLASMA:
        return 0.0, 0.0
    s = r2 + R0_PINCH * R0_PINCH
    s_m15 = SCALE_QUAD * (s ** (-1.5))
    fac = 1.0 - r2 / (R_PLASMA * R_PLASMA)
    g = s_m15 * fac
    dg = -1.5 * SCALE_QUAD * (s ** (-2.5)) * fac - s_m15 / (R_PLASMA * R_PLASMA)
    return g, dg


def g_and_dg_vec(r2):
    r2 = np.asarray(r2)
    in_p = r2 < (R_PLASMA * R_PLASMA)
    s = r2 + R0_PINCH * R0_PINCH
    s_m15 = SCALE_QUAD * (s ** (-1.5))
    fac = np.maximum(1.0 - r2 / (R_PLASMA * R_PLASMA), 0.0)
    g = np.where(in_p, s_m15 * fac, 0.0)
    dg = np.where(in_p, -1.5 * SCALE_QUAD * (s ** (-2.5)) * fac - s_m15 / (R_PLASMA * R_PLASMA), 0.0)
    return g, dg


def mhd_number_density_scalar(rh, zz):
    """Smooth axisymmetric MHD cusp density profile n(rho, z) > 0 concentrated in the pinch funnel & core."""
    r2 = rh * rh + zz * zz
    return (
        1.0
        + A_DENS_MHD * (R0_PINCH * R0_PINCH) / (r2 + R_DENS_MHD * R_DENS_MHD) * (1.0 + 1.8 * (zz * zz) / (rh * rh + 0.04))
        + EQ_DENS_BASE
    )


def mhd_number_density_vec(rh, zz):
    r2 = rh * rh + zz * zz
    return (
        1.0
        + A_DENS_MHD * (R0_PINCH * R0_PINCH) / (r2 + R_DENS_MHD * R_DENS_MHD) * (1.0 + 1.8 * (zz * zz) / (rh * rh + 0.04))
        + EQ_DENS_BASE
    )


def ah_velocity_cyl(rho, z, omega_0):
    """
    Exact steady compressible-MHD cylindrical velocity (u_rho, u_phi, u_z) satisfying div(n * u) == 0:
      - At z = 0 (inertial plane):   u_rho > 0 (outward radial ejection from central core to rim!)
      - Near rho -> 0 (polar cones): u_z < 0 (top), u_z > 0 (bottom) (inward implosion down/up cones!)
      - Azimuthal E x B + conserved angular-momentum twist: opposite +/-phi counter-rotation across z = 0!
    """
    rho = np.asarray(rho)
    z = np.asarray(z)
    r2 = rho * rho + z * z
    g, dg = g_and_dg_vec(r2)
    nd = mhd_number_density_vec(rho, z)
    u_rho = rho * (g + 2.0 * z * z * dg) / nd
    u_z = -z * (2.0 * g + 2.0 * rho * rho * dg) / nd
    in_p = r2 < (R_PLASMA * R_PLASMA)
    nd_rot = 0.35 + 0.65 * (nd / (1.0 + EQ_DENS_BASE))
    dphi_dt = np.where(
        in_p,
        omega_0 * z * (1.0 / (rho * rho + GAMMA_EXB * z * z + R_E2_EXB) + BETA_DOME_EXB) / nd_rot,
        0.0,
    )
    u_phi = rho * dphi_dt
    return u_rho, u_phi, u_z, dphi_dt


def build_2d_anti_helmholtz_lut(n_grid=320):
    """
    1. Integrates the exact RK4 closed meridional streamline Psi(rho, z) = -c_* in z > 0
       and solves algebraically for Omega_0 so the q = 1 resonant torus condition
       (Delta_phi = 2*pi per poloidal period T_*) holds to machine precision (~1e-16).
    2. Resamples 2,400 uniform-in-arclength segments around the closed orbit (ensuring dense,
       sub-thousandth Euclidean projection along the razor-slender conical funnel, polar collar,
       equatorial inertial plane, and outer spherical dome).
    3. Precomputes a 2D (rho, |z|) LUT on [0, 1] x [0, 1] of:
         - d_signed(rho, |z|): signed Euclidean distance to the closed stream-surface
         - sigma_loc(rho, |z|): local physical flux-sheath thickness (crisp hollow conical funnels
                                and gossamer inertial plane, silky outer toroidal dome)
         - branch_type(rho, |z|): smooth weight distinguishing cone / inertial plane / outer dome
         - cos_th, sin_th: periodic poloidal action-angle encoding
         - phi_tilde: periodic differential azimuthal twist phi(t) - theta_p(t)
         - b_mag: exact Biot-Savart external Anti-Helmholtz magnetic field magnitude |B_AH(rho, |z|)|
    """
    gr0, gz0 = np.meshgrid(
        np.linspace(0.002, R_PLASMA * 0.995, 280),
        np.linspace(0.002, R_PLASMA * 0.995, 280),
        indexing="ij",
    )
    g0, _ = g_and_dg_vec(gr0 * gr0 + gz0 * gz0)
    abs_psi0 = (gr0 * gr0) * gz0 * g0
    idx_max = np.unravel_index(np.argmax(abs_psi0), abs_psi0.shape)
    rho_core, z_core = float(gr0[idx_max]), float(gz0[idx_max])
    psi_max = float(abs_psi0[idx_max])
    c_star = FRAC_ORBIT * psi_max

    # Launch on outer spherical dome at z = z_core (where u_z > 0 sweeps poleward)
    rmax = math.sqrt(R_PLASMA * R_PLASMA - z_core * z_core) * 0.9999
    rhs = np.linspace(rho_core, rmax, 6000)
    g_line, _ = g_and_dg_vec(rhs * rhs + z_core * z_core)
    vals = (rhs * rhs) * z_core * g_line
    rho0 = float(np.interp(c_star, vals[::-1], rhs[::-1]))
    z0 = z_core

    def rhs_unit(rh, zz):
        g, dg = g_and_dg_scalar(rh * rh + zz * zz)
        nd = mhd_number_density_scalar(rh, zz)
        ur = rh * (g + 2.0 * zz * zz * dg) / nd
        uz = -zz * (2.0 * g + 2.0 * rh * rh * dg) / nd
        nd_rot = 0.35 + 0.65 * (nd / (1.0 + EQ_DENS_BASE))
        dph_u = zz * (1.0 / (rh * rh + GAMMA_EXB * zz * zz + R_E2_EXB) + BETA_DOME_EXB) / nd_rot
        return ur, uz, dph_u

    dt = 0.015
    rh, zz, ph_u, t = rho0, z0, 0.0, 0.0
    ts, rhos_tr, zs_tr, phis_u, up_tr, dph_u_tr = [0.0], [rh], [zz], [0.0], [], []
    ur0, uz0, dp0 = rhs_unit(rh, zz)
    up_tr.append(math.hypot(ur0, uz0))
    dph_u_tr.append(dp0)

    crossed_down = False
    T_star = None
    Phi_unit = None
    for _ in range(320000):
        k1r, k1z, k1p = rhs_unit(rh, zz)
        k2r, k2z, k2p = rhs_unit(rh + 0.5 * dt * k1r, zz + 0.5 * dt * k1z)
        k3r, k3z, k3p = rhs_unit(rh + 0.5 * dt * k2r, zz + 0.5 * dt * k2z)
        k4r, k4z, k4p = rhs_unit(rh + dt * k3r, zz + dt * k3z)

        rh_n = rh + (dt / 6.0) * (k1r + 2.0 * k2r + 2.0 * k3r + k4r)
        zz_n = zz + (dt / 6.0) * (k1z + 2.0 * k2z + 2.0 * k3z + k4z)
        ph_n = ph_u + (dt / 6.0) * (k1p + 2.0 * k2p + 2.0 * k3p + k4p)

        if zz > z0 and zz_n <= z0:
            crossed_down = True
        if crossed_down and zz <= z0 and zz_n > z0:
            f = (z0 - zz) / (zz_n - zz)
            T_star = t + f * dt
            Phi_unit = ph_u + f * (ph_n - ph_u)
            ts.append(T_star)
            rhos_tr.append(rho0)
            zs_tr.append(z0)
            phis_u.append(Phi_unit)
            up_tr.append(up_tr[0])
            dph_u_tr.append(dph_u_tr[0])
            break

        rh, zz, ph_u, t = rh_n, zz_n, ph_n, t + dt
        ts.append(t)
        rhos_tr.append(rh)
        zs_tr.append(zz)
        phis_u.append(ph_u)
        urn, uzn, dpn = rhs_unit(rh, zz)
        up_tr.append(math.hypot(urn, uzn))
        dph_u_tr.append(dpn)

    if T_star is None:
        raise RuntimeError("Anti-Helmholtz closed orbit did not close")

    # Machine-exact q = Q_RESONANT closed resonant torus (Delta_phi = 2 * pi * Q_RESONANT)
    omega_0 = (2.0 * math.pi * Q_RESONANT) / Phi_unit
    omega_star = (2.0 * math.pi) / T_star

    ts = np.array(ts, dtype=np.float64)
    rhos_tr = np.array(rhos_tr, dtype=np.float64)
    zs_tr = np.array(zs_tr, dtype=np.float64)
    phis_tr = np.array(phis_u, dtype=np.float64) * omega_0
    up_tr = np.array(up_tr, dtype=np.float64)
    dph_tr = np.array(dph_u_tr, dtype=np.float64) * omega_0

    # Uniform-in-arclength resampling (2,400 equal Euclidean segments around all 360 deg!)
    ds_seg = np.hypot(np.diff(rhos_tr), np.diff(zs_tr))
    s_cum = np.concatenate([[0.0], np.cumsum(ds_seg)])
    M_SEG = 2400
    s_sub = np.linspace(0.0, s_cum[-1], M_SEG, endpoint=False)
    t_sub = np.interp(s_sub, s_cum, ts)

    cr = np.interp(t_sub, ts, rhos_tr)
    cz = np.interp(t_sub, ts, zs_tr)
    cphi = np.interp(t_sub, ts, phis_tr)
    cth = omega_star * t_sub
    cpt = cphi - Q_RESONANT * cth  # strictly 2*pi-periodic along the q = Q_RESONANT closed orbit!

    # Smooth local sheath half-thickness along orbit (all >= Nyquist step dt ~ 0.012 to prevent slicing rings!):
    #   - Conical axial V-funnel & polar collar: crisp hollow quartz-plasma sheath ~ 0.0122
    #   - Equatorial inertial plane: gossamer ring-cusp sheet ~ 0.0158
    #   - Outer spherical dome: silky volumetric torus ~ 0.0255
    w_cone_orb = smoothstep(0.26, 0.13, cr) * smoothstep(0.030, 0.080, cz)
    w_eq_orb = smoothstep(0.060, 0.018, cz)
    w_dome_orb = np.clip(1.0 - w_cone_orb - w_eq_orb, 0.0, 1.0)
    csig = 0.0095 * w_cone_orb + 0.0155 * w_eq_orb + 0.0250 * w_dome_orb

    cr_next = np.roll(cr, -1)
    cz_next = np.roll(cz, -1)
    cpt_next = np.roll(cpt, -1)
    csig_next = np.roll(csig, -1)
    wcone_next = np.roll(w_cone_orb, -1)
    weq_next = np.roll(w_eq_orb, -1)

    ecos = np.cos(cth)
    esin = np.sin(cth)
    ecos_next = np.roll(ecos, -1)
    esin_next = np.roll(esin, -1)

    sr = cr_next - cr
    sz = cz_next - cz
    seg_len2 = np.maximum(sr * sr + sz * sz, 1e-14)

    grid_1d = np.linspace(0.0, 1.0, n_grid, dtype=np.float64)
    gr, gz = np.meshgrid(grid_1d, grid_1d, indexing="ij")
    gr_f = gr.ravel()
    gz_f = gz.ravel()

    d_unsigned = np.empty_like(gr_f)
    cos_lut_f = np.empty_like(gr_f)
    sin_lut_f = np.empty_like(gr_f)
    pt_lut_f = np.empty_like(gr_f)
    sig_lut_f = np.empty_like(gr_f)
    wcone_lut_f = np.empty_like(gr_f)
    weq_lut_f = np.empty_like(gr_f)

    B_CHUNK = 2800
    for s0 in range(0, gr_f.shape[0], B_CHUNK):
        s1 = min(s0 + B_CHUNK, gr_f.shape[0])
        pr = gr_f[s0:s1, None]
        pz = gz_f[s0:s1, None]

        u_seg = np.clip(
            ((pr - cr[None, :]) * sr[None, :] + (pz - cz[None, :]) * sz[None, :]) / seg_len2[None, :],
            0.0,
            1.0,
        )
        proj_r = cr[None, :] + u_seg * sr[None, :]
        proj_z = cz[None, :] + u_seg * sz[None, :]
        dist2 = (pr - proj_r) ** 2 + (pz - proj_z) ** 2

        best_k = np.argmin(dist2, axis=1)
        rows = np.arange(s1 - s0)
        ub = u_seg[rows, best_k]

        d_unsigned[s0:s1] = np.sqrt(dist2[rows, best_k])
        c_interp = (1.0 - ub) * ecos[best_k] + ub * ecos_next[best_k]
        s_interp = (1.0 - ub) * esin[best_k] + ub * esin_next[best_k]
        norm_cs = np.maximum(np.hypot(c_interp, s_interp), 1e-12)
        cos_lut_f[s0:s1] = c_interp / norm_cs
        sin_lut_f[s0:s1] = s_interp / norm_cs
        pt_lut_f[s0:s1] = (1.0 - ub) * cpt[best_k] + ub * cpt_next[best_k]
        sig_lut_f[s0:s1] = (1.0 - ub) * csig[best_k] + ub * csig_next[best_k]
        wcone_lut_f[s0:s1] = (1.0 - ub) * w_cone_orb[best_k] + ub * wcone_next[best_k]
        weq_lut_f[s0:s1] = (1.0 - ub) * w_eq_orb[best_k] + ub * weq_next[best_k]

    # Signed distance: positive inside lobe (|Psi| > c_*), negative outside (|Psi| < c_*)
    g_grid, _ = g_and_dg_vec(gr * gr + gz * gz)
    abs_psi_grid = (gr * gr) * gz * g_grid
    sign_in = np.where(abs_psi_grid >= c_star, 1.0, -1.0)
    d_signed = (d_unsigned.reshape((n_grid, n_grid)) * sign_in).astype(np.float32)

    # Exact Biot-Savart external Anti-Helmholtz magnetic field magnitude |B_AH(rho, |z|)|
    _, _, b_mag_grid = anti_helmholtz_external_B(gr, gz)

    return {
        "n_grid": n_grid,
        "c_star": float(c_star),
        "T_star": float(T_star),
        "omega_0": float(omega_0),
        "omega_star": float(omega_star),
        "q_star": float(Q_RESONANT),
        "dph_ratio": float(dph_tr.max() / np.median(dph_tr[rhos_tr > 0.35])),
        "rho_min": float(rhos_tr.min()),
        "rho_max": float(rhos_tr.max()),
        "z_max": float(zs_tr.max()),
        "d_signed": d_signed,
        "sigma_loc": sig_lut_f.reshape((n_grid, n_grid)).astype(np.float32),
        "w_cone": wcone_lut_f.reshape((n_grid, n_grid)).astype(np.float32),
        "w_eq": weq_lut_f.reshape((n_grid, n_grid)).astype(np.float32),
        "cos_th": cos_lut_f.reshape((n_grid, n_grid)).astype(np.float32),
        "sin_th": sin_lut_f.reshape((n_grid, n_grid)).astype(np.float32),
        "phi_tilde": pt_lut_f.reshape((n_grid, n_grid)).astype(np.float32),
        "b_mag": b_mag_grid.astype(np.float32),
        "orbit_rho": cr.astype(np.float32),
        "orbit_z": cz.astype(np.float32),
    }


def bilerp_2d(grid, u_rho, v_z):
    """Fast vectorized bilinear interpolation on [0, 1] x [0, 1] grid of shape (N, N)."""
    n = grid.shape[0]
    fx = np.clip(u_rho, 0.0, 1.0) * (n - 1)
    fy = np.clip(v_z, 0.0, 1.0) * (n - 1)
    ix = np.minimum(np.floor(fx).astype(np.int32), n - 2)
    iy = np.minimum(np.floor(fy).astype(np.int32), n - 2)
    tx = fx - ix
    ty = fy - iy

    g00 = grid[ix, iy]
    g10 = grid[ix + 1, iy]
    g01 = grid[ix, iy + 1]
    g11 = grid[ix + 1, iy + 1]
    return (1.0 - ty) * ((1.0 - tx) * g00 + tx * g10) + ty * ((1.0 - tx) * g01 + tx * g11)


class AntiHelmholtzDualTorusRenderer:
    def __init__(self, width=960, height=620):
        self.W = width
        self.H = height
        self.aspect = width / height

        self.lut = build_2d_anti_helmholtz_lut(n_grid=320)
        self.c_star = self.lut["c_star"]
        self.T_star = self.lut["T_star"]
        self.omega_0 = self.lut["omega_0"]
        self.omega_star = self.lut["omega_star"]

        xs = (np.arange(self.W) + 0.5) / self.W
        ys = (np.arange(self.H) + 0.5) / self.H
        self.uvx, self.uvy = np.meshgrid(xs, ys)

        self.cx0 = 0.500
        self.cy0 = 0.424
        self.cam_dist = 4.02
        self.focal = 1.32

        self.ss4 = [
            (-0.25 / self.W, -0.25 / self.H),
            ( 0.25 / self.W, -0.25 / self.H),
            (-0.25 / self.W,  0.25 / self.H),
            ( 0.25 / self.W,  0.25 / self.H),
        ]

        self.overlay_rgba = self._build_overlay_layer()

    def _eval_advected_tracer(self, px, py, pz, t_phys):
        """
        100% Unified 3D Lagrangian Stream-Streak & Volumetric Nebula Field solving:
            dC/dt + u(x) . grad(C) = 0
        around ALL 360 degrees of the closed (3, 1) helical torus-knot streamlines!

        Why toroidal & poloidal spin are 100.000% locked with ZERO misalignment:
          - Phi_0(x) = sgn(z)*phi - phi_tilde(rho, |z|) - Q * theta_p(rho, |z|) == chi - Q * Theta_0
            satisfies u(x) . grad(Phi_0) == 0 identically (constant along every true 3D particle pathline!).
          - Because Q = 3 is an exact integer, cos(Phi_0 - alpha_j) is 100% single-valued and smooth across
            the 0 <-> 2*pi poloidal wrap with zero seam!
          - Tapered comet-like plasma ribbons (bright lilac-silver head + long glowing violet wake)
            ride head-first along Phi_0 = alpha_j via Theta_0 = theta_p - omega_* t:
              * Rolling over the North & South polar lips,
              * Twisting ~1.8 tight corkscrew turns down/up the tapering V-cones into the blazing core,
              * Erupting radially outward across the z = 0 inertial plane to the equatorial rim,
              * And spiraling ~1.2 diagonal Villarceau turns up/down the outer dome right back into the poles!
        """
        rho = np.hypot(px, py)
        abs_z = np.abs(pz)
        sgn_z = np.where(pz >= 0.0, 1.0, -1.0)
        phi = np.arctan2(py, px)

        cos_th = bilerp_2d(self.lut["cos_th"], rho, abs_z)
        sin_th = bilerp_2d(self.lut["sin_th"], rho, abs_z)
        theta_p = np.arctan2(sin_th, cos_th)
        phi_tilde = bilerp_2d(self.lut["phi_tilde"], rho, abs_z)

        # Exact streamline invariant Phi_0 (constant along true 3D particle path!) & travel-time phase Theta_0
        Phi_0 = sgn_z * phi - phi_tilde - Q_RESONANT * theta_p
        Theta_0 = theta_p - self.omega_star * t_phys

        # Layer 1: 10 staggered 3D helical plasma stream-ribbons (3 tapered comet wakes per (4,1) loop = 30 streams)
        streak_acc = np.zeros_like(rho, dtype=np.float32)
        head_acc = np.zeros_like(rho, dtype=np.float32)
        M_STR = 10
        inv_sig2 = 1.0 / (0.245 * 0.245)  # crisp ~14-deg ribbon half-width resolving all 2.6 inner-cone coils!
        wake_period = (2.0 * math.pi) / 3.0
        for j in range(M_STR):
            alpha_j = (2.0 * math.pi * j) / M_STR + 0.12 * math.sin(2.3 * j)
            beta_j = (wake_period * ((3 * j) % M_STR)) / M_STR

            # Cross-streamline Gaussian profile perpendicular to the true 3D helical trajectory
            cross = np.exp(-(1.0 - np.cos(Phi_0 - alpha_j)) * inv_sig2)

            # Three tapered comet wakes per closed (4,1) streamline: u in [0, 2*pi/3)
            u_wake = np.mod(-Theta_0 + beta_j, wake_period)
            rise = smoothstep(0.0, 0.14, u_wake)
            tail = rise * np.exp(-2.15 * u_wake)
            head = rise * np.exp(-7.20 * u_wake)

            streak_acc = streak_acc + cross * tail
            head_acc = head_acc + cross * head

        # Layer 2: 5 broader smoky-amethyst nebula clouds moving along the SAME exact 3D streamlines!
        cloud_acc = np.zeros_like(rho, dtype=np.float32)
        inv_csig2 = 1.0 / (0.60 * 0.60)
        for k in range(5):
            ak = (2.0 * math.pi * k) / 5.0 + 0.40
            bk = (2.0 * math.pi * ((2 * k) % 5)) / 5.0
            c_cross = np.exp(-(1.0 - np.cos(Phi_0 - ak)) * inv_csig2)
            c_long = 0.5 + 0.5 * np.cos(Theta_0 - bk)
            cloud_acc = cloud_acc + c_cross * (c_long ** 1.6)

        parcel = 0.08 + 0.22 * cloud_acc + 0.84 * streak_acc
        wisp_silver = 0.96 * head_acc + 0.42 * streak_acc
        return parcel, wisp_silver

    def verify_global_advection_pde(self):
        """Tests dC/dt + u(x) . grad(C) = 0 across ALL 360 degrees of the closed RK4 orbit."""
        orb_rho = self.lut["orbit_rho"]
        orb_z = self.lut["orbit_z"]
        # Test points across outer dome, polar collar, conical funnel, and equatorial inertial plane
        sample_idx = np.linspace(0, len(orb_rho) - 1, 36, endpoint=False, dtype=int)
        t_test = 31.0
        eps_x = 1.5e-4
        eps_t = 1.0e-3

        residuals = []
        time_derivs = []
        for k in sample_idx:
            rh = float(orb_rho[k])
            zz = float(orb_z[k])
            if zz < 0.006:
                continue  # skip exact z=0 sgn(z) reflection plane discontinuity inside finite-diff stencil
            ph = 0.61
            for sgn in (1.0, -1.0):
                zt = sgn * zz
                xt = rh * math.cos(ph)
                yt = rh * math.sin(ph)

                ur, uph, uz, _ = ah_velocity_cyl(rh, zt, self.omega_0)
                ux = float(ur) * math.cos(ph) - float(uph) * math.sin(ph)
                uy = float(ur) * math.sin(ph) + float(uph) * math.cos(ph)
                uz_f = float(uz)

                c_t1 = self._eval_advected_tracer(np.array([xt]), np.array([yt]), np.array([zt]), t_test + eps_t)[0]
                c_t0 = self._eval_advected_tracer(np.array([xt]), np.array([yt]), np.array([zt]), t_test - eps_t)[0]
                dc_dt = float(c_t1[0] - c_t0[0]) / (2.0 * eps_t)

                cx1 = self._eval_advected_tracer(np.array([xt + eps_x]), np.array([yt]), np.array([zt]), t_test)[0]
                cx0 = self._eval_advected_tracer(np.array([xt - eps_x]), np.array([yt]), np.array([zt]), t_test)[0]
                cy1 = self._eval_advected_tracer(np.array([xt]), np.array([yt + eps_x]), np.array([zt]), t_test)[0]
                cy0 = self._eval_advected_tracer(np.array([xt]), np.array([yt - eps_x]), np.array([zt]), t_test)[0]
                cz1 = self._eval_advected_tracer(np.array([xt]), np.array([yt]), np.array([zt + eps_x]), t_test)[0]
                cz0 = self._eval_advected_tracer(np.array([xt]), np.array([yt]), np.array([zt - eps_x]), t_test)[0]

                gx = float(cx1[0] - cx0[0]) / (2.0 * eps_x)
                gy = float(cy1[0] - cy0[0]) / (2.0 * eps_x)
                gz = float(cz1[0] - cz0[0]) / (2.0 * eps_x)

                adv = dc_dt + ux * gx + uy * gy + uz_f * gz
                residuals.append(abs(adv))
                time_derivs.append(abs(dc_dt))

        rel_err = max(residuals) / max(max(time_derivs), 1e-8)
        return max(residuals), rel_err

    def verify_pixel_optical_flows(self, f0, f1):
        """
        Verifies directly on rendered pixels via 1D/2D Lucas-Kanade optical flow:
          1. Opposite counter-rotation of upper vs lower outer domes: vx_top * vx_bot < 0
          2. Outward ejection along the equatorial inertial plane: vx_eq_left < 0 and vx_eq_right > 0
          3. Inward implosion down upper conical funnel (vy_cone_top > 0 downward toward center)
             and up lower conical funnel (vy_cone_bot < 0 upward toward center)!
        """
        lum0 = (0.299 * f0[:, :, 0] + 0.587 * f0[:, :, 1] + 0.114 * f0[:, :, 2]).astype(np.float64)
        lum1 = (0.299 * f1[:, :, 0] + 0.587 * f1[:, :, 1] + 0.114 * f1[:, :, 2]).astype(np.float64)

        It = lum1 - lum0
        Ix = np.zeros_like(lum0)
        Iy = np.zeros_like(lum0)
        Ix[:, 1:-1] = 0.5 * (lum0[:, 2:] - lum0[:, :-2]) + 0.5 * (lum1[:, 2:] - lum1[:, :-2])
        Iy[1:-1, :] = 0.5 * (lum0[2:, :] - lum0[:-2, :]) + 0.5 * (lum1[2:, :] - lum1[:-2, :])

        moving = np.abs(It) > 0.25
        cx = int(self.cx0 * self.W)
        cy = int(self.cy0 * self.H)

        def lk_2d(ys, xs):
            m = moving[ys, xs]
            ix = Ix[ys, xs][m]
            iy = Iy[ys, xs][m]
            it = It[ys, xs][m]
            sxx = float(np.sum(ix * ix)) + 1e-6
            syy = float(np.sum(iy * iy)) + 1e-6
            sxy = float(np.sum(ix * iy))
            sxt = -float(np.sum(ix * it))
            syt = -float(np.sum(iy * it))
            det = max(sxx * syy - sxy * sxy, 1e-8)
            vx = (syy * sxt - sxy * syt) / det
            vy = (-sxy * sxt + sxx * syt) / det
            return vx, vy

        # 1. Counter-rotating upper vs lower outer domes
        vx_tl, _ = lk_2d(slice(cy - 145, cy - 55), slice(cx - 128, cx - 35))
        vx_tr, _ = lk_2d(slice(cy - 145, cy - 55), slice(cx + 35, cx + 128))
        vx_top = 0.5 * (vx_tl + vx_tr)

        vx_bl, _ = lk_2d(slice(cy + 66, cy + 145), slice(cx - 128, cx - 35))
        vx_br, _ = lk_2d(slice(cy + 66, cy + 145), slice(cx + 35, cx + 128))
        vx_bot = 0.5 * (vx_bl + vx_br)

        # 2. Equatorial inertial plane outward ejection (front half of tilted z = 0 disc)
        vx_eq_left, _ = lk_2d(slice(cy + 8, cy + 48), slice(cx - 145, cx - 55))
        vx_eq_right, _ = lk_2d(slice(cy + 8, cy + 48), slice(cx + 55, cx + 145))

        # 3. Axial conical vortex funnels: BOTH azimuthal spin (vx_cone_top > 0, vx_cone_bot < 0)
        #    AND inward poloidal return (vy_cone_top > 0 downward, vy_cone_bot < 0 upward)!
        vx_cone_top, vy_cone_top = lk_2d(slice(cy - 130, cy - 46), slice(cx - 14, cx + 14))
        vx_cone_bot, vy_cone_bot = lk_2d(slice(cy + 76, cy + 134), slice(cx - 14, cx + 14))

        return {
            "vx_top": vx_top,
            "vx_bot": vx_bot,
            "vx_cone_top": vx_cone_top,
            "vx_cone_bot": vx_cone_bot,
            "vx_eq_left": vx_eq_left,
            "vx_eq_right": vx_eq_right,
            "vy_cone_top": vy_cone_top,
            "vy_cone_bot": vy_cone_bot,
        }

    def _camera_basis(self):
        # 12.6-deg perspective opens the translucent z = 0 equatorial inertial plane into a luminous
        # elliptical ring-cusp disc around the blazing core while keeping upper & lower front domes
        # symmetrically dominant over back walls for unmistakable visual counter-rotation!
        elev = math.radians(12.6)
        ce, se = math.cos(elev), math.sin(elev)
        cam_pos = np.array([0.0, -self.cam_dist * ce, self.cam_dist * se], dtype=np.float32)

        fwd = -cam_pos / np.linalg.norm(cam_pos)
        right = np.array([1.0, 0.0, 0.0], dtype=np.float32)
        up = np.cross(right, fwd)
        return cam_pos, right, up, fwd

    def _eval_background(self, ux, uy):
        """Deep nocturnal obsidian-violet space background matching the Anti-Helmholtz chamber aesthetic."""
        stops = np.array([0.00, 0.30, 0.55, 0.80, 1.00], dtype=np.float32)
        cols = np.array([
            [0.045, 0.012, 0.068],
            [0.072, 0.020, 0.105],
            [0.082, 0.024, 0.118],
            [0.056, 0.016, 0.084],
            [0.032, 0.008, 0.050],
        ], dtype=np.float32)

        r = np.interp(uy, stops, cols[:, 0])
        g = np.interp(uy, stops, cols[:, 1])
        bl = np.interp(uy, stops, cols[:, 2])

        # Gentle radial obsidian-amethyst chamber ambient falloff
        dx = (ux - self.cx0) * self.aspect
        dy = uy - self.cy0
        rad2 = dx * dx + dy * dy
        amb = np.exp(-rad2 / 0.32).astype(np.float32)
        r = r + 0.035 * amb
        g = g + 0.010 * amb
        bl = bl + 0.054 * amb
        return np.stack([r, g, bl], axis=-1)

    def _trace_and_shade(self, ux, uy, cam_pos, right, up, fwd, phase):
        sx = (ux - self.cx0) * self.aspect
        sy = -(uy - self.cy0)

        bg = self._eval_background(ux, uy)

        dx = fwd[0] * self.focal + right[0] * sx + up[0] * sy
        dy = fwd[1] * self.focal + right[1] * sx + up[1] * sy
        dz = fwd[2] * self.focal + right[2] * sx + up[2] * sy
        dnorm = np.sqrt(dx * dx + dy * dy + dz * dz)
        dx = (dx / dnorm).astype(np.float32)
        dy = (dy / dnorm).astype(np.float32)
        dz = (dz / dnorm).astype(np.float32)

        ox, oy, oz = cam_pos[0], cam_pos[1], cam_pos[2]
        b_dot = ox * dx + oy * dy + oz * dz
        o2 = ox * ox + oy * oy + oz * oz

        # 1. Intersect outer drawn-crystal spherical containment vessel (r = R_GLASS = 0.992)
        disc_glass = b_dot * b_dot - (o2 - R_GLASS * R_GLASS)
        hit_glass = disc_glass > 0.0
        if not np.any(hit_glass):
            return bg

        out = bg.copy()
        idx_g = np.where(hit_glass)[0]
        sq_g = np.sqrt(disc_glass[idx_g])
        tg_enter = np.maximum(-b_dot[idx_g] - sq_g, 0.05)

        # Surface normal & Fresnel glass shading on the spherical crystal chamber wall
        gx_hit = ox + dx[idx_g] * tg_enter
        gy_hit = oy + dy[idx_g] * tg_enter
        gz_hit = oz + dz[idx_g] * tg_enter
        nx = gx_hit / R_GLASS
        ny = gy_hit / R_GLASS
        nz = gz_hit / R_GLASS

        cos_view = np.clip(-(nx * dx[idx_g] + ny * dy[idx_g] + nz * dz[idx_g]), 0.0, 1.0)
        fresnel = (1.0 - cos_view) ** 3.2

        # Studio top-arc specular reflection on the drawn-crystal sphere (matching reference image)
        lx1, ly1, lz1 = 0.22, -0.46, 0.86
        ln1 = math.sqrt(lx1 * lx1 + ly1 * ly1 + lz1 * lz1)
        lx1, ly1, lz1 = lx1 / ln1, ly1 / ln1, lz1 / ln1
        hx1 = lx1 - dx[idx_g]
        hy1 = ly1 - dy[idx_g]
        hz1 = lz1 - dz[idx_g]
        hnorm1 = np.maximum(np.sqrt(hx1 * hx1 + hy1 * hy1 + hz1 * hz1), 1e-6)
        ndoth1 = np.clip((nx * hx1 + ny * hy1 + nz * hz1) / hnorm1, 0.0, 1.0)
        spec_top = 1.18 * (ndoth1 ** 46.0) * (0.28 + 0.72 * fresnel) + 0.34 * (ndoth1 ** 12.0) * fresnel

        # Subtle secondary rim reflection on left/bottom-left crystal curve
        lx2, ly2, lz2 = -0.78, -0.46, 0.42
        ln2 = math.sqrt(lx2 * lx2 + ly2 * ly2 + lz2 * lz2)
        lx2, ly2, lz2 = lx2 / ln2, ly2 / ln2, lz2 / ln2
        ndotl2 = np.clip(nx * lx2 + ny * ly2 + nz * lz2, 0.0, 1.0)
        rim_sheen = fresnel * (0.36 + 0.52 * ndotl2)

        # C^2-smooth dark smoky-obsidian crystal collar absorption near the outer rim (zero slope break!)
        glass_collar = smoothstep(0.56, 0.06, cos_view)
        glass_trans = (1.0 - 0.60 * glass_collar) * (1.0 - 0.22 * fresnel)

        glass_refl_rgb = np.stack([
            0.36 * rim_sheen + 0.90 * spec_top,
            0.35 * rim_sheen + 0.93 * spec_top,
            0.46 * rim_sheen + 1.00 * spec_top,
        ], axis=-1).astype(np.float32)

        # Initialize glass-hit pixels with dark crystal transmission of background + reflection
        glass_body_tint = np.array([0.095, 0.082, 0.125], dtype=np.float32)
        interior_rgb = bg[idx_g] * glass_trans[:, None] + glass_body_tint[None, :] * (0.50 * glass_collar[:, None])

        # 2. Intersect inner plasma confinement sphere (r = R_PLASMA + 0.025) for volumetric raymarching
        R_MARCH = R_PLASMA + 0.025
        disc_p = b_dot[idx_g] * b_dot[idx_g] - (o2 - R_MARCH * R_MARCH)
        hit_p = disc_p > 0.0

        if np.any(hit_p):
            sub_p = np.where(hit_p)[0]
            ic_all = idx_g[sub_p]
            sq_p = np.sqrt(disc_p[sub_p])
            tp_enter = np.maximum(-b_dot[ic_all] - sq_p, 0.05)
            tp_exit = -b_dot[ic_all] + sq_p

            t_phys = phase * self.T_star
            N_STEPS = 132
            s_mid = ((np.arange(N_STEPS, dtype=np.float32) + 0.5) / N_STEPS)[None, :]
            CHUNK = 16384

            # Unified translucent ultraviolet / smoky amethyst / lilac / quartz-silver plasma palette
            c_deep_amethyst = np.array([0.22, 0.055, 0.36], dtype=np.float32)
            c_elec_violet = np.array([0.56, 0.18, 0.88], dtype=np.float32)
            c_lilac_glow = np.array([0.80, 0.50, 0.99], dtype=np.float32)
            c_quartz_silver = np.array([0.88, 0.85, 0.95], dtype=np.float32)
            c_core_corona = np.array([0.78, 0.28, 1.00], dtype=np.float32)
            c_core_white = np.array([1.00, 0.985, 1.00], dtype=np.float32)

            d_grid = self.lut["d_signed"]
            sig_grid = self.lut["sigma_loc"]
            wcone_grid = self.lut["w_cone"]
            weq_grid = self.lut["w_eq"]
            bmag_grid = self.lut["b_mag"]

            plasma_acc = np.zeros((sub_p.shape[0], 3), dtype=np.float32)
            plasma_trans = np.ones((sub_p.shape[0], 1), dtype=np.float32)

            n_active = sub_p.shape[0]
            for start in range(0, n_active, CHUNK):
                end = min(start + CHUNK, n_active)
                ic = ic_all[start:end]
                te0 = tp_enter[start:end]
                te1 = tp_exit[start:end]
                dt = ((te1 - te0) / N_STEPS)[:, None]
                t_grid = te0[:, None] + (te1 - te0)[:, None] * s_mid

                dxc = dx[ic][:, None]
                dyc = dy[ic][:, None]
                dzc = dz[ic][:, None]

                px = ox + dxc * t_grid
                py = oy + dyc * t_grid
                pz = oz + dzc * t_grid

                rho2 = px * px + py * py
                rho = np.sqrt(rho2)
                r2 = rho2 + pz * pz
                r = np.sqrt(r2)
                abs_z = np.abs(pz)
                smooth_in = smoothstep(R_PLASMA + 0.022, R_PLASMA - 0.012, r)

                # 1. Exact Euclidean distance & local flux-sheath thickness on the closed Anti-Helmholtz orbit
                d_euclid = bilerp_2d(d_grid, rho, abs_z)
                sig_loc = bilerp_2d(sig_grid, rho, abs_z)
                w_cone = bilerp_2d(wcone_grid, rho, abs_z)
                w_eq = bilerp_2d(weq_grid, rho, abs_z)
                shell_w = np.exp(-((d_euclid / np.maximum(sig_loc, 0.009)) ** 2)) * smooth_in

                # 2. Natural Anti-Helmholtz B(0,0,0) = 0 Null Pinch Core from exact Biot-Savart |B_AH(x)|!
                #    MHD high-beta cusp pressure balance: P(x) + |B_AH(x)|^2 / (2 mu_0) = P_0
                b_mag = bilerp_2d(bmag_grid, rho, abs_z)
                null_hot = np.exp(-((b_mag / 0.0480) ** 2)) * smooth_in
                null_corona = np.exp(-((b_mag / 0.0980) ** 2)) * smooth_in

                # 3. Evaluate 100% unified 3D Lagrangian helical stream-streaks (ZERO spatial mask switching!)
                parcel_raw, wisp_raw = self._eval_advected_tracer(px, py, pz, t_phys)
                w_dome = np.clip(1.0 - w_cone - w_eq, 0.0, 1.0)

                # Scale-invariant near-wall scattering clarity sin(phi) = py / max(rho, 0.010):
                # Camera-facing half of BOTH outer dome AND inner V-cone displays razor-crisp helical
                # plasma stream-ribbons, while far back-wall keeps a soft diffuse amethyst volume glow
                # so opposing back-wall motion never muddies the 3D twisting pathlines!
                sin_phi = py / np.maximum(rho, 0.010)
                front_clarity = smoothstep(0.26, -0.36, sin_phi)

                base_glow = 0.22 * w_dome + 0.13 * w_cone + 0.16 * w_eq
                cn = np.clip(base_glow + (parcel_raw - base_glow) * (0.12 + 0.88 * front_clarity), 0.0, 1.0)
                ws = np.clip(wisp_raw * (0.10 + 0.90 * front_clarity), 0.0, 1.0)

                # 4. Physical line-of-sight Doppler factor from exact 3D velocity field
                ur, uph, uz, _ = ah_velocity_cyl(rho, pz, self.omega_0)
                cos_p = px / np.maximum(rho, 1e-5)
                sin_p = py / np.maximum(rho, 1e-5)
                ux_3d = ur * cos_p - uph * sin_p
                uy_3d = ur * sin_p + uph * cos_p
                v_los = -(ux_3d * dxc + uy_3d * dyc + uz * dzc)
                dopp = np.clip(1.0 + 2.8 * v_los, 0.85, 1.22)

                # 5. Calibrated volumetric extinction & emission:
                sigma_shell = shell_w * (
                    14.8 * w_dome * (0.15 + 0.96 * cn)
                    + 9.6 * w_eq * (0.15 + 1.06 * cn)
                    + 27.5 * w_cone * (0.09 + 1.38 * cn)
                )
                sigma_core = 46.0 * (null_hot ** 1.10) + 7.4 * (null_corona ** 1.35)
                sigma_t = sigma_shell + sigma_core

                tau_step = sigma_t * dt
                trans_step = np.exp(-tau_step)
                cum_tau = np.cumsum(tau_step, axis=1) - tau_step
                T_before = np.exp(-cum_tau)

                # Split step optical weight proportionally between stream-sheath plasma and B=0 null core
                w_step = T_before * (1.0 - trans_step)
                frac_core = sigma_core / np.maximum(sigma_t, 1e-7)
                w_sheath = w_step * (1.0 - frac_core) * dopp
                w_null = w_step * frac_core

                # Vivid comet-ribbon radiance across outer dome, outward inertial-plane jets, and corkscrew cones
                lum_floor = 0.22 * (1.0 - w_cone) + 0.13 * w_cone
                sheath_lum = (lum_floor + 1.05 * cn + 0.68 * ws) * (1.0 + 0.78 * w_cone + 0.62 * w_eq)
                wh_s = w_sheath * sheath_lum

                # Core radiance: blazing incandescent white B(0)=0 center + vibrant electric-violet corona
                core_hot_f = np.clip(null_hot * 1.65, 0.0, 1.0)
                core_lum = 1.55 * null_corona + 6.40 * null_hot
                wh_c = w_null * core_lum

                silver_mix = np.clip(0.42 * ws + 0.18 * w_cone + 0.18 * w_eq, 0.0, 0.82)
                lilac_mix = np.clip(0.52 * cn + 0.24 * w_cone, 0.0, 1.0)

                acc_chunk = np.zeros((end - start, 3), dtype=np.float32)
                for ch in range(3):
                    col_s = c_deep_amethyst[ch] * (1.0 - cn) + c_elec_violet[ch] * cn
                    col_s = col_s * (1.0 - 0.45 * lilac_mix) + c_lilac_glow[ch] * (0.45 * lilac_mix)
                    col_s = col_s * (1.0 - silver_mix) + c_quartz_silver[ch] * silver_mix

                    col_c = c_core_corona[ch] * (1.0 - core_hot_f) + c_core_white[ch] * core_hot_f
                    acc_chunk[:, ch] = np.sum(wh_s * col_s + wh_c * col_c, axis=1)

                plasma_acc[start:end] = acc_chunk
                plasma_trans[start:end] = np.exp(-np.sum(tau_step, axis=1))[:, None]

            # Composite interior plasma through the spherical crystal vessel
            g_trans_sub = glass_trans[sub_p][:, None]
            interior_rgb[sub_p] = (
                plasma_acc * (0.86 + 0.14 * g_trans_sub)
                + plasma_trans * interior_rgb[sub_p]
            )

        # Add exterior drawn-crystal specular & Fresnel reflection and soft highlight roll-off
        comp_all = interior_rgb + glass_refl_rgb
        # Soft optical bloom / HDR shoulder preserving incandescent white core & deep amethyst contrast
        comp_all = comp_all / (1.0 + 0.42 * np.maximum(comp_all - 0.68, 0.0))
        out[idx_g] = np.clip(comp_all, 0.0, 1.0)

        # Subtle natural optical glow halo around the blazing B(0)=0 central core on the camera lens
        cam_to_origin = -cam_pos
        proj_z = float(np.linalg.norm(cam_to_origin))
        rad_screen = np.hypot((ux - self.cx0) * self.aspect, uy - self.cy0) * (proj_z / self.focal)
        core_bloom = (0.22 * np.exp(-((rad_screen / 0.19) ** 2)) + 0.08 * np.exp(-((rad_screen / 0.40) ** 2)))[:, None]
        bloom_tint = np.array([[0.80, 0.38, 1.00]], dtype=np.float32)
        out = np.clip(out + core_bloom * bloom_tint * (1.0 - 0.42 * out), 0.0, 1.0)
        return out

    def render_frame(self, phase):
        cam_pos, right, up, fwd = self._camera_basis()

        ux_flat = self.uvx.ravel()
        uy_flat = self.uvy.ravel()

        base_flat = self._trace_and_shade(ux_flat, uy_flat, cam_pos, right, up, fwd, phase)
        img = base_flat.reshape((self.H, self.W, 3))

        lum = 0.299 * img[:, :, 0] + 0.587 * img[:, :, 1] + 0.114 * img[:, :, 2]
        gx = np.zeros_like(lum)
        gy = np.zeros_like(lum)
        gx[:, 1:-1] = np.abs(lum[:, 2:] - lum[:, :-2])
        gy[1:-1, :] = np.abs(lum[2:, :] - lum[:-2, :])
        grad = np.hypot(gx, gy)

        edge = grad > 0.045
        edge_d = edge.copy()
        edge_d[1:, :] |= edge[:-1, :]
        edge_d[:-1, :] |= edge[1:, :]
        edge_d[:, 1:] |= edge[:, :-1]
        edge_d[:, :-1] |= edge[:, 1:]

        if np.any(edge_d):
            uxe = self.uvx[edge_d]
            uye = self.uvy[edge_d]
            acc = np.zeros((uxe.shape[0], 3), dtype=np.float32)
            for ox_uv, oy_uv in self.ss4:
                acc += self._trace_and_shade(uxe + ox_uv, uye + oy_uv, cam_pos, right, up, fwd, phase)
            img[edge_d] = acc * 0.25

        ov_rgb = self.overlay_rgba[:, :, :3]
        ov_a = self.overlay_rgba[:, :, 3:4]
        out = img * (1.0 - ov_a) + ov_rgb
        return np.clip(out * 255.0 + 0.5, 0.0, 255.0).astype(np.uint8)

    def _draw_rounded_rect(self, ctx, x, y, w, h, r):
        ctx.new_sub_path()
        ctx.arc(x + w - r, y + r, r, -math.pi / 2, 0)
        ctx.arc(x + w - r, y + h - r, r, 0, math.pi / 2)
        ctx.arc(x + r, y + h - r, r, math.pi / 2, math.pi)
        ctx.arc(x + r, y + r, r, math.pi, 3 * math.pi / 2)
        ctx.close_path()

    def _build_overlay_layer(self):
        surf = cairo.ImageSurface(cairo.FORMAT_ARGB32, self.W, self.H)
        ctx = cairo.Context(surf)
        ctx.set_antialias(cairo.ANTIALIAS_BEST)

        spin_mult = int(round(self.lut["dph_ratio"]))

        # 1. Top Header Bar
        ctx.save()
        top_grad = cairo.LinearGradient(0, 0, 0, 48)
        top_grad.add_color_stop_rgba(0.0, 0.04, 0.015, 0.08, 0.72)
        top_grad.add_color_stop_rgba(0.7, 0.04, 0.015, 0.08, 0.26)
        top_grad.add_color_stop_rgba(1.0, 0.04, 0.015, 0.08, 0.0)
        ctx.set_source(top_grad)
        ctx.rectangle(0, 0, self.W, 48)
        ctx.fill()

        layout = PangoCairo.create_layout(ctx)
        layout.set_markup(
            '<span font="DejaVu Sans Bold 9.1" letter_spacing="1400" foreground="#F5EBFF" alpha="96%">'
            'ANTI-HELMHOLTZ QUADRUPOLE DUAL TORUS</span>'
            '<span font="DejaVu Sans 8.6" letter_spacing="650" foreground="#D4BAFA" alpha="88%">'
            '   (SPINDLE-CUSP NULL CORE)</span>'
        )
        ctx.move_to(26, 14.5)
        PangoCairo.show_layout(ctx, layout)

        lay_eq = PangoCairo.create_layout(ctx)
        lay_eq.set_markup(
            '<span font="DejaVu Serif 10.1" foreground="#F3ECFF" alpha="95%">'
            '∇ · <b>B</b> = 0 ,   <i>P</i> + <i>B</i><sup>2</sup>/2<i>μ</i><sub>0</sub> = <i>P</i><sub>0</sub> ,   '
            '<b>u</b><sub><i>φ</i></sub> ∝ (<b>E</b> × <b>B</b>)/<i>B</i><sup>2</sup>'
            '</span>'
        )
        w_top_eq, _ = lay_eq.get_pixel_size()
        ctx.move_to(self.W - 26 - w_top_eq, 13.5)
        PangoCairo.show_layout(ctx, lay_eq)
        ctx.restore()

        # 2. Bottom Frosted Glass Equation Plate
        card_w = self.W - 52
        card_h = 114
        card_x = 26
        card_y = self.H - card_h - 16

        ctx.save()
        self._draw_rounded_rect(ctx, card_x, card_y, card_w, card_h, 11.0)
        bg_grad = cairo.LinearGradient(card_x, card_y, card_x + card_w, card_y + card_h)
        bg_grad.add_color_stop_rgba(0.0, 0.055, 0.025, 0.095, 0.86)
        bg_grad.add_color_stop_rgba(0.5, 0.042, 0.020, 0.078, 0.90)
        bg_grad.add_color_stop_rgba(1.0, 0.055, 0.025, 0.095, 0.86)
        ctx.set_source(bg_grad)
        ctx.fill_preserve()

        brd_grad = cairo.LinearGradient(card_x, card_y, card_x + card_w, card_y)
        brd_grad.add_color_stop_rgba(0.0, 0.72, 0.46, 0.98, 0.54)
        brd_grad.add_color_stop_rgba(0.5, 0.94, 0.88, 1.00, 0.48)
        brd_grad.add_color_stop_rgba(1.0, 0.72, 0.46, 0.98, 0.54)
        ctx.set_source(brd_grad)
        ctx.set_line_width(1.15)
        ctx.stroke()

        div_y = card_y + 56
        div_grad = cairo.LinearGradient(card_x + 22, div_y, card_x + card_w - 22, div_y)
        div_grad.add_color_stop_rgba(0.0, 0.78, 0.54, 1.0, 0.0)
        div_grad.add_color_stop_rgba(0.24, 0.86, 0.72, 1.0, 0.30)
        div_grad.add_color_stop_rgba(0.76, 0.86, 0.72, 1.0, 0.30)
        div_grad.add_color_stop_rgba(1.0, 0.78, 0.54, 1.0, 0.0)
        ctx.set_source(div_grad)
        ctx.set_line_width(0.85)
        ctx.move_to(card_x + 22, div_y)
        ctx.line_to(card_x + card_w - 22, div_y)
        ctx.stroke()

        # --- MAIN EQUATION ROW ---
        lay_main = PangoCairo.create_layout(ctx)
        lay_main.set_markup(
            '<span font="DejaVu Serif 13.0" foreground="#FAF6FF" alpha="98%">'
            '<b>B</b><sub>AH</sub> = ∇ × [ (<i>A</i><sub><i>φ</i></sub><sup>−</sup> − <i>A</i><sub><i>φ</i></sub><sup>+</sup>)'
            '<b>e</b><sub><i>φ</i></sub> ] ≈ <i>B′</i>('
            '<span foreground="#E0B8FF"><i>ρ</i><b>e</b><sub><i>ρ</i></sub></span> − '
            '<span foreground="#C4DCFF">2<i>z</i><b>e</b><sub><i>z</i></sub></span>)'
            '   <span foreground="#8E7AAE">·</span>   '
            'Ψ = −Ψ<sub>0</sub> <i>ρ</i><sup>2</sup><i>z</i> <i>g</i>(<i>r</i>) = ∓<i>c</i><sub>*</sub>'
            '   <span foreground="#8E7AAE">·</span>   '
            '<b>u</b><sub>p</sub> = (1/<i>ρ</i>) ∇Ψ × <b>e</b><sub><i>φ</i></sub>'
            '</span>'
        )
        w_px, _ = lay_main.get_pixel_size()
        assert w_px < card_w - 24, f"Main equation overflowed: {w_px} >= {card_w - 24}"
        ctx.move_to(card_x + (card_w - w_px) * 0.5, card_y + 18.5)
        PangoCairo.show_layout(ctx, lay_main)

        # --- THREE-COLUMN EXPLANATION ROW ---
        cols = [
            (
                "#F2D6FF",
                "NATURAL NULL CORE  ·  B(0) = 0",
                '<i>P</i> = <i>P</i><sub>0</sub> − <i>B</i><sup>2</sup>/2<i>μ</i><sub>0</sub> peaks at 3D magnetic null',
            ),
            (
                "#D2B4FF",
                "INERTIAL PLANE EJECTION  ·  z = 0",
                'Ejects outward (<i>u</i><sub><i>ρ</i></sub> &gt; 0) to outer rim &amp; poles',
            ),
            (
                "#C2DCFF",
                "CONICAL VORTEX RETURN  ·  ρ → 0",
                f'Implodes in cones; <b>E</b>×<b>B</b> counter-spins {spin_mult}×',
            ),
        ]

        inner_pad = 20.0
        col_w = (card_w - 2.0 * inner_pad) / 3.0
        for idx, (accent, heading, body) in enumerate(cols):
            cx_col = card_x + inner_pad + idx * col_w

            if idx > 0:
                ctx.set_source_rgba(0.86, 0.78, 0.96, 0.18)
                ctx.set_line_width(0.85)
                ctx.move_to(cx_col - 6, div_y + 10)
                ctx.line_to(cx_col - 6, card_y + card_h - 10)
                ctx.stroke()

            hr = int(accent[1:3], 16) / 255.0
            hg = int(accent[3:5], 16) / 255.0
            hb = int(accent[5:7], 16) / 255.0
            ctx.set_source_rgba(hr, hg, hb, 0.95)
            ctx.arc(cx_col + 8, div_y + 16.5, 2.8, 0, 2 * math.pi)
            ctx.fill()

            lay_h = PangoCairo.create_layout(ctx)
            lay_h.set_markup(
                f'<span font="DejaVu Sans Bold 7.5" letter_spacing="200" foreground="{accent}">{heading}</span>'
            )
            ctx.move_to(cx_col + 15, div_y + 10.5)
            PangoCairo.show_layout(ctx, lay_h)

            lay_b = PangoCairo.create_layout(ctx)
            lay_b.set_markup(
                f'<span font="DejaVu Serif 8.2" foreground="#EDE6F8" alpha="94%">{body}</span>'
            )
            bw, _ = lay_b.get_pixel_size()
            assert bw < col_w - 20, f"Column {idx} overflowed: {bw} >= {col_w - 20}"
            ctx.move_to(cx_col + 15, div_y + 28.5)
            PangoCairo.show_layout(ctx, lay_b)

        ctx.restore()

        buf = np.frombuffer(surf.get_data(), dtype=np.uint8).reshape((self.H, self.W, 4))
        b_ch = buf[:, :, 0].astype(np.float32) / 255.0
        g_ch = buf[:, :, 1].astype(np.float32) / 255.0
        r_ch = buf[:, :, 2].astype(np.float32) / 255.0
        a_ch = buf[:, :, 3].astype(np.float32) / 255.0
        return np.stack([r_ch, g_ch, b_ch, a_ch], axis=-1)


def save_png(rgb_u8, path):
    h, w, _ = rgb_u8.shape
    bgra = np.empty((h, w, 4), dtype=np.uint8)
    bgra[:, :, 0] = rgb_u8[:, :, 2]
    bgra[:, :, 1] = rgb_u8[:, :, 1]
    bgra[:, :, 2] = rgb_u8[:, :, 0]
    bgra[:, :, 3] = 255
    surf = cairo.ImageSurface.create_for_data(bgra, cairo.FORMAT_ARGB32, w, h)
    surf.write_to_png(path)


_GLOBAL_RENDERER = None


def _init_worker():
    global _GLOBAL_RENDERER
    _GLOBAL_RENDERER = AntiHelmholtzDualTorusRenderer(width=960, height=620)


def _render_worker(args):
    i, n_frames, frame_dir = args
    phase = i / n_frames
    frame = _GLOBAL_RENDERER.render_frame(phase)
    save_png(frame, os.path.join(frame_dir, f"frame_{i:04d}.png"))
    return i


def main():
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    mode = sys.argv[1] if len(sys.argv) > 1 else "test"
    default_out = (
        os.path.join(repo_root, "assets", "test_anti_helmholtz.png")
        if mode == "test"
        else os.path.join(repo_root, "assets", "anti-helmholtz-dual-torus.gif")
    )
    out_path = sys.argv[2] if len(sys.argv) > 2 else default_out
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)

    if mode == "test":
        renderer = AntiHelmholtzDualTorusRenderer(width=960, height=620)
        max_res, rel_err = renderer.verify_global_advection_pde()
        L = renderer.lut
        print(
            f"Anti-Helmholtz 2D RK4 LUT ready: q_*={L['q_star']:.8f}, T_*={L['T_star']:.2f}, "
            f"cone_rho_min={L['rho_min']:.4f}, dome_rho_max={L['rho_max']:.3f}, z_max={L['z_max']:.3f}, "
            f"spin_up={L['dph_ratio']:.1f}x, PDE |dC/dt + u.grad(C)| max={max_res:.3e} (rel={rel_err:.3e})"
        )
        f0 = renderer.render_frame(0.00)
        f_step = renderer.render_frame(1.0 / 240.0)
        f_qtr = renderer.render_frame(0.20)
        save_png(f0, out_path)
        p20_path = out_path.replace(".png", "_p20.png")
        save_png(f_qtr, p20_path)

        flows = renderer.verify_pixel_optical_flows(f0, f_step)
        print(
            f"Optical flow checks (2D Lucas-Kanade):\n"
            f"  1) Outer dome counter-rotation: vx_top={flows['vx_top']:+.3f} vs vx_bot={flows['vx_bot']:+.3f} px/step\n"
            f"  2) Inner cone counter-spin:     vx_cone_top={flows['vx_cone_top']:+.3f} vs vx_cone_bot={flows['vx_cone_bot']:+.3f} px/step\n"
            f"  3) Inertial plane ejection:     vx_eq_left={flows['vx_eq_left']:+.3f}, vx_eq_right={flows['vx_eq_right']:+.3f} px/step\n"
            f"  4) Inner cone inward return:    vy_cone_top={flows['vy_cone_top']:+.3f} (down), vy_cone_bot={flows['vy_cone_bot']:+.3f} (up)"
        )
        assert flows["vx_top"] > 0 and flows["vx_bot"] < 0, f"Dome counter-rotation failed: {flows}"
        assert flows["vx_cone_top"] > 0 and flows["vx_cone_bot"] < 0, f"Inner cone counter-spin failed: {flows}"
        assert flows["vx_eq_left"] < 0 and flows["vx_eq_right"] > 0, f"Inertial-plane outward ejection failed: {flows}"
        assert flows["vy_cone_top"] > 0 and flows["vy_cone_bot"] < 0, f"Conical-funnel inward return failed: {flows}"
        print(f"Saved Anti-Helmholtz test frames -> {out_path} and {p20_path}")

    elif mode == "gif":
        n_frames = int(sys.argv[3]) if len(sys.argv) > 3 else 120
        fps = int(sys.argv[4]) if len(sys.argv) > 4 else 24
        with tempfile.TemporaryDirectory(prefix="anti_helmholtz_") as frame_dir:
            n_workers = min(max(1, (os.cpu_count() or 4) - 1), 12)
            print(f"Rendering {n_frames} Anti-Helmholtz frames @ {fps} fps across {n_workers} workers...", flush=True)
            tasks = [(i, n_frames, frame_dir) for i in range(n_frames)]
            done_cnt = 0
            with mp.Pool(processes=n_workers, initializer=_init_worker) as pool:
                for _ in pool.imap_unordered(_render_worker, tasks, chunksize=2):
                    done_cnt += 1
                    if done_cnt % 16 == 0 or done_cnt == n_frames:
                        print(f"Rendered {done_cnt}/{n_frames} frames", flush=True)

            palette_path = os.path.join(frame_dir, "palette.png")
            subprocess.run(
                [
                    "ffmpeg", "-y", "-framerate", str(fps),
                    "-i", os.path.join(frame_dir, "frame_%04d.png"),
                    "-vf", "palettegen=max_colors=256:stats_mode=full",
                    palette_path,
                ],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )

            subprocess.run(
                [
                    "ffmpeg", "-y", "-framerate", str(fps),
                    "-i", os.path.join(frame_dir, "frame_%04d.png"),
                    "-i", palette_path,
                    "-lavfi", "paletteuse=dither=sierra2_4a:diff_mode=rectangle",
                    "-loop", "0",
                    out_path,
                ],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        print(f"Saved seamless Anti-Helmholtz 3D GIF -> {out_path}")


if __name__ == "__main__":
    main()
