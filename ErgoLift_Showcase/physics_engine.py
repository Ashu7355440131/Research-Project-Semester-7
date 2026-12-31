"""
Mechanical & Physics-Based Ergonomic Risk Engine (ErgoLift Part II).

Implements all five vision-compatible formulations and the Unified Compact
Physics-Driven Risk Score (0-100):
  Factor 1: Static Mass & Weight via Density-Volume (m = rho * L * W * H, W_static = m * g)
  Factor 2: Dynamic Lifting Force & Effective Mass (Newton's 2nd Law: F_dyn = m*(g + a_y))
  Factor 3: Lumbar L5/S1 Torque via Lever Equilibrium (tau_dyn = F_dyn * r)
  Factor 4: Mechanical Work, Energy & Lifting Power (E_p, E_k, P_mech = F_dyn * v_up)
  Factor 5: Contact Pressure (P_palm_dyn = F_dyn / A_palm, P_base = rho * g * H) & Trunk Flexion
  Unified Score: Risk(t) in [0, 100] with Safe (<35), Warning (35-65), High Risk (>=65)
"""

from __future__ import annotations

import numpy as np

GRAVITY = 9.81
NIOSH_LOAD_CONSTANT_KG = 23.0
NIOSH_LIMIT_N = NIOSH_LOAD_CONSTANT_KG * GRAVITY  # 225.63 N
LUMBAR_TORQUE_LIMIT_NM = 150.0
LIFT_POWER_LIMIT_W = 250.0
PALM_AREA_M2 = 0.018  # 180 cm^2 two-hand adult contact area
PALM_PRESSURE_LIMIT_KPA = 15.0
PALM_PRESSURE_LIMIT_PA = PALM_PRESSURE_LIMIT_KPA * 1000.0
TRUNK_LIMIT_DEG = 60.0
ERECTOR_SPINAE_ARM_M = 0.05

MATERIAL_PRESETS = {
    'cardboard': {'label': 'Corrugated Cardboard', 'rho': 250.0, 'L': 0.40, 'W': 0.30, 'H': 0.25},
    'plastic': {'label': 'Packed Plastic / Composite', 'rho': 400.0, 'L': 0.42, 'W': 0.36, 'H': 0.25},
    'wood_crate': {'label': 'Dense Industrial Crate', 'rho': 600.0, 'L': 0.40, 'W': 0.30, 'H': 0.25},
    'metal_parts': {'label': 'Machined Metal Bin', 'rho': 1200.0, 'L': 0.30, 'W': 0.25, 'H': 0.20},
    'unloaded': {'label': 'Unloaded / No Object', 'rho': 0.0, 'L': 0.00, 'W': 0.00, 'H': 0.00},
}

VIDEO_DENSITY_PRESETS = {
    'VID_01': {'material': 'cardboard', 'rho': 250.0, 'L': 0.40, 'W': 0.30, 'H': 0.25, 'V': 0.0300, 'm': 7.51},
    'VID_02': {'material': 'plastic', 'rho': 400.0, 'L': 0.50, 'W': 0.30, 'H': 0.25, 'V': 0.0375, 'm': 15.01},
    'VID_03': {'material': 'plastic', 'rho': 400.0, 'L': 0.40, 'W': 0.30, 'H': 0.25, 'V': 0.0300, 'm': 12.00},
    'VID_04': {'material': 'wood_crate', 'rho': 600.0, 'L': 0.40, 'W': 0.30, 'H': 0.25, 'V': 0.0300, 'm': 18.01},
    'VID_05': {'material': 'unloaded', 'rho': 0.0, 'L': 0.00, 'W': 0.00, 'H': 0.00, 'V': 0.0000, 'm': 0.00},
    'VID_06': {'material': 'plastic', 'rho': 400.0, 'L': 0.40, 'W': 0.275, 'H': 0.25, 'V': 0.0275, 'm': 10.99},
}

PHYSICS_FEATURE_NAMES = [
    'static_mass_kg',
    'f_dyn_N',
    'm_eff_kg',
    'lever_arm_m',
    'tau_dyn_Nm',
    'p_mech_W',
    'p_palm_kPa',
    'trunk_deg',
]

PHYSICS_WEIGHTS = {
    'torque': 0.30,
    'dynamic_force': 0.25,
    'trunk': 0.15,
    'static_mass': 0.10,
    'power': 0.10,
    'palm_pressure': 0.10,
}


def compute_density_volume_mass(
    rho: float | None = None,
    length_m: float | None = None,
    width_m: float | None = None,
    height_m: float | None = None,
    mass_override_kg: float | None = None,
) -> dict:
    """Factor 1: Static Mass & Weight via Density-Volume Formulation."""
    if rho is not None and length_m is not None and width_m is not None and height_m is not None:
        r = max(0.0, float(rho))
        l_m = max(0.0, float(length_m))
        w_m = max(0.0, float(width_m))
        h_m = max(0.0, float(height_m))
        vol = l_m * w_m * h_m
        mass = r * vol
        w_static = mass * GRAVITY
        p_base = (r * GRAVITY * h_m) if (l_m > 0 and w_m > 0) else 0.0
        return {
            'rho': round(r, 2),
            'volume_m3': round(vol, 5),
            'mass_kg': round(mass, 3),
            'w_static_N': round(w_static, 2),
            'p_base_Pa': round(p_base, 2),
        }

    mass = max(0.0, float(mass_override_kg or 0.0))
    return {
        'rho': 0.0,
        'volume_m3': 0.0,
        'mass_kg': round(mass, 3),
        'w_static_N': round(mass * GRAVITY, 2),
        'p_base_Pa': 0.0,
    }


def risk_band_from_score(score: float) -> str:
    if score < 35.0:
        return 'Safe'
    if score < 65.0:
        return 'Warning'
    return 'High Risk'


def compute_physics_sequence(
    pts15: np.ndarray,
    weights_kg: float | np.ndarray,
    times_s: np.ndarray | None = None,
    dt_default: float = 0.1,
    alpha: float = 0.35,
    valid_mask: np.ndarray | None = None,
    segment_ids: np.ndarray | None = None,
) -> dict:
    """
    Compute strictly causal physics-based biomechanical risk metrics on (T, 15, 3) Y-up joints.

    15-joint schema:
      0:nose, 1:l_sh, 2:r_sh, 3:l_el, 4:r_el, 5:l_wr, 6:r_wr,
      7:l_hip, 8:r_hip, 9:l_kn, 10:r_kn, 11:l_an, 12:r_an, 13:l_ft, 14:r_ft
    """
    pts = np.asarray(pts15, dtype=np.float64)
    n = len(pts)
    if np.ndim(weights_kg) == 0:
        m_arr = np.full(n, max(0.0, float(weights_kg)), dtype=np.float64)
    else:
        m_arr = np.maximum(0.0, np.asarray(weights_kg, dtype=np.float64))

    if times_s is None:
        t = np.arange(n, dtype=np.float64) * float(dt_default)
    else:
        t = np.asarray(times_s, dtype=np.float64)

    ok_arr = np.ones(n, dtype=bool) if valid_mask is None else np.asarray(valid_mask, dtype=bool)

    wr_mid = 0.5 * (pts[:, 5, :] + pts[:, 6, :])
    hp_mid = 0.5 * (pts[:, 7, :] + pts[:, 8, :])
    sh_mid = 0.5 * (pts[:, 1, :] + pts[:, 2, :])
    an_mid = 0.5 * (pts[:, 11, :] + pts[:, 12, :])

    # Causal EMA smoothing (alpha = 0.35) resetting cleanly across gaps > 0.30s or invalid segments
    wr_ema = wr_mid.copy()
    hp_ema = hp_mid.copy()
    vy = np.zeros(n, dtype=np.float64)
    vy_ema = np.zeros(n, dtype=np.float64)
    ay = np.zeros(n, dtype=np.float64)

    for i in range(1, n):
        dt = float(t[i] - t[i - 1])
        same_seg = segment_ids is None or segment_ids[i] == segment_ids[i - 1]
        if not (same_seg and ok_arr[i] and ok_arr[i - 1] and 1e-4 < dt <= 0.30):
            wr_ema[i] = wr_mid[i]
            hp_ema[i] = hp_mid[i]
            vy[i] = 0.0
            vy_ema[i] = 0.0
            ay[i] = 0.0
            continue

        wr_ema[i] = alpha * wr_mid[i] + (1.0 - alpha) * wr_ema[i - 1]
        hp_ema[i] = alpha * hp_mid[i] + (1.0 - alpha) * hp_ema[i - 1]
        vy[i] = (wr_ema[i, 1] - wr_ema[i - 1, 1]) / dt
        vy_ema[i] = alpha * vy[i] + (1.0 - alpha) * vy_ema[i - 1]
        ay[i] = float(np.clip((vy_ema[i] - vy_ema[i - 1]) / dt, -6.0, 6.0))

    # Factor 2: Newton's 2nd Law
    w_static = m_arr * GRAVITY
    f_dyn = np.maximum(0.0, m_arr * (GRAVITY + ay))
    m_eff = f_dyn / GRAVITY

    # Factor 3: Lever Equilibrium at Lumbar L5/S1
    r_m = np.clip(
        np.hypot(wr_ema[:, 0] - hp_ema[:, 0], wr_ema[:, 2] - hp_ema[:, 2]),
        0.15,
        0.85,
    )
    tau_static = w_static * r_m
    tau_dyn = f_dyn * r_m
    f_muscle = tau_dyn / ERECTOR_SPINAE_ARM_M

    # Factor 4: Work-Energy Theorem
    h_m = np.clip(wr_mid[:, 1] - an_mid[:, 1], 0.05, 1.80)
    e_pot = m_arr * GRAVITY * h_m
    e_kin = 0.5 * m_arr * (vy ** 2)
    v_up = np.maximum(0.0, vy)
    p_mech = np.maximum(0.0, f_dyn * v_up)

    # Factor 5: Palm Contact Pressure & 3D Trunk Inclination
    p_palm_pa = f_dyn / PALM_AREA_M2
    p_palm_kpa = p_palm_pa / 1000.0
    trunk_vec = sh_mid - hp_mid
    trunk_norm = np.linalg.norm(trunk_vec, axis=1) + 1e-8
    trunk_deg = np.degrees(np.arccos(np.clip(trunk_vec[:, 1] / trunk_norm, -1.0, 1.0)))

    # Unified Compact Physics-Driven Risk Score (Eq. 16) + per-term decomposition
    load_gate = (m_arr > 0.1).astype(np.float64)
    c_mass = 10.0 * (m_arr / NIOSH_LOAD_CONSTANT_KG)
    c_dyn = 25.0 * (f_dyn / NIOSH_LIMIT_N)
    c_torque = 30.0 * (tau_dyn / LUMBAR_TORQUE_LIMIT_NM)
    c_power = 10.0 * (p_mech / LIFT_POWER_LIMIT_W)
    c_palm = 10.0 * (p_palm_pa / PALM_PRESSURE_LIMIT_PA)
    c_trunk = 15.0 * (trunk_deg / TRUNK_LIMIT_DEG) * load_gate

    raw_score = c_mass + c_dyn + c_torque + c_power + c_palm + c_trunk
    score = 100.0 * np.clip(raw_score / 100.0, 0.0, 1.0)

    bands = [risk_band_from_score(float(s)) if ok_arr[i] else 'Occluded' for i, s in enumerate(score)]

    # 8 physics-derived features used by Causal Physics-Informed ST-GCN (Section 1.9.2)
    features_8 = np.stack(
        [m_arr, f_dyn, m_eff, r_m, tau_dyn, p_mech, p_palm_kpa, trunk_deg],
        axis=1,
    ).astype(np.float32)

    return {
        'm_kg': np.round(m_arr, 2),
        'w_static_N': np.round(w_static, 2),
        'vy_m_s': np.round(vy, 3),
        'ay_m_s2': np.round(ay, 3),
        'f_dyn_N': np.round(f_dyn, 2),
        'm_eff_kg': np.round(m_eff, 2),
        'r_m': np.round(r_m, 3),
        'tau_static_Nm': np.round(tau_static, 2),
        'tau_dyn_Nm': np.round(tau_dyn, 2),
        'f_muscle_N': np.round(f_muscle, 1),
        'h_m': np.round(h_m, 3),
        'e_pot_J': np.round(e_pot, 2),
        'e_kin_J': np.round(e_kin, 2),
        'p_mech_W': np.round(p_mech, 2),
        'p_palm_kPa': np.round(p_palm_kpa, 2),
        'trunk_deg': np.round(trunk_deg, 1),
        'score': np.round(score, 2),
        'band': bands,
        'contrib_torque': np.round(c_torque, 2),
        'contrib_dyn': np.round(c_dyn, 2),
        'contrib_trunk': np.round(c_trunk, 2),
        'contrib_mass': np.round(c_mass, 2),
        'contrib_power': np.round(c_power, 2),
        'contrib_palm': np.round(c_palm, 2),
        'features_8': features_8,
    }
