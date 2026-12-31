"""
ErgoLift Raw CCTV Pose Preprocessing, Biomechanics & Benchmark Pipeline (Stages 1-4).

Processes `samples/raw_cctv_worker_pose_data.csv`:
  Stage 1: Raw CSV dataset audit (NaNs, occlusions, mixed 25/30 FPS, timestamp gaps > 0.30s)
  Stage 2: Drop failed pose frames -> split continuous spans (>0.30s gap) ->
           uniform 10 Hz resampling -> Savitzky-Golay denoising (win=7, poly=2) ->
           essential-joint occlusion gate (vis >= 0.50) -> mid-hip root-centering
  Stage 3: 3D biomechanical angles, wrist/spine velocities, lift phase, NIOSH RWL & LI,
           REBA load/shock adjustment, and posture deviation alerts
  Stage 4: Weight-Aware ST-GCN v5 evaluation on cleaned 10 Hz spans + audit JSON export
"""

from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.signal import savgol_filter

import physics_engine as pe

BASE = Path(__file__).resolve().parent
DEFAULT_CSV_PATH = BASE / 'samples' / 'raw_cctv_worker_pose_data.csv'

JOINTS_15 = [
    'nose', 'l_shoulder', 'r_shoulder', 'l_elbow', 'r_elbow',
    'l_wrist', 'r_wrist', 'l_hip', 'r_hip', 'l_knee', 'r_knee',
    'l_ankle', 'r_ankle', 'l_foot', 'r_foot',
]

ESSENTIAL_VIS_COLS = [
    'l_shoulder_vis', 'r_shoulder_vis', 'l_hip_vis', 'r_hip_vis',
    'l_wrist_vis', 'r_wrist_vis', 'l_knee_vis', 'r_knee_vis',
    'l_ankle_vis', 'r_ankle_vis',
]

COORD_COLS = [f'{j}_{ax}' for j in JOINTS_15 for ax in ('x', 'y', 'z')]
VIS_COLS = [f'{j}_vis' for j in JOINTS_15]
META_COLS = [
    'video_id', 'camera_id', 'worker_id', 'worker_height_cm',
    'object_weight_kg', 'lifts_per_min', 'coupling_quality',
]

TARGET_HZ = 10.0
DT = 1.0 / TARGET_HZ
GAP_THRESHOLD_S = 0.30
VIS_THRESHOLD = 0.50

COUPLING_MAP = {'Good': 1.00, 'Fair': 0.95, 'Poor': 0.90}

VIDEO_DESCRIPTIONS = {
    'VID_01': 'Safe squat lifts (bending knees, straighter back)',
    'VID_02': 'Heavy stoop lifts (bending back with straight knees)',
    'VID_03': 'Asymmetric twisting lifts + 1 dropped-frame gap',
    'VID_04': 'Heavy, jerky stoop lifts with poor grip',
    'VID_05': 'Empty walking / idle baseline (no load)',
    'VID_06': 'Lifting with occluded lower body/wrists + 1 frame gap',
}


def _vec(df: pd.DataFrame, joint: str) -> np.ndarray:
    return df[[f'{joint}_x', f'{joint}_y', f'{joint}_z']].to_numpy(dtype=np.float64)


def _angle_between(v1: np.ndarray, v2: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    n1 = np.linalg.norm(v1, axis=1, keepdims=True)
    n2 = np.linalg.norm(v2, axis=1, keepdims=True)
    cos_a = np.sum(v1 * v2, axis=1) / (n1[:, 0] * n2[:, 0] + eps)
    return np.degrees(np.arccos(np.clip(cos_a, -1.0, 1.0)))


def audit_raw_dataframe(df_raw: pd.DataFrame) -> dict:
    """Stage 1: Audit raw CCTV 3D pose CSV for NaNs, occlusions, FPS mix, and frame-drop gaps."""
    nan_mask = df_raw['nose_x'].isna()
    occ_mask = (~nan_mask) & (df_raw[ESSENTIAL_VIS_COLS].min(axis=1) < VIS_THRESHOLD)

    per_video = []
    for vid, grp in df_raw.groupby('video_id', sort=True):
        grp = grp.sort_values('timestamp_s')
        dt = grp['timestamp_s'].diff()
        n_gaps = int((dt > GAP_THRESHOLD_S).sum())
        max_gap = float(dt.max()) if len(dt) > 1 else 0.0
        n_nan = int(grp['nose_x'].isna().sum())
        n_occ = int(((~grp['nose_x'].isna()) & (grp[ESSENTIAL_VIS_COLS].min(axis=1) < VIS_THRESHOLD)).sum())
        per_video.append({
            'video_id': str(vid),
            'camera_id': str(grp['camera_id'].iloc[0]),
            'worker_id': str(grp['worker_id'].iloc[0]),
            'native_fps': int(grp['native_fps'].iloc[0]),
            'weight_kg': float(grp['object_weight_kg'].iloc[0]),
            'lifts_per_min': float(grp['lifts_per_min'].iloc[0]),
            'coupling': str(grp['coupling_quality'].iloc[0]),
            'raw_frames': int(len(grp)),
            'duration_s': round(float(grp['timestamp_s'].max() - grp['timestamp_s'].min()), 2),
            'nan_rows': n_nan,
            'occluded_rows': n_occ,
            'gaps_gt_03s': n_gaps,
            'max_gap_s': round(max_gap, 3),
            'notes': VIDEO_DESCRIPTIONS.get(str(vid), ''),
        })

    return {
        'raw_frames_total': int(len(df_raw)),
        'raw_columns': int(df_raw.shape[1]),
        'videos_count': int(df_raw['video_id'].nunique()),
        'workers': sorted(df_raw['worker_id'].astype(str).unique().tolist()),
        'cameras': sorted(df_raw['camera_id'].astype(str).unique().tolist()),
        'native_fps_values': sorted(int(x) for x in df_raw['native_fps'].unique()),
        'nan_rows_total': int(nan_mask.sum()),
        'occluded_rows_total': int(occ_mask.sum()),
        'gaps_total': int(sum(r['gaps_gt_03s'] for r in per_video)),
        'per_video': per_video,
    }


def preprocess_to_10hz(df_raw: pd.DataFrame) -> pd.DataFrame:
    """Stage 2: Drop NaNs, split spans on gaps >0.30s, resample 10 Hz, SavGol denoise, gate occlusion, root-center."""
    clean_spans = []
    span_counter = 0

    for vid, grp in df_raw.groupby('video_id', sort=True):
        grp = grp.sort_values('timestamp_s').dropna(subset=COORD_COLS).reset_index(drop=True)
        if len(grp) < 2:
            continue

        gap_flags = grp['timestamp_s'].diff().fillna(0.0) > GAP_THRESHOLD_S
        grp['local_span'] = gap_flags.cumsum()

        for _, sp in grp.groupby('local_span'):
            t_raw = sp['timestamp_s'].to_numpy(dtype=np.float64)
            t_start, t_end = float(t_raw[0]), float(t_raw[-1])
            if (t_end - t_start) < 0.50:
                continue

            t_grid = np.arange(t_start, t_end + 1e-9, DT)
            span_data = {
                'span_id': f'{vid}_S{span_counter:02d}',
                'frame_10hz_idx': np.arange(len(t_grid)),
                'timestamp_s': np.round(t_grid, 3),
            }
            span_counter += 1

            for mc in META_COLS:
                span_data[mc] = sp[mc].iloc[0]

            for col in COORD_COLS + VIS_COLS:
                span_data[col] = np.interp(t_grid, t_raw, sp[col].to_numpy(dtype=np.float64))

            df_sp = pd.DataFrame(span_data)

            win = 7 if len(df_sp) >= 7 else (len(df_sp) if len(df_sp) % 2 == 1 else len(df_sp) - 1)
            if win >= 5:
                for col in COORD_COLS:
                    df_sp[col] = savgol_filter(df_sp[col].to_numpy(), window_length=win, polyorder=2)

            df_sp['min_essential_vis'] = df_sp[ESSENTIAL_VIS_COLS].min(axis=1).round(3)
            df_sp['is_valid_frame'] = df_sp['min_essential_vis'] >= VIS_THRESHOLD

            mid_hip_x = 0.5 * (df_sp['l_hip_x'] + df_sp['r_hip_x'])
            mid_hip_y = 0.5 * (df_sp['l_hip_y'] + df_sp['r_hip_y'])
            mid_hip_z = 0.5 * (df_sp['l_hip_z'] + df_sp['r_hip_z'])

            for j in JOINTS_15:
                df_sp[f'{j}_x'] = (df_sp[f'{j}_x'] - mid_hip_x).round(4)
                df_sp[f'{j}_y'] = (df_sp[f'{j}_y'] - mid_hip_y).round(4)
                df_sp[f'{j}_z'] = (df_sp[f'{j}_z'] - mid_hip_z).round(4)

            clean_spans.append(df_sp)

    return pd.concat(clean_spans, ignore_index=True)


def extract_biomechanics_and_benchmark(df_clean: pd.DataFrame) -> pd.DataFrame:
    """Stages 3 & 4: Compute joint angles, speeds, NIOSH RWL/LI, REBA load/shock adjustment, and alerts."""
    df = df_clean.copy()

    l_sh, r_sh = _vec(df, 'l_shoulder'), _vec(df, 'r_shoulder')
    l_el, r_el = _vec(df, 'l_elbow'), _vec(df, 'r_elbow')
    l_wr, r_wr = _vec(df, 'l_wrist'), _vec(df, 'r_wrist')
    l_hp, r_hp = _vec(df, 'l_hip'), _vec(df, 'r_hip')
    l_kn, r_kn = _vec(df, 'l_knee'), _vec(df, 'r_knee')
    l_ak, r_ak = _vec(df, 'l_ankle'), _vec(df, 'r_ankle')

    mid_sh = 0.5 * (l_sh + r_sh)
    mid_hp = 0.5 * (l_hp + r_hp)
    mid_wr = 0.5 * (l_wr + r_wr)
    mid_ak = 0.5 * (l_ak + r_ak)

    spine_vec = mid_sh - mid_hp
    vertical_up = np.tile(np.array([0.0, 1.0, 0.0]), (len(df), 1))
    trunk_deg = _angle_between(spine_vec, vertical_up)

    l_knee_flex = 180.0 - _angle_between(l_hp - l_kn, l_ak - l_kn)
    r_knee_flex = 180.0 - _angle_between(r_hp - r_kn, r_ak - r_kn)
    knee_deg = 0.5 * (l_knee_flex + r_knee_flex)

    l_elbow_ang = _angle_between(l_sh - l_el, l_wr - l_el)
    r_elbow_ang = _angle_between(r_sh - r_el, r_wr - r_el)
    elbow_deg = 0.5 * (l_elbow_ang + r_elbow_ang)

    sh_xz = (r_sh - l_sh)[:, [0, 2]]
    hp_xz = (r_hp - l_hp)[:, [0, 2]]
    sh_az = np.degrees(np.arctan2(sh_xz[:, 1], sh_xz[:, 0]))
    hp_az = np.degrees(np.arctan2(hp_xz[:, 1], hp_xz[:, 0]))
    twist_deg = np.abs((sh_az - hp_az + 180.0) % 360.0 - 180.0)

    df['trunk_inclination_deg'] = np.round(trunk_deg, 1)
    df['knee_flexion_deg'] = np.round(knee_deg, 1)
    df['elbow_angle_deg'] = np.round(elbow_deg, 1)
    df['torso_twist_deg'] = np.round(twist_deg, 1)

    df['wrist_mid_x'] = mid_wr[:, 0]
    df['wrist_mid_y'] = mid_wr[:, 1]
    df['wrist_mid_z'] = mid_wr[:, 2]
    df['mid_sh_y'] = mid_sh[:, 1]

    spine_speed = np.zeros(len(df), dtype=np.float64)
    wrist_speed = np.zeros(len(df), dtype=np.float64)
    for _, idx in df.groupby('span_id').groups.items():
        idx_arr = np.sort(np.asarray(list(idx)))
        if len(idx_arr) < 2:
            continue
        wm = mid_wr[idx_arr]
        sh = mid_sh[idx_arr]
        wrist_speed[idx_arr[1:]] = np.linalg.norm(np.diff(wm, axis=0), axis=1) / DT
        spine_speed[idx_arr[1:]] = np.linalg.norm(np.diff(sh, axis=0), axis=1) / DT

    df['spine_speed_m_s'] = np.round(spine_speed, 3)
    df['wrist_speed_m_s'] = np.round(wrist_speed, 3)

    h_cm = np.clip(np.hypot(mid_wr[:, 0] - mid_ak[:, 0], mid_wr[:, 2] - mid_ak[:, 2]) * 100.0, 25.0, 63.0)
    v_cm = np.clip((mid_wr[:, 1] - mid_ak[:, 1]) * 100.0, 0.0, 175.0)
    df['H_reach_cm'] = np.round(h_cm, 1)
    df['V_height_cm'] = np.round(v_cm, 1)

    is_loaded = df['object_weight_kg'] > 0.0
    is_bent_or_low = (df['trunk_inclination_deg'] > 15.0) | (df['knee_flexion_deg'] > 22.0) | (df['V_height_cm'] < 85.0)
    df['lift_phase'] = np.where(is_loaded & is_bent_or_low, 'Active_Lift', 'Idle')

    hm = np.minimum(1.0, 25.0 / df['H_reach_cm'])
    vm = np.maximum(0.0, 1.0 - 0.003 * np.abs(df['V_height_cm'] - 75.0))
    am = np.maximum(0.0, 1.0 - 0.0032 * np.minimum(135.0, df['torso_twist_deg']))
    fm = np.select(
        [df['lifts_per_min'] <= 0.2, df['lifts_per_min'] <= 1.0, df['lifts_per_min'] <= 2.0, df['lifts_per_min'] <= 5.0],
        [1.0, 0.94, 0.91, 0.84],
        default=0.75,
    )
    cm = df['coupling_quality'].map(COUPLING_MAP).fillna(0.95)
    dm = np.where(df['trunk_inclination_deg'] > 35.0, 0.85, 1.0)

    df['RWL_kg'] = np.round(23.0 * hm * vm * dm * am * fm * cm, 2)
    df['Lifting_Index_LI'] = np.where(
        (df['lift_phase'] == 'Active_Lift') & (df['RWL_kg'] > 0),
        np.round(df['object_weight_kg'] / df['RWL_kg'], 2),
        0.0,
    )

    reba_load = np.where(
        df['lift_phase'] == 'Idle',
        0,
        np.where(df['object_weight_kg'] > 10.0, 2, np.where(df['object_weight_kg'] >= 5.0, 1, 0)),
    )
    reba_shock = np.where((df['lift_phase'] == 'Active_Lift') & (df['wrist_speed_m_s'] > 1.5), 1, 0)
    df['REBA_Load_Shock_Adj'] = reba_load + reba_shock

    stoop = (df['trunk_inclination_deg'] > 45.0) & (df['knee_flexion_deg'] < 30.0) & (df['object_weight_kg'] >= 5.0)
    twist_viol = (df['torso_twist_deg'] > 30.0) & (df['object_weight_kg'] >= 5.0) & (df['lift_phase'] == 'Active_Lift')
    jerk_viol = (df['wrist_speed_m_s'] > 1.5) & (df['object_weight_kg'] >= 5.0) & (df['lift_phase'] == 'Active_Lift')

    risk = np.full(len(df), 'Safe', dtype=object)
    warn_mask = (df['Lifting_Index_LI'] > 1.0) | ((df['trunk_inclination_deg'] > 35.0) & (df['object_weight_kg'] >= 5.0)) | jerk_viol
    high_mask = (df['Lifting_Index_LI'] > 1.5) | stoop | twist_viol
    risk = np.where(warn_mask, 'Warning', risk)
    risk = np.where(high_mask, 'High Risk', risk)
    risk = np.where(~df['is_valid_frame'], 'Occluded', risk)
    df['Risk_Level'] = risk

    alerts = []
    for i in range(len(df)):
        if not df['is_valid_frame'].iloc[i]:
            alerts.append('Suppressed: Joint Occluded (vis < 0.5)')
        elif high_mask.iloc[i]:
            if stoop.iloc[i]:
                alerts.append('Stoop Lift Violation (Trunk > 45 deg, Knee < 30 deg) Under Load')
            elif twist_viol.iloc[i]:
                alerts.append('Asymmetric Torso Twist (> 30 deg) Under Load')
            else:
                alerts.append(f"NIOSH LI Exceeded ({df['Lifting_Index_LI'].iloc[i]:.2f} > 1.5)")
        elif warn_mask.iloc[i]:
            if jerk_viol.iloc[i]:
                alerts.append('Rapid / Jerky Lift Velocity Under Load')
            else:
                alerts.append('Moderate NIOSH / Posture Deviation')
        else:
            alerts.append('Within ergonomic benchmark')
    df['Violation_Report'] = alerts
    return df


def build_full_pipeline_audit(csv_path: Path = DEFAULT_CSV_PATH, evaluate_v5: bool = True) -> dict:
    """Run Stages 1-4 + Weight-Aware ST-GCN v5 verification on raw_cctv_worker_pose_data.csv."""
    df_raw = pd.read_csv(csv_path)
    raw_audit = audit_raw_dataframe(df_raw)
    df_clean = preprocess_to_10hz(df_raw)
    df_feat = extract_biomechanics_and_benchmark(df_clean)

    v5_infer_fn = None
    phys_infer_fn = None
    if evaluate_v5:
        import inference as v5_inf
        v5_infer_fn = v5_inf.infer_v5_sequence
        phys_infer_fn = v5_inf.infer_physics_sequence

    # Compute raw-frame Part II mechanical & physics verification per video (Tables 2-5)
    raw_physics_by_vid = {}
    for vid, grp in df_raw.groupby('video_id', sort=True):
        grp_ok = grp.sort_values('timestamp_s').dropna(subset=COORD_COLS).reset_index(drop=True)
        if len(grp_ok) < 2:
            continue
        pts_raw = np.stack([grp_ok[[f'{j}_x', f'{j}_y', f'{j}_z']].to_numpy(dtype=np.float32) for j in JOINTS_15], axis=1)
        t_raw = grp_ok['timestamp_s'].to_numpy(dtype=np.float64)
        dv_spec = pe.VIDEO_DENSITY_PRESETS.get(str(vid), {'rho': 0.0, 'V': 0.0, 'm': float(grp_ok['object_weight_kg'].iloc[0])})
        mass_kg = float(dv_spec.get('m', grp_ok['object_weight_kg'].iloc[0]))
        phys_raw = pe.compute_physics_sequence(pts_raw, mass_kg, times_s=t_raw)
        raw_physics_by_vid[str(vid)] = {
            'video_id': str(vid),
            'rho': float(dv_spec['rho']),
            'volume_m3': float(dv_spec['V']),
            'static_mass_kg': round(mass_kg, 2),
            'static_weight_N': round(mass_kg * pe.GRAVITY, 2),
            'max_ay_m_s2': round(float(phys_raw['ay_m_s2'].max()), 2),
            'peak_f_dyn_N': round(float(phys_raw['f_dyn_N'].max()), 2),
            'peak_m_eff_kg': round(float(phys_raw['m_eff_kg'].max()), 2),
            'avg_r_m': round(float(phys_raw['r_m'].mean()), 2),
            'peak_tau_static_Nm': round(float(phys_raw['tau_static_Nm'].max()), 2),
            'peak_tau_dyn_Nm': round(float(phys_raw['tau_dyn_Nm'].max()), 2),
            'max_e_pot_J': round(float(phys_raw['e_pot_J'].max()), 2),
            'peak_p_mech_W': round(float(phys_raw['p_mech_W'].max()), 2),
            'peak_p_palm_kPa': round(float(phys_raw['p_palm_kPa'].max()), 2),
            'max_trunk_deg': round(float(phys_raw['trunk_deg'].max()), 1),
            'peak_compact_risk': round(float(phys_raw['score'].max()), 1),
        }

    span_rows = []
    for (vid, span_id), grp in df_feat.groupby(['video_id', 'span_id'], sort=True):
        grp = grp.sort_values('timestamp_s')
        valid_mask = grp['is_valid_frame'].to_numpy(dtype=bool)
        v5_acc = None
        v5_mae = None
        phys_acc = None
        phys_mae = None
        if v5_infer_fn is not None and len(grp) >= 2:
            pts = np.stack([grp[[f'{j}_x', f'{j}_y', f'{j}_z']].to_numpy(dtype=np.float32) for j in JOINTS_15], axis=1)
            weights = grp['object_weight_kg'].to_numpy(dtype=np.float32)
            times_sp = grp['timestamp_s'].to_numpy(dtype=np.float64)
            li_ai, risk_ai, _ = v5_infer_fn(pts, weights, dt=DT)
            phys_sp = phys_infer_fn(pts, weights, times_s=times_sp, dt=DT, valid_mask=valid_mask)
            if valid_mask.any():
                bench_li = grp['Lifting_Index_LI'].to_numpy(dtype=np.float32)[valid_mask]
                bench_risk = grp['Risk_Level'].to_numpy()[valid_mask]
                ai_li_v = li_ai[valid_mask]
                ai_risk_v = np.asarray(risk_ai)[valid_mask]
                v5_mae = round(float(np.mean(np.abs(ai_li_v - bench_li))), 3)
                v5_acc = round(float(np.mean(ai_risk_v == bench_risk) * 100.0), 1)
                p_true_s = phys_sp['score'][valid_mask]
                p_ai_s = phys_sp['phys_ai_score'][valid_mask]
                p_true_b = np.asarray(phys_sp['band'])[valid_mask]
                p_ai_b = np.asarray(phys_sp['phys_ai_band'])[valid_mask]
                phys_mae = round(float(np.mean(np.abs(p_ai_s - p_true_s))), 2)
                phys_acc = round(float(np.mean(p_ai_b == p_true_b) * 100.0), 1)

        span_rows.append({
            'video_id': str(vid),
            'span_id': str(span_id),
            'frames_10hz': int(len(grp)),
            'start_s': float(grp['timestamp_s'].min()),
            'end_s': float(grp['timestamp_s'].max()),
            'valid_frames': int(valid_mask.sum()),
            'occluded_frames': int((~valid_mask).sum()),
            'active_lift_frames': int((grp['lift_phase'] == 'Active_Lift').sum()),
            'peak_li_bench': round(float(grp.loc[valid_mask, 'Lifting_Index_LI'].max()), 2) if valid_mask.any() else 0.0,
            'v5_risk_match_pct': v5_acc,
            'v5_li_mae': v5_mae,
            'phys_risk_acc_pct': phys_acc,
            'phys_score_mae': phys_mae,
        })

    # Attach 10 Hz summary fields + physics metrics back onto per_video rows
    for row in raw_audit['per_video']:
        v_spans = [s for s in span_rows if s['video_id'] == row['video_id']]
        row['spans_10hz'] = len(v_spans)
        row['frames_10hz'] = int(sum(s['frames_10hz'] for s in v_spans))
        row['valid_10hz'] = int(sum(s['valid_frames'] for s in v_spans))
        row['occluded_10hz'] = int(sum(s['occluded_frames'] for s in v_spans))
        row['peak_li_bench'] = max((s['peak_li_bench'] for s in v_spans), default=0.0)
        accs = [s['v5_risk_match_pct'] for s in v_spans if s['v5_risk_match_pct'] is not None]
        maes = [s['v5_li_mae'] for s in v_spans if s['v5_li_mae'] is not None]
        paccs = [s['phys_risk_acc_pct'] for s in v_spans if s['phys_risk_acc_pct'] is not None]
        pmaes = [s['phys_score_mae'] for s in v_spans if s['phys_score_mae'] is not None]
        row['v5_risk_match_pct'] = round(float(np.mean(accs)), 1) if accs else None
        row['v5_li_mae'] = round(float(np.mean(maes)), 3) if maes else None
        row['phys_risk_acc_pct'] = round(float(np.mean(paccs)), 1) if paccs else None
        row['phys_score_mae'] = round(float(np.mean(pmaes)), 2) if pmaes else None
        if row['video_id'] in raw_physics_by_vid:
            row['physics'] = raw_physics_by_vid[row['video_id']]

    return {
        **raw_audit,
        'stage2': {
            'target_hz': TARGET_HZ,
            'gap_threshold_s': GAP_THRESHOLD_S,
            'vis_threshold': VIS_THRESHOLD,
            'total_10hz_frames': int(len(df_feat)),
            'continuous_spans': int(df_feat['span_id'].nunique()),
            'valid_10hz_frames': int(df_feat['is_valid_frame'].sum()),
            'occluded_10hz_frames': int((~df_feat['is_valid_frame']).sum()),
            'remaining_nans': int(df_feat[COORD_COLS].isna().sum().sum()),
            'root_centered': True,
            'savgol_window': 7,
            'savgol_polyorder': 2,
        },
        'spans': span_rows,
    }


if __name__ == '__main__':
    audit = build_full_pipeline_audit(DEFAULT_CSV_PATH, evaluate_v5=True)
    for out_path in (
        BASE / 'model' / 'raw_cctv_audit.json',
        BASE.parent / 'frontend' / 'public' / 'offline' / 'raw_cctv_audit.json',
    ):
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(audit, indent=2), encoding='utf-8')
    print(json.dumps({k: v for k, v in audit.items() if k not in ('per_video', 'spans')}, indent=2))
    print('Spans exported:', len(audit['spans']))
