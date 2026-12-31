import { createCausalKinematicsState, stepCausalPhysicsFrame } from './physics';

export const JOINTS_15 = [
  'nose',
  'l_shoulder',
  'r_shoulder',
  'l_elbow',
  'r_elbow',
  'l_wrist',
  'r_wrist',
  'l_hip',
  'r_hip',
  'l_knee',
  'r_knee',
  'l_ankle',
  'r_ankle',
  'l_foot',
  'r_foot',
];

export const MP_TO_15 = [0, 11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28, 31, 32];

// Kinect v2 25-joint order -> 15-joint ergonomic rig
export const KINECT_TO_15 = [3, 4, 8, 5, 9, 6, 10, 12, 16, 13, 17, 14, 18, 15, 19];

export const BONES_15 = [
  [0, 1], [0, 2], [1, 2],
  [1, 3], [3, 5],
  [2, 4], [4, 6],
  [1, 7], [2, 8], [7, 8],
  [7, 9], [9, 11], [11, 13],
  [8, 10], [10, 12], [12, 14],
];

// Essential joints for occlusion check in 15-joint rig (shoulders, wrists, hips, knees, ankles)
const ESSENTIAL_15 = [1, 2, 5, 6, 7, 8, 9, 10, 11, 12];
// Core upper-body + hips for webcam non-strict / seated mode
const CORE_UPPER_15 = [1, 2, 5, 6, 7, 8];

export function riskPalette(risk) {
  switch (risk) {
    case 'High Risk':
      return { stroke: '#ef4444', fg: '#cf222e', bg: '#ffebe9', border: '#ff818266', key: 'high' };
    case 'Warning':
      return { stroke: '#f59e0b', fg: '#9a6700', bg: '#fff8c5', border: '#d4a72c66', key: 'warn' };
    case 'Occluded':
      return { stroke: '#64748b', fg: '#57606a', bg: '#eaeef2', border: '#afb8c1', key: 'occ' };
    default:
      return { stroke: '#22c55e', fg: '#1a7f37', bg: '#dafbe1', border: '#4ac26b66', key: 'safe' };
  }
}

export function vecSub(a, b) {
  return [a.x - b.x, a.y - b.y, a.z - b.z];
}

export function angle3D(v1, v2) {
  const dot = v1[0] * v2[0] + v1[1] * v2[1] + v1[2] * v2[2];
  const n1 = Math.hypot(v1[0], v1[1], v1[2]);
  const n2 = Math.hypot(v2[0], v2[1], v2[2]);
  const denom = n1 * n2;
  if (!Number.isFinite(denom) || denom < 1e-8) return 0;
  return (Math.acos(Math.max(-1, Math.min(1, dot / denom))) * 180) / Math.PI;
}

function clamp(val, min, max) {
  return Math.max(min, Math.min(max, val));
}

function toPoint(raw) {
  if (!raw) return null;
  if (Array.isArray(raw)) {
    const [x, y, z] = raw;
    if (x == null || y == null || z == null) return null;
    if (!Number.isFinite(x) || !Number.isFinite(y) || !Number.isFinite(z)) return null;
    return { x, y, z };
  }
  if (!Number.isFinite(raw.x) || !Number.isFinite(raw.y) || !Number.isFinite(raw.z)) return null;
  return { x: raw.x, y: raw.y, z: raw.z };
}

/**
 * Extracts a normalized 15-joint 3D pose array + visibility array from either:
 * - Kinect 25-joint frame (world_joints or joints)
 * - MediaPipe 33-joint frame (world_joints or joints)
 */
export function extract15FromSource(sourceJoints, sourceVis, kind) {
  if (kind === 'replay15') {
    const pts = [];
    const vis = [];
    for (let i = 0; i < 15; i++) {
      const p = toPoint(sourceJoints?.[i]);
      const v = sourceVis?.[i] ?? (p ? 1 : 0);
      pts.push(p || { x: 0, y: 0, z: 0 });
      vis.push(p ? v : 0);
    }
    return { pts, vis };
  }
  const map = kind === 'kinect' ? KINECT_TO_15 : MP_TO_15;
  const pts = [];
  const vis = [];
  for (let i = 0; i < map.length; i++) {
    const idx = map[i];
    const p = toPoint(sourceJoints?.[idx]);
    const v = sourceVis?.[idx] ?? (p ? 1 : 0);
    pts.push(p || { x: 0, y: 0, z: 0 });
    vis.push(p ? v : 0);
  }
  return { pts, vis };
}

/**
 * Computes 15-joint weight-aware NIOSH + biomechanical posture metrics.
 * Works uniformly for both Kinect (yUp = true) and MediaPipe world landmarks (yUp = false).
 */
export function computeErgonomics({
  pts15,
  vis15,
  yUp = false,
  weightKg = 12,
  liftsPerMin = 2,
  gripQuality = 0.95,
  prevWristMid = null,
  dtSec = 0.1,
  timeSec = null,
  pBasePa = 0,
  physicsState = null,
  strictFullBody = true,
  autoWeightOnLift = false,
}) {
  const shouldersOk = Math.min(vis15[1] ?? 1, vis15[2] ?? 1) >= 0.45;
  const wrVisMax = Math.max(vis15[5] ?? 1, vis15[6] ?? 1);
  const hipsVisible = Math.min(vis15[7] ?? 1, vis15[8] ?? 1) >= 0.45;
  const minVis = Math.min(...ESSENTIAL_15.map((i) => vis15[i] ?? 1));
  const isValid = strictFullBody ? minVis >= 0.5 : (shouldersOk && wrVisMax >= 0.35);
  const lowerBodyVisible = Math.min(...[9, 10, 11, 12].map((i) => vis15[i] ?? 1)) >= 0.5;

  const mid = (a, b) => ({
    x: (a.x + b.x) / 2,
    y: (a.y + b.y) / 2,
    z: (a.z + b.z) / 2,
  });

  const midSh = mid(pts15[1], pts15[2]);
  const midHp = hipsVisible
    ? mid(pts15[7], pts15[8])
    : { x: midSh.x, y: midSh.y + (yUp ? -0.52 : 0.52), z: midSh.z };
  const midWr =
    (vis15[5] ?? 1) >= 0.35 && (vis15[6] ?? 1) >= 0.35
      ? mid(pts15[5], pts15[6])
      : (vis15[5] ?? 0) >= (vis15[6] ?? 0)
      ? pts15[5]
      : pts15[6];
  const midAn = lowerBodyVisible ? mid(pts15[11], pts15[12]) : midHp;

  const upVec = yUp ? [0, 1, 0] : [0, -1, 0];
  const trunk = angle3D(vecSub(midSh, midHp), upVec);

  const lKnee = 180 - angle3D(vecSub(pts15[7], pts15[9]), vecSub(pts15[11], pts15[9]));
  const rKnee = 180 - angle3D(vecSub(pts15[8], pts15[10]), vecSub(pts15[12], pts15[10]));
  const knee = lowerBodyVisible ? 0.5 * (lKnee + rKnee) : 0;

  const lElbow = angle3D(vecSub(pts15[1], pts15[3]), vecSub(pts15[5], pts15[3]));
  const rElbow = angle3D(vecSub(pts15[2], pts15[4]), vecSub(pts15[6], pts15[4]));
  const elbow = 0.5 * (lElbow + rElbow);

  const shXZ = [pts15[2].x - pts15[1].x, pts15[2].z - pts15[1].z];
  const hpXZ = [pts15[8].x - pts15[7].x, pts15[8].z - pts15[7].z];
  const shNorm = Math.hypot(shXZ[0], shXZ[1]);
  const hpNorm = Math.hypot(hpXZ[0], hpXZ[1]);
  const twistDot = shXZ[0] * hpXZ[0] + shXZ[1] * hpXZ[1];
  const twist =
    shNorm * hpNorm > 1e-8
      ? (Math.acos(Math.max(-1, Math.min(1, twistDot / (shNorm * hpNorm)))) * 180) / Math.PI
      : 0;

  let wristSpeed = 0;
  if (prevWristMid && dtSec > 0.02) {
    wristSpeed =
      Math.hypot(midWr.x - prevWristMid.x, midWr.y - prevWristMid.y, midWr.z - prevWristMid.z) / dtSec;
  }

  const configuredW = Number.isFinite(weightKg) ? Math.max(0, weightKg) : 0;
  const lpm = Number.isFinite(liftsPerMin) ? Math.max(0, liftsPerMin) : 0;
  const CM = Number.isFinite(gripQuality) ? gripQuality : 0.95;
  const FM = lpm <= 0 ? 1.0 : lpm <= 1 ? 0.94 : lpm <= 2 ? 0.91 : lpm <= 3 ? 0.88 : 0.84;

  const H = clamp(Math.hypot(midWr.x - midAn.x, midWr.z - midAn.z) * 100, 25, 63);
  const ankleOffsetCm = lowerBodyVisible ? 0 : 85;
  const rawV = (yUp ? (midWr.y - midAn.y) * 100 : (midAn.y - midWr.y) * 100) + ankleOffsetCm;
  const V = clamp(rawV, 0, 175);

  const wristSpanM = Math.hypot(pts15[5].x - pts15[6].x, pts15[5].z - pts15[6].z);
  const wrVisOk = (vis15[5] ?? 1) >= 0.45 && (vis15[6] ?? 1) >= 0.45;
  const wrAboveHips = yUp ? midWr.y > midHp.y - 0.05 : midWr.y < midHp.y + 0.05;
  const armReachOrCurl =
    wrVisOk &&
    ((elbow < 130 && wrAboveHips && wristSpanM < 0.5) ||
      (wristSpeed > 0.35 && elbow < 155));

  const liftPosture =
    trunk > 18 || knee > 24 || (lowerBodyVisible && V < 85) || armReachOrCurl;
  const W = autoWeightOnLift ? (liftPosture ? configuredW : 0) : configuredW;
  const phase = W > 0 && liftPosture ? 'Active_Lift' : 'Idle';

  const HM = Math.min(1, 25 / H);
  const VM = Math.max(0, 1 - 0.003 * Math.abs(V - 75));
  const AM = Math.max(0, 1 - 0.0032 * Math.min(135, twist));
  const DM = trunk > 35 ? 0.85 : 1.0;
  const rwl = isValid ? 23 * HM * VM * DM * AM * FM * CM : 0;
  const li = !isValid || phase === 'Idle' || W === 0 ? 0 : rwl > 0 ? W / rwl : 9.99;

  const stoop = trunk > 45 && knee < 30 && W >= 5;
  const twistViolation = twist > 30 && W >= 5 && phase !== 'Idle';
  const jerk = wristSpeed > 1.5 && W >= 5;
  const rebaAdj = !isValid || phase === 'Idle' ? 0 : (W > 10 ? 2 : W >= 5 ? 1 : 0) + (jerk ? 1 : 0);

  let risk = 'Safe';
  let alert = 'Within ergonomic benchmark';
  if (!isValid) {
    risk = 'Occluded';
    alert = 'Suppressed: Essential joint occluded (vis < 0.5)';
  } else if (li > 1.5 || stoop || twistViolation) {
    risk = 'High Risk';
    alert = stoop
      ? 'Stoop Lift Violation (Trunk > 45°, Knee < 30°) Under Load'
      : twistViolation
      ? 'Asymmetric Torso Twist (> 30°) Under Load'
      : `NIOSH LI Exceeded (${li.toFixed(2)} > 1.5): Load exceeds safe RWL`;
  } else if (li > 1.0 || (trunk > 35 && W >= 5) || jerk) {
    risk = 'Warning';
    alert = jerk ? 'Rapid / Jerky Lift Velocity Under Load' : 'Moderate NIOSH / Posture Deviation';
  }

  const checks = {
    backOk: trunk <= 35,
    kneeOk: !(trunk > 35 && knee < 30),
    twistOk: twist <= 20,
    loadOk: li <= 1.0,
  };

  let physics = null;
  if (physicsState) {
    const tVal = timeSec != null ? timeSec : (physicsState.lastTimeSec != null ? physicsState.lastTimeSec + dtSec : 0);
    physics = stepCausalPhysicsFrame(physicsState, {
      pts15,
      yUp,
      timeSec: tVal,
      massKg: W,
      trunkDeg: trunk,
      pBasePa,
      lowerBodyVisible,
      isValid,
    });
  }

  return {
    isValid,
    lowerBodyVisible,
    risk,
    alert,
    li,
    rwl,
    weight: W,
    configuredWeight: configuredW,
    rebaAdj,
    trunk,
    knee,
    twist,
    elbow,
    H,
    V,
    wristSpeed,
    phase,
    checks,
    midWr,
    midHp,
    physics,
  };
}

/**
 * Precomputes the full replay frame-by-frame biomechanical & NIOSH & Part II physics timeline.
 */
export function computeSeriesMetrics(recording, { weightKg, liftsPerMin, gripQuality, pBasePa = 0, autoWeightOnLift = true }) {
  if (!recording || !recording.times?.length) return [];
  const isYUp = recording.kind === 'kinect' || recording.kind === 'replay15';
  const isReplay15 = recording.kind === 'replay15';
  const worldSource = recording.world_joints || recording.joints;
  const physState = createCausalKinematicsState();
  let prevWristMid = null;
  let prevTime = null;

  return recording.times.map((t, i) => {
    const rawJoints = worldSource[i];
    const rawVis = recording.visibility[i];
    const { pts, vis } = extract15FromSource(rawJoints, rawVis, recording.kind);
    const dt = prevTime != null ? Math.max(0.02, t - prevTime) : 0.1;
    const recValid = isReplay15 ? recording.valid?.[i] !== false : undefined;
    const recPhase = isReplay15 ? recording.phases?.[i] : undefined;
    const frameMassInput = autoWeightOnLift && recPhase === 'Idle' ? 0 : weightKg;
    const ergo = computeErgonomics({
      pts15: pts,
      vis15: vis,
      yUp: isYUp,
      weightKg: frameMassInput,
      liftsPerMin,
      gripQuality,
      prevWristMid,
      dtSec: dt,
      timeSec: t,
      pBasePa,
      physicsState: physState,
      autoWeightOnLift: isReplay15 && recPhase ? false : autoWeightOnLift,
    });
    if (isReplay15) {
      ergo.configuredWeight = weightKg;
    }
    const isValid = recValid !== undefined ? recValid : ergo.isValid;
    if (isValid) {
      prevWristMid = ergo.midWr;
      prevTime = t;
    }

    const stgcnScore = recording.scores?.[i] ?? null;
    const stgcnBand = recording.bands?.[i] ?? null;
    const stgcnProb = recording.p_medium?.[i] ?? null;
    const v5Li = recording.v5_li?.[i] ?? null;
    const v5Risk = recording.v5_risk?.[i] ?? null;
    const v5Probs = recording.v5_probs?.[i] ?? null;
    const truth = recording.truth?.[i] ?? null;
    const backendGeom = recording.geometry?.[i] ?? null;
    const physSer = recording.physics_series;
    const physAiScore = physSer?.ai_score?.[i] ?? null;
    const physAiBand = physSer?.ai_band?.[i] ?? null;
    const physAiProbs = physSer?.ai_probs?.[i] ?? null;

    // Preserve authoritative backend geometry for replay15 or RGB without world landmarks
    const trunk = (isReplay15 || (!isYUp && !recording.world_joints)) && backendGeom?.trunk != null ? backendGeom.trunk : ergo.trunk;
    const knee = (isReplay15 || (!isYUp && !recording.world_joints)) && backendGeom?.knee != null ? backendGeom.knee : ergo.knee;
    const elbow = backendGeom?.elbow != null ? backendGeom.elbow : ergo.elbow;
    const twist = isReplay15 && backendGeom?.twist != null ? backendGeom.twist : ergo.twist;

    // Use backend-computed NIOSH benchmark when replay15 parameters match
    const useBackendBench = isReplay15 && Math.abs((recording.weight_kg ?? weightKg) - weightKg) < 0.05 && liftsPerMin === 2 && Math.abs(gripQuality - 0.95) < 0.01;
    const phase = isReplay15 && recording.phases?.[i] ? recording.phases[i] : ergo.phase;
    const li = !isValid ? 0 : (useBackendBench && recording.bench_li?.[i] != null ? recording.bench_li[i] : ergo.li);
    const rwl = !isValid ? 0 : (useBackendBench && recording.bench_rwl?.[i] != null ? recording.bench_rwl[i] : ergo.rwl);
    const risk = !isValid
      ? 'Occluded'
      : useBackendBench && recording.bench_risk?.[i]
      ? recording.bench_risk[i]
      : ergo.risk;
    const alert = !isValid
      ? (recording.alerts?.[i] || 'Suppressed: Essential joint occluded (vis < 0.5)')
      : (isReplay15 && recording.alerts?.[i] && useBackendBench ? recording.alerts[i] : ergo.alert);

    return {
      ...ergo,
      isValid,
      risk,
      alert,
      li,
      rwl,
      phase,
      trunk,
      knee,
      elbow,
      twist,
      t,
      stgcnScore,
      stgcnBand,
      stgcnProb,
      v5Li,
      v5Risk,
      v5Probs,
      physAiScore,
      physAiBand,
      physAiProbs,
      truth,
    };
  });
}

export function exportTimelineCsv(recording, series, params) {
  const header = [
    'time_s',
    'compact_physics_risk',
    'compact_physics_band',
    'physics_ai_score',
    'physics_ai_band',
    'niosh_risk',
    'niosh_li',
    'safe_rwl_kg',
    'load_kg',
    'm_eff_kg',
    'f_dyn_N',
    'lever_arm_r_m',
    'tau_dyn_Nm',
    'p_mech_W',
    'p_palm_kPa',
    'v5_ai_risk',
    'v5_ai_li',
    'stgcn_v4_reba',
    'published_reba',
    'trunk_deg',
    'knee_flexion_deg',
    'torso_twist_deg',
    'lift_phase',
  ].join(',');

  const rows = series.map((m) =>
    [
      m.t.toFixed(2),
      m.physics ? m.physics.compactScore.toFixed(2) : '',
      m.physics?.compactBand ?? '',
      m.physAiScore != null ? m.physAiScore.toFixed(2) : '',
      m.physAiBand ?? '',
      m.risk,
      m.li.toFixed(3),
      m.rwl.toFixed(2),
      params.weightKg,
      m.physics ? m.physics.mEffKg.toFixed(2) : '',
      m.physics ? m.physics.fDynN.toFixed(2) : '',
      m.physics ? m.physics.rM.toFixed(3) : '',
      m.physics ? m.physics.tauDynNm.toFixed(2) : '',
      m.physics ? m.physics.pMechW.toFixed(2) : '',
      m.physics ? m.physics.pPalmKpa.toFixed(2) : '',
      m.v5Risk ?? '',
      m.v5Li != null ? m.v5Li.toFixed(2) : '',
      m.stgcnScore != null ? m.stgcnScore.toFixed(3) : '',
      m.truth != null ? m.truth : '',
      m.trunk.toFixed(1),
      m.knee.toFixed(1),
      m.twist.toFixed(1),
      m.phase,
    ].join(',')
  );

  return [header, ...rows].join('\n');
}
