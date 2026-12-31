/**
 * Mechanical & Physics-Based Ergonomic Risk Engine (ErgoLift Part II).
 * Mirrors ErgoLift_Showcase/physics_engine.py for real-time 60 FPS browser
 * computation across both CCTV Replay and Live Webcam tracking.
 */

export const GRAVITY = 9.81;
export const NIOSH_LOAD_CONSTANT_KG = 23.0;
export const NIOSH_LIMIT_N = NIOSH_LOAD_CONSTANT_KG * GRAVITY; // 225.63 N
export const LUMBAR_TORQUE_LIMIT_NM = 150.0;
export const LIFT_POWER_LIMIT_W = 250.0;
export const PALM_AREA_M2 = 0.018; // 180 cm^2 two-hand adult contact area
export const PALM_PRESSURE_LIMIT_KPA = 15.0;
export const PALM_PRESSURE_LIMIT_PA = PALM_PRESSURE_LIMIT_KPA * 1000.0;
export const TRUNK_LIMIT_DEG = 60.0;
export const ERECTOR_SPINAE_ARM_M = 0.05;

export const MATERIAL_PRESETS = [
  { id: 'cardboard', label: 'Corrugated Cardboard (250 kg/m³)', rho: 250, L: 0.4, W: 0.3, H: 0.25 },
  { id: 'plastic', label: 'Packed Plastic / Composite (400 kg/m³)', rho: 400, L: 0.5, W: 0.3, H: 0.25 },
  { id: 'wood_crate', label: 'Dense Industrial Crate (600 kg/m³)', rho: 600, L: 0.4, W: 0.3, H: 0.25 },
  { id: 'metal_parts', label: 'Machined Metal Bin (1200 kg/m³)', rho: 1200, L: 0.3, W: 0.25, H: 0.2 },
  { id: 'unloaded', label: 'Unloaded / Empty Hands (0 kg/m³)', rho: 0, L: 0, W: 0, H: 0 },
];

export const VIDEO_DENSITY_PRESETS = {
  VID_01: { materialId: 'cardboard', rho: 250, L: 0.4, W: 0.3, H: 0.25 },
  VID_02: { materialId: 'plastic', rho: 400, L: 0.5, W: 0.3, H: 0.25 },
  VID_03: { materialId: 'plastic', rho: 400, L: 0.4, W: 0.3, H: 0.25 },
  VID_04: { materialId: 'wood_crate', rho: 600, L: 0.4, W: 0.3, H: 0.25 },
  VID_05: { materialId: 'unloaded', rho: 0, L: 0, W: 0, H: 0 },
  VID_06: { materialId: 'plastic', rho: 400, L: 0.4, W: 0.275, H: 0.25 },
};

const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));

export function computeDensityVolume({ rho = 0, L = 0, W = 0, H = 0 }) {
  const r = Math.max(0, Number(rho) || 0);
  const len = Math.max(0, Number(L) || 0);
  const wid = Math.max(0, Number(W) || 0);
  const hei = Math.max(0, Number(H) || 0);
  const volumeM3 = len * wid * hei;
  const massKg = r * volumeM3;
  const wStaticN = massKg * GRAVITY;
  const pBasePa = len > 0 && wid > 0 ? r * GRAVITY * hei : 0;
  return {
    rho: r,
    L: len,
    W: wid,
    H: hei,
    volumeM3,
    massKg,
    wStaticN,
    pBasePa,
  };
}

export function physicsRiskBand(score) {
  if (score < 35) return 'Safe';
  if (score < 65) return 'Warning';
  return 'High Risk';
}

export function createCausalKinematicsState() {
  return {
    initialized: false,
    lastTimeSec: null,
    wrEma: null,
    hpEma: null,
    vyEma: 0,
  };
}

/**
 * Evaluate exact Factors 1-5 and Eq. (16)-(17) Compact Risk Score for a single
 * causally stepped 15-joint frame. Mutates `state` in place across consecutive frames.
 */
export function stepCausalPhysicsFrame(
  state,
  {
    pts15,
    yUp = false,
    timeSec,
    massKg = 0,
    trunkDeg = 0,
    pBasePa = 0,
    lowerBodyVisible = true,
    alpha = 0.35,
    isValid = true,
  }
) {
  const ySign = yUp ? 1 : -1;
  const mid = (a, b) => ({
    x: (a.x + b.x) / 2,
    y: ySign * ((a.y + b.y) / 2),
    z: (yUp ? 1 : -1) * ((a.z + b.z) / 2),
  });

  const wrMid = mid(pts15[5], pts15[6]);
  const hpMid = mid(pts15[7], pts15[8]);
  const anMid = lowerBodyVisible
    ? mid(pts15[11], pts15[12])
    : { x: hpMid.x, y: hpMid.y - 0.85, z: hpMid.z };

  let vy = 0;
  let ay = 0;
  const dt = state.lastTimeSec != null ? timeSec - state.lastTimeSec : 0;

  if (!isValid || !state.initialized || dt <= 1e-4 || dt > 0.3) {
    state.wrEma = { ...wrMid };
    state.hpEma = { ...hpMid };
    state.vyEma = 0;
    state.initialized = isValid;
    state.lastTimeSec = isValid ? timeSec : null;
  } else {
    const prevWrY = state.wrEma.y;
    const prevVyEma = state.vyEma;

    state.wrEma = {
      x: alpha * wrMid.x + (1 - alpha) * state.wrEma.x,
      y: alpha * wrMid.y + (1 - alpha) * state.wrEma.y,
      z: alpha * wrMid.z + (1 - alpha) * state.wrEma.z,
    };
    state.hpEma = {
      x: alpha * hpMid.x + (1 - alpha) * state.hpEma.x,
      y: alpha * hpMid.y + (1 - alpha) * state.hpEma.y,
      z: alpha * hpMid.z + (1 - alpha) * state.hpEma.z,
    };

    vy = (state.wrEma.y - prevWrY) / dt;
    state.vyEma = alpha * vy + (1 - alpha) * prevVyEma;
    ay = clamp((state.vyEma - prevVyEma) / dt, -6.0, 6.0);
    state.lastTimeSec = timeSec;
  }

  const m = Math.max(0, Number(massKg) || 0);
  const wStaticN = m * GRAVITY;
  const fDynN = isValid ? Math.max(0, m * (GRAVITY + ay)) : 0;
  const mEffKg = fDynN / GRAVITY;

  const rM = clamp(
    Math.hypot(state.wrEma.x - state.hpEma.x, state.wrEma.z - state.hpEma.z),
    0.15,
    0.85
  );
  const tauStaticNm = wStaticN * rM;
  const tauDynNm = fDynN * rM;
  const fMuscleN = tauDynNm / ERECTOR_SPINAE_ARM_M;

  const hM = clamp(wrMid.y - anMid.y, 0.05, 1.8);
  const ePotJ = m * GRAVITY * hM;
  const eKinJ = 0.5 * m * vy * vy;
  const vUp = Math.max(0, vy);
  const pMechW = isValid ? Math.max(0, fDynN * vUp) : 0;

  const pPalmPa = fDynN / PALM_AREA_M2;
  const pPalmKpa = pPalmPa / 1000.0;

  const loadGate = m > 0.1 ? 1.0 : 0.0;
  const cMass = 10.0 * (m / NIOSH_LOAD_CONSTANT_KG);
  const cDyn = 25.0 * (fDynN / NIOSH_LIMIT_N);
  const cTorque = 30.0 * (tauDynNm / LUMBAR_TORQUE_LIMIT_NM);
  const cPower = 10.0 * (pMechW / LIFT_POWER_LIMIT_W);
  const cPalm = 10.0 * (pPalmPa / PALM_PRESSURE_LIMIT_PA);
  const cTrunk = 15.0 * (trunkDeg / TRUNK_LIMIT_DEG) * loadGate;

  const rawSum = cMass + cDyn + cTorque + cPower + cPalm + cTrunk;
  const compactScore = isValid ? clamp(rawSum, 0, 100) : 0;
  const compactBand = isValid ? physicsRiskBand(compactScore) : 'Occluded';

  return {
    mKg: m,
    wStaticN,
    pBasePa,
    vy,
    ay,
    fDynN,
    mEffKg,
    rM,
    tauStaticNm,
    tauDynNm,
    fMuscleN,
    hM,
    ePotJ,
    eKinJ,
    pMechW,
    pPalmKpa,
    compactScore,
    compactBand,
    contribs: {
      torque: cTorque,
      dynamicForce: cDyn,
      trunk: cTrunk,
      staticMass: cMass,
      power: cPower,
      palmPressure: cPalm,
    },
  };
}
