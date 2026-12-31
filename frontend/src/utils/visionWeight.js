/**
 * Real-Time Vision-Based Object Weight & Dimension Estimator (ErgoLift Part II §1.3).
 *
 * Uses zero predefined object mass:
 *   1) Calibrates metric camera scale (meters / pixel) from worker's 3D vs 2D shoulder/torso span.
 *   2) Matches MediaPipe ObjectDetector detections overlapping the worker's wrists/hands
 *      to obtain class-specific bulk density rho (kg/m^3) & metric box volume V = L * W * H.
 *   3) For unlabeled cardboard boxes / generic parcels gripped bilaterally between wrists,
 *      inspects inter-wrist image contrast/gradient boundaries + 3D grip width ||l_wr - r_wr||
 *      multiplied by the selected material bulk density class rho.
 *   4) Causally averages/smooths m(t) across continuous holding spans (§1.3.2).
 */

export const OBJECT_DENSITY_TABLE = {
  bottle: { rho: 950, depthRatio: 1.0, label: 'Filled Bottle' },
  cup: { rho: 780, depthRatio: 0.9, label: 'Cup / Mug' },
  'wine glass': { rho: 650, depthRatio: 0.9, label: 'Glassware' },
  bowl: { rho: 520, depthRatio: 0.85, label: 'Bowl / Container' },
  backpack: { rho: 320, depthRatio: 0.65, label: 'Loaded Backpack' },
  suitcase: { rho: 380, depthRatio: 0.55, label: 'Travel Suitcase' },
  handbag: { rho: 300, depthRatio: 0.5, label: 'Handbag / Tote' },
  book: { rho: 750, depthRatio: 0.28, label: 'Hardcover / Book' },
  laptop: { rho: 980, depthRatio: 0.14, label: 'Laptop Chassis' },
  keyboard: { rho: 650, depthRatio: 0.18, label: 'Keyboard' },
  'cell phone': { rho: 1100, depthRatio: 0.18, label: 'Handheld Device' },
  'potted plant': { rho: 550, depthRatio: 0.85, label: 'Potted Plant' },
  chair: { rho: 160, depthRatio: 0.85, label: 'Chair' },
  vase: { rho: 650, depthRatio: 0.9, label: 'Ceramic Vase' },
  'sports ball': { rho: 280, depthRatio: 0.95, label: 'Sports Ball' },
  microwave: { rho: 480, depthRatio: 0.8, label: 'Appliance' },
  oven: { rho: 480, depthRatio: 0.8, label: 'Appliance' },
  toaster: { rho: 460, depthRatio: 0.75, label: 'Small Appliance' },
  tv: { rho: 350, depthRatio: 0.18, label: 'Monitor / Display' },
  clock: { rho: 400, depthRatio: 0.35, label: 'Clock' },
};

const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));

export function createVisionWeightTracker() {
  return {
    mPerPxEma: null,
    massEma: 0,
    emptyStreak: 0,
    spanCount: 0,
    spanSumMass: 0,
    lastResult: {
      detected: false,
      source: 'none',
      label: 'No Object Detected',
      confidence: 0,
      rho: 0,
      L: 0,
      W: 0,
      H: 0,
      volumeM3: 0,
      rawMassKg: 0,
      massKg: 0,
      wStaticN: 0,
      pBasePa: 0,
      bboxRaw: null, // { originX, originY, width, height } in raw unmirrored video px
    },
    roiCanvas: typeof document !== 'undefined' ? document.createElement('canvas') : null,
  };
}

/**
 * Calibrates metric scale (meters per video pixel) using worker's own visible 3D vs 2D joints.
 */
function calibrateMetersPerPx(tracker, lm2d, lm3d, vidW, vidH) {
  const dist3D = (a, b) => Math.hypot(a.x - b.x, a.y - b.y, a.z - b.z);
  const dist2DPx = (a, b) => Math.hypot((a.x - b.x) * vidW, (a.y - b.y) * vidH);

  const candidates = [];
  const vis = (idx) => lm2d[idx]?.visibility ?? 1;

  // Shoulder span
  if (vis(11) >= 0.45 && vis(12) >= 0.45) {
    const px = dist2DPx(lm2d[11], lm2d[12]);
    if (px >= 24) candidates.push(dist3D(lm3d[11], lm3d[12]) / px);
  }
  // Upper arm spans
  for (const [a, b] of [[11, 13], [12, 14]]) {
    if (vis(a) >= 0.5 && vis(b) >= 0.5) {
      const px = dist2DPx(lm2d[a], lm2d[b]);
      if (px >= 18) candidates.push(dist3D(lm3d[a], lm3d[b]) / px);
    }
  }
  // Torso height (shoulder -> hip)
  for (const [a, b] of [[11, 23], [12, 24]]) {
    if (vis(a) >= 0.5 && vis(b) >= 0.5) {
      const px = dist2DPx(lm2d[a], lm2d[b]);
      if (px >= 28) candidates.push(dist3D(lm3d[a], lm3d[b]) / px);
    }
  }

  if (candidates.length > 0) {
    candidates.sort((a, b) => a - b);
    const med = candidates[Math.floor(candidates.length / 2)];
    const clamped = clamp(med, 0.00035, 0.0085);
    tracker.mPerPxEma =
      tracker.mPerPxEma == null ? clamped : 0.25 * clamped + 0.75 * tracker.mPerPxEma;
  }
  return tracker.mPerPxEma || 0.0022;
}

/**
 * Inspects pixels between left & right wrists for a generic parcel/cardboard box contour
 * when COCO ObjectDetector does not label an unlabeled box.
 */
function estimateInterWristBox(tracker, videoEl, lm2d, lm3d, vidW, vidH, mPerPx, fallbackRho) {
  const visL = lm2d[15]?.visibility ?? 1;
  const visR = lm2d[16]?.visibility ?? 1;
  if (visL < 0.45 || visR < 0.45) return null;

  const wristSpan3D = Math.hypot(
    lm3d[15].x - lm3d[16].x,
    lm3d[15].y - lm3d[16].y,
    lm3d[15].z - lm3d[16].z
  );
  // Require two-hand holding grip geometry
  if (wristSpan3D < 0.12 || wristSpan3D > 0.78) return null;

  const lx = lm2d[15].x * vidW;
  const ly = lm2d[15].y * vidH;
  const rx = lm2d[16].x * vidW;
  const ry = lm2d[16].y * vidH;

  const x0 = clamp(Math.min(lx, rx), 0, vidW - 4);
  const x1 = clamp(Math.max(lx, rx), 0, vidW);
  const spanPx = x1 - x0;
  if (spanPx < 28 || spanPx > vidW * 0.8) return null;

  const cy = 0.5 * (ly + ry);
  const searchHalfH = clamp(spanPx * 0.85, 36, vidH * 0.45);
  const y0 = clamp(cy - searchHalfH, 0, vidH - 4);
  const y1 = clamp(cy + searchHalfH, 0, vidH);
  const roiH = y1 - y0;
  if (roiH < 28) return null;

  const c = tracker.roiCanvas;
  if (!c) return null;
  const gW = 48;
  const gH = 48;
  c.width = gW;
  c.height = gH;
  const gctx = c.getContext('2d', { willReadFrequently: true });
  gctx.drawImage(videoEl, x0, y0, spanPx, roiH, 0, 0, gW, gH);
  const img = gctx.getImageData(0, 0, gW, gH).data;

  // Compute horizontal & vertical edge energy per row to isolate held box extent vs empty air
  const rowEdge = new Float32Array(gH);
  let meanEdge = 0;
  for (let y = 1; y < gH - 1; y++) {
    let eSum = 0;
    for (let x = 2; x < gW - 2; x++) {
      const idx = (y * gW + x) * 4;
      const lum = 0.299 * img[idx] + 0.587 * img[idx + 1] + 0.114 * img[idx + 2];
      const idxR = (y * gW + x + 1) * 4;
      const lumR = 0.299 * img[idxR] + 0.587 * img[idxR + 1] + 0.114 * img[idxR + 2];
      const idxD = ((y + 1) * gW + x) * 4;
      const lumD = 0.299 * img[idxD] + 0.587 * img[idxD + 1] + 0.114 * img[idxD + 2];
      eSum += Math.abs(lumR - lum) + Math.abs(lumD - lum);
    }
    rowEdge[y] = eSum / (gW - 4);
    meanEdge += rowEdge[y];
  }
  meanEdge /= gH;

  // Reject uniform low-contrast empty space between hands
  const peakEdge = Math.max(...rowEdge);
  if (peakEdge < 14 || meanEdge < 4.5) return null;

  const thresh = Math.max(8, meanEdge * 0.85);
  let topRow = gH;
  let botRow = -1;
  for (let y = 1; y < gH - 1; y++) {
    if (rowEdge[y] >= thresh) {
      if (y < topRow) topRow = y;
      if (y > botRow) botRow = y;
    }
  }
  const activeFrac = botRow > topRow ? (botRow - topRow) / gH : 0.45;
  if (activeFrac < 0.2) return null;

  const boxHPx = activeFrac * roiH;
  const W = clamp(wristSpan3D * 0.9, 0.12, 0.72);
  const H = clamp(boxHPx * mPerPx, 0.1, 0.65);
  const L = clamp(W * 0.78, 0.1, 0.65);
  const rho = Math.max(0, Number(fallbackRho) || 400);
  const volumeM3 = L * W * H;
  const rawMassKg = clamp(rho * volumeM3, 0.2, 45.0);

  return {
    source: 'grip-box-roi',
    label: 'Held Box / Parcel (Grip + ROI)',
    confidence: Math.min(0.9, meanEdge / 25),
    rho,
    L,
    W,
    H,
    volumeM3,
    rawMassKg,
    bboxRaw: {
      originX: x0,
      originY: y0 + topRow * (roiH / gH),
      width: spanPx,
      height: boxHPx,
    },
  };
}

/**
 * Estimates held object mass from MediaPipe ObjectDetector detections + pose hand coordinates.
 */
export function updateVisionWeightEstimate(
  tracker,
  {
    videoEl,
    lm2d,
    lm3d,
    detections = [],
    fallbackRho = 400,
    isHoldingGesture = false,
  }
) {
  const vidW = videoEl?.videoWidth || 640;
  const vidH = videoEl?.videoHeight || 480;
  const mPerPx = calibrateMetersPerPx(tracker, lm2d, lm3d, vidW, vidH);

  // Hand keypoints in raw unmirrored video pixel coordinates (wrists 15,16 + index 19,20)
  const handPts = [];
  for (const idx of [15, 16, 19, 20]) {
    if (lm2d[idx] && (lm2d[idx].visibility ?? 1) >= 0.35) {
      handPts.push({ x: lm2d[idx].x * vidW, y: lm2d[idx].y * vidH });
    }
  }

  let match = null;
  let bestDist = Infinity;

  for (const det of detections) {
    const cat = det.categories?.[0];
    if (!cat || !det.boundingBox) continue;
    const name = String(cat.categoryName || '').toLowerCase();
    if (name === 'person') continue;
    const score = cat.score ?? 0;
    if (score < 0.28) continue;

    const { originX, originY, width, height } = det.boundingBox;
    const pad = Math.max(36, 0.24 * Math.max(width, height));
    const cx = originX + width / 2;
    const cy = originY + height / 2;

    let minHandDist = Infinity;
    let inside = false;
    for (const hp of handPts) {
      if (
        hp.x >= originX - pad &&
        hp.x <= originX + width + pad &&
        hp.y >= originY - pad &&
        hp.y <= originY + height + pad
      ) {
        inside = true;
      }
      const d = Math.hypot(hp.x - cx, hp.y - cy);
      if (d < minHandDist) minHandDist = d;
    }

    if (inside && minHandDist < bestDist) {
      bestDist = minHandDist;
      const spec = OBJECT_DENSITY_TABLE[name] || {
        rho: Math.max(50, Number(fallbackRho) || 400),
        depthRatio: 0.7,
        label: name,
      };
      const W = clamp(width * mPerPx, 0.04, 0.9);
      const H = clamp(height * mPerPx, 0.04, 0.9);
      const L = clamp(W * spec.depthRatio, 0.04, 0.75);
      const volumeM3 = L * W * H;
      const rawMassKg = clamp(spec.rho * volumeM3, 0.05, 50.0);

      match = {
        source: 'object-detector',
        label: `${spec.label} (${name})`,
        confidence: score,
        rho: spec.rho,
        L,
        W,
        H,
        volumeM3,
        rawMassKg,
        bboxRaw: { originX, originY, width, height },
      };
    }
  }

  // Fallback to Inter-Wrist ROI generic parcel/box estimator when two-hand carry detected
  if (!match && isHoldingGesture && videoEl && handPts.length >= 2) {
    match = estimateInterWristBox(tracker, videoEl, lm2d, lm3d, vidW, vidH, mPerPx, fallbackRho);
  }

  if (match) {
    tracker.emptyStreak = 0;
    tracker.spanCount += 1;
    tracker.spanSumMass += match.rawMassKg;
    // Causal span-mean stabilization (§1.3.2) blended with fast EMA response
    const spanMean = tracker.spanSumMass / tracker.spanCount;
    tracker.massEma =
      tracker.spanCount <= 2
        ? match.rawMassKg
        : 0.45 * (0.65 * match.rawMassKg + 0.35 * spanMean) + 0.55 * tracker.massEma;

    const massKg = tracker.massEma;
    const wStaticN = massKg * 9.81;
    const pBasePa = match.rho * 9.81 * match.H;

    tracker.lastResult = {
      detected: true,
      ...match,
      massKg,
      wStaticN,
      pBasePa,
    };
  } else {
    tracker.emptyStreak += 1;
    if (tracker.emptyStreak >= 5) {
      tracker.massEma = 0;
      tracker.spanCount = 0;
      tracker.spanSumMass = 0;
      tracker.lastResult = {
        detected: false,
        source: 'none',
        label: 'No Object Held',
        confidence: 0,
        rho: 0,
        L: 0,
        W: 0,
        H: 0,
        volumeM3: 0,
        rawMassKg: 0,
        massKg: 0,
        wStaticN: 0,
        pBasePa: 0,
        bboxRaw: null,
      };
    }
  }

  return tracker.lastResult;
}
