export const SAMPLE_OPTIONS = [
  {
    id: 'VID_02',
    group: 'CCTV Weight-Aware Replay · ST-GCN v5',
    label: 'VID_02 — W01 (CAM_01) · 15.0 kg Stoop High Risk (Fair Grip)',
    workerId: 'W01',
    cameraId: 'CAM_01',
    defaultWeight: 15,
    defaultLpm: 2,
    defaultGrip: 0.95,
    kind: 'replay15',
  },
  {
    id: 'VID_01',
    group: 'CCTV Weight-Aware Replay · ST-GCN v5',
    label: 'VID_01 — W01 (CAM_01) · 7.5 kg Safe Squat Lift (Good Grip)',
    workerId: 'W01',
    cameraId: 'CAM_01',
    defaultWeight: 7.5,
    defaultLpm: 2,
    defaultGrip: 1,
    kind: 'replay15',
  },
  {
    id: 'VID_03',
    group: 'CCTV Weight-Aware Replay · ST-GCN v5',
    label: 'VID_03 — W02 (CAM_02) · 12.0 kg Asymmetric Twist (Fair Grip)',
    workerId: 'W02',
    cameraId: 'CAM_02',
    defaultWeight: 12,
    defaultLpm: 2,
    defaultGrip: 0.95,
    kind: 'replay15',
  },
  {
    id: 'VID_04',
    group: 'CCTV Weight-Aware Replay · ST-GCN v5',
    label: 'VID_04 — W03 (CAM_02) · 18.0 kg Heavy Jerky Stoop (Poor Grip)',
    workerId: 'W03',
    cameraId: 'CAM_02',
    defaultWeight: 18,
    defaultLpm: 2,
    defaultGrip: 0.9,
    kind: 'replay15',
  },
  {
    id: 'VID_05',
    group: 'CCTV Weight-Aware Replay · ST-GCN v5',
    label: 'VID_05 — W04 (CAM_03) · 0.0 kg Unloaded Baseline (Good Grip)',
    workerId: 'W04',
    cameraId: 'CAM_03',
    defaultWeight: 0,
    defaultLpm: 2,
    defaultGrip: 1,
    kind: 'replay15',
  },
  {
    id: 'VID_06',
    group: 'CCTV Weight-Aware Replay · ST-GCN v5',
    label: 'VID_06 — W04 (CAM_03) · 11.0 kg Occluded Frames (Fair Grip)',
    workerId: 'W04',
    cameraId: 'CAM_03',
    defaultWeight: 11,
    defaultLpm: 2,
    defaultGrip: 0.95,
    kind: 'replay15',
  },
  {
    id: 'P09',
    group: 'Kinect · UW-IOM Held-Out (ST-GCN v4)',
    label: 'UW-IOM P09 — Held-out test participant',
    workerId: 'P09',
    defaultWeight: 12,
    kind: 'kinect',
  },
  {
    id: 'P06',
    group: 'Kinect · UW-IOM Held-Out (ST-GCN v4)',
    label: 'UW-IOM P06 — Held-out test participant',
    workerId: 'P06',
    defaultWeight: 12,
    kind: 'kinect',
  },
  {
    id: 'P17',
    group: 'Kinect · UW-IOM Held-Out (ST-GCN v4)',
    label: 'UW-IOM P17 — Held-out test participant',
    workerId: 'P17',
    defaultWeight: 12,
    kind: 'kinect',
  },
  {
    id: 'P18',
    group: 'Kinect · UW-IOM Held-Out (ST-GCN v4)',
    label: 'UW-IOM P18 — Held-out test participant',
    workerId: 'P18',
    defaultWeight: 12,
    kind: 'kinect',
  },
  {
    id: 'ap_0016',
    group: 'RGB · SAFELIFT Extracted Pose + Video',
    label: 'SAFELIFT ap_0016 — Regular view',
    workerId: 'ap_0016',
    defaultWeight: 10,
    kind: 'rgb',
  },
  {
    id: 'gd_0023',
    group: 'RGB · SAFELIFT Extracted Pose + Video',
    label: 'SAFELIFT gd_0023 — Oblique view',
    workerId: 'gd_0023',
    defaultWeight: 10,
    kind: 'rgb',
  },
];

async function fetchJsonStrict(url, options) {
  const res = await fetch(url, options);
  const text = await res.text();
  let data;
  try {
    data = JSON.parse(text);
  } catch {
    throw new Error(`Invalid response (${res.status}) from ${url}`);
  }
  if (!res.ok) {
    throw new Error(data?.error || `Request failed (${res.status})`);
  }
  return data;
}

function parseCsvText(csvText) {
  const lines = csvText.trim().split(/\r?\n/);
  if (lines.length < 2) return [];
  const headers = lines[0].split(',').map((h) => h.trim());
  return lines.slice(1).map((line) => {
    const vals = line.split(',').map((v) => v.trim());
    const row = {};
    headers.forEach((h, i) => {
      row[h] = vals[i] ?? '';
    });
    return row;
  });
}

export async function fetchModelMetrics() {
  try {
    const data = await fetchJsonStrict('/api/metrics');
    return { data, liveBackend: true };
  } catch {
    const data = await fetchJsonStrict('/offline/metrics.json');
    return { data, liveBackend: false };
  }
}

export async function fetchResultsCsv() {
  try {
    const res = await fetchJsonStrict('/api/results-csv');
    return res.rows || [];
  } catch {
    const res = await fetch('/offline/risk_results.csv');
    if (!res.ok) return [];
    return parseCsvText(await res.text());
  }
}

const V5_JOINTS = [
  'nose', 'l_shoulder', 'r_shoulder', 'l_elbow', 'r_elbow',
  'l_wrist', 'r_wrist', 'l_hip', 'r_hip', 'l_knee', 'r_knee',
  'l_ankle', 'r_ankle', 'l_foot', 'r_foot',
];

const V5_BONES = [
  [0, 1], [0, 2], [1, 2], [1, 3], [3, 5], [2, 4], [4, 6],
  [1, 7], [2, 8], [7, 8], [7, 9], [9, 11], [11, 13], [8, 10], [10, 12], [12, 14],
];

function convertOfflineV5Replay(vidId, replayJson) {
  const v = replayJson?.videos?.[vidId];
  if (!v) throw new Error(`Offline replay ${vidId} not found`);
  const frames = v.frames || [];
  const valid = frames.map((fr) => fr.valid !== false);
  return {
    kind: 'replay15',
    id: vidId,
    title: `${vidId} · Worker ${v.worker_id || ''} (${v.camera_id || ''}) · ${(v.weight_kg ?? 0).toFixed(1)} kg`,
    worker_id: v.worker_id,
    camera_id: v.camera_id,
    weight_kg: v.weight_kg ?? 0,
    coupling: v.coupling || 'Fair',
    times: frames.map((fr) => fr.t),
    joints: frames.map((fr) => V5_JOINTS.map((name) => fr.joints[name].slice(0, 3))),
    visibility: frames.map((fr) => V5_JOINTS.map((name) => fr.joints[name][3] ?? 1)),
    edges: V5_BONES,
    valid,
    phases: frames.map((fr) => fr.phase || 'Idle'),
    alerts: frames.map((fr) => fr.alert || ''),
    geometry: frames.map((fr) => ({
      trunk: fr.trunk_deg,
      knee: fr.knee_deg,
      twist: fr.twist_deg,
    })),
    v5_li: frames.map((fr) => (fr.valid === false ? null : fr.li_ai)),
    v5_risk: frames.map((fr) => fr.risk_ai),
    v5_probs: frames.map(() => null),
    bench_li: frames.map((fr) => (fr.valid === false ? null : fr.li_bench)),
    bench_rwl: frames.map((fr) => (fr.valid === false ? null : fr.rwl_kg)),
    bench_risk: frames.map((fr) => fr.risk_bench),
    scores: frames.map(() => null),
    p_medium: frames.map(() => null),
    bands: frames.map(() => null),
    truth: null,
    coverage: valid.filter(Boolean).length / Math.max(1, valid.length),
    scored: valid.filter(Boolean).length,
    n_samples: frames.length,
    notice: `Offline 15-joint Weight-Aware ST-GCN v5 bundle (${(v.weight_kg ?? 0).toFixed(1)} kg, 10 Hz).`,
  };
}

export async function fetchV5Stats() {
  try {
    return await fetchJsonStrict('/api/v5-stats');
  } catch {
    return fetchJsonStrict('/offline/ergolift_weight_v5_stats.json');
  }
}

export async function fetchRawAudit() {
  try {
    return await fetchJsonStrict('/api/raw-audit');
  } catch {
    return fetchJsonStrict('/offline/raw_cctv_audit.json');
  }
}

export async function fetchPhysicsStats() {
  try {
    return await fetchJsonStrict('/api/physics-stats');
  } catch {
    return fetchJsonStrict('/offline/ergolift_physics_stats.json');
  }
}

export async function fetchSampleRecording(sampleId, experimental = false, opts = {}) {
  try {
    const q = new URLSearchParams({
      id: sampleId,
      experimental: experimental ? '1' : '0',
    });
    if (opts.weightKg != null && Number.isFinite(opts.weightKg)) q.set('weight_kg', String(opts.weightKg));
    if (opts.liftsPerMin != null && Number.isFinite(opts.liftsPerMin)) q.set('lpm', String(opts.liftsPerMin));
    if (opts.gripQuality != null && Number.isFinite(opts.gripQuality)) q.set('grip', String(opts.gripQuality));
    if (opts.rho != null && opts.L != null && opts.W != null && opts.H != null) {
      q.set('rho', String(opts.rho));
      q.set('L', String(opts.L));
      q.set('W', String(opts.W));
      q.set('H', String(opts.H));
    }
    const data = await fetchJsonStrict(`/api/sample?${q.toString()}`);
    return { data, source: 'live-backend' };
  } catch {
    if (sampleId.startsWith('VID_')) {
      const replayJson = await fetchJsonStrict('/offline/processed_demo_replay.json');
      return { data: convertOfflineV5Replay(sampleId, replayJson), source: 'offline-bundle' };
    }
    const suffix = experimental ? '_exp' : '';
    let data;
    try {
      data = await fetchJsonStrict(`/offline/samples/${encodeURIComponent(sampleId + suffix)}.json`);
    } catch {
      data = await fetchJsonStrict(`/offline/samples/${encodeURIComponent(sampleId)}.json`);
    }
    if (data.kind === 'rgb') {
      data.video_url = `/offline/videos/${encodeURIComponent(sampleId)}.mp4`;
    }
    return { data, source: 'offline-bundle' };
  }
}

export async function uploadRecordingFile(file, experimental = false) {
  const url = `/api/upload?name=${encodeURIComponent(file.name)}&experimental=${experimental ? 1 : 0}`;
  return fetchJsonStrict(url, {
    method: 'POST',
    body: file,
    headers: { 'Content-Type': 'application/octet-stream' },
  });
}

export async function inferLivePoseWindow(payload) {
  return fetchJsonStrict('/api/live-infer', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  });
}
