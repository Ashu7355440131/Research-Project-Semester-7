import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { FilesetResolver, ObjectDetector, PoseLandmarker } from '@mediapipe/tasks-vision';
import TopBar from './components/TopBar';
import ControlToolbar from './components/ControlToolbar';
import MotionStage from './components/MotionStage';
import TimelineChart from './components/TimelineChart';
import InspectorPanel from './components/InspectorPanel';
import ValidationView from './components/ValidationView';
import {
  SAMPLE_OPTIONS,
  fetchModelMetrics,
  fetchPhysicsStats,
  fetchRawAudit,
  fetchResultsCsv,
  fetchSampleRecording,
  fetchV5Stats,
  inferLivePoseWindow,
  uploadRecordingFile,
} from './utils/api';
import {
  BONES_15,
  MP_TO_15,
  computeErgonomics,
  computeSeriesMetrics,
  exportTimelineCsv,
  extract15FromSource,
  riskPalette,
} from './utils/ergonomics';
import {
  VIDEO_DENSITY_PRESETS,
  computeDensityVolume,
  createCausalKinematicsState,
} from './utils/physics';
import {
  createVisionWeightTracker,
  updateVisionWeightEstimate,
} from './utils/visionWeight';

function nearestFrameIndex(times, targetT) {
  if (!times?.length) return 0;
  let lo = 0;
  let hi = times.length - 1;
  while (lo < hi) {
    const mid = (lo + hi) >> 1;
    if (times[mid] < targetT) lo = mid + 1;
    else hi = mid;
  }
  return lo > 0 && Math.abs(times[lo - 1] - targetT) < Math.abs(times[lo] - targetT) ? lo - 1 : lo;
}

export default function App() {
  const [activeView, setActiveView] = useState('monitor');
  const [mode, setMode] = useState('replay'); // 'replay' | 'live'
  const [backendLive, setBackendLive] = useState(false);

  // Model validation data
  const [modelMetrics, setModelMetrics] = useState(null);
  const [v5Stats, setV5Stats] = useState(null);
  const [physicsStats, setPhysicsStats] = useState(null);
  const [rawAudit, setRawAudit] = useState(null);
  const [csvRows, setCsvRows] = useState([]);

  // Replay state
  const [sampleId, setSampleId] = useState('VID_02');
  const [experimentalRgb, setExperimentalRgb] = useState(false);
  const [recording, setRecording] = useState(null);
  const [frameIdx, setFrameIdx] = useState(0);
  const [isPlaying, setIsPlaying] = useState(true);
  const [playbackSpeed, setPlaybackSpeed] = useState(1);
  const [uploading, setUploading] = useState(false);

  // Weight-aware NIOSH + Part II Density/Mass parameters
  const [params, setParams] = useState({
    massInputMode: 'direct',
    materialId: 'plastic',
    rho: 400,
    boxL: 0.5,
    boxW: 0.3,
    boxH: 0.25,
    weightKg: 15,
    liftsPerMin: 2,
    gripQuality: 0.95,
    autoWeightOnLift: true,
  });

  // Status & Alerts
  const [statusText, setStatusText] = useState('Loading trained ST-GCN v5 & v4 models…');
  const [statusError, setStatusError] = useState(false);
  const [alerts, setAlerts] = useState([]);
  const lastAlertMsgRef = useRef('');
  const alertSeqRef = useRef(0);

  // Live webcam state
  const [camActive, setCamActive] = useState(false);
  const [strictFullBody, setStrictFullBody] = useState(false);
  const [liveMetrics, setLiveMetrics] = useState(null);
  const [liveModelOut, setLiveModelOut] = useState(null);
  const [visionWeight, setVisionWeight] = useState(null);

  const videoRef = useRef(null);
  const liveCanvasRef = useRef(null);
  const poseLandmarkerRef = useRef(null);
  const objectDetectorRef = useRef(null);
  const camStreamRef = useRef(null);
  const rafRef = useRef(null);
  const prevWristRef = useRef(null);
  const prevTimeMsRef = useRef(null);
  const liveBufferRef = useRef([]); // rolling 10 Hz buffer for /api/live-infer
  const livePhysicsStateRef = useRef(createCausalKinematicsState());
  const visionTrackerRef = useRef(createVisionWeightTracker());
  const lastDetectionsRef = useRef([]);
  const lastDetectMsRef = useRef(0);
  const lastLiveSampleMsRef = useRef(0);
  const lastInferPostMsRef = useRef(0);
  const inferBusyRef = useRef(false);
  const paramsRef = useRef(params);
  paramsRef.current = params;
  const strictRef = useRef(strictFullBody);
  strictRef.current = strictFullBody;
  const backendLiveRef = useRef(backendLive);
  backendLiveRef.current = backendLive;

  const pushAlert = useCallback((tStr, risk, msg) => {
    if (!msg || risk === 'Safe' || msg === lastAlertMsgRef.current) return;
    lastAlertMsgRef.current = msg;
    alertSeqRef.current += 1;
    const entry = { id: alertSeqRef.current, tStr, risk, msg };
    setAlerts((prev) => [entry, ...prev].slice(0, 40));
  }, []);

  // Load model metrics & CSV & V5 stats on startup
  useEffect(() => {
    let cancelled = false;
    (async () => {
      try {
        const [{ data, liveBackend }, rows, v5s, physS, audit] = await Promise.all([
          fetchModelMetrics(),
          fetchResultsCsv(),
          fetchV5Stats().catch(() => null),
          fetchPhysicsStats().catch(() => null),
          fetchRawAudit().catch(() => null),
        ]);
        if (cancelled) return;
        setModelMetrics(data);
        setCsvRows(rows);
        setV5Stats(v5s);
        setPhysicsStats(physS);
        setRawAudit(audit);
        setBackendLive(liveBackend);
      } catch (err) {
        if (!cancelled) {
          setStatusText(`Failed to load model metrics: ${err.message}`);
          setStatusError(true);
        }
      }
    })();
    return () => {
      cancelled = true;
    };
  }, []);

  const lastLoadedRef = useRef({ id: '', exp: false, w: null, lpm: null, grip: null });

  // Load sample in replay mode
  const loadSample = useCallback(async (id, expFlag, opts = {}) => {
    setStatusError(false);
    setStatusText(`Running ST-GCN v5 + v4 inference on ${id}…`);
    setIsPlaying(false);
    try {
      const { data, source } = await fetchSampleRecording(id, expFlag, opts);
      lastLoadedRef.current = {
        id,
        exp: expFlag,
        w: opts.weightKg ?? data.weight_kg ?? 12,
        lpm: opts.liftsPerMin ?? 2,
        grip: opts.gripQuality ?? 0.95,
      };
      setRecording(data);
      setFrameIdx(0);
      setAlerts([]);
      lastAlertMsgRef.current = '';
      setIsPlaying(true);
      setStatusText(
        source === 'live-backend'
          ? `Loaded ${data.title} via live PyTorch ST-GCN backend.`
          : `Loaded ${data.title} from offline ST-GCN inference bundle.`
      );
    } catch (err) {
      setStatusError(true);
      setStatusText(`Could not load ${id}: ${err.message}`);
    }
  }, []);

  useEffect(() => {
    const opt = SAMPLE_OPTIONS.find((s) => s.id === sampleId);
    const w = opt?.defaultWeight;
    const lpm = opt?.defaultLpm ?? 2;
    const grip = opt?.defaultGrip ?? 0.95;
    const dvPreset = VIDEO_DENSITY_PRESETS[sampleId];
    if (w != null) {
      setParams((prev) => ({
        ...prev,
        weightKg: w,
        liftsPerMin: lpm,
        gripQuality: grip,
        ...(dvPreset
          ? {
              materialId: dvPreset.materialId,
              rho: dvPreset.rho,
              boxL: dvPreset.L,
              boxW: dvPreset.W,
              boxH: dvPreset.H,
            }
          : {}),
      }));
    }
    loadSample(sampleId, experimentalRgb, {
      weightKg: w,
      liftsPerMin: lpm,
      gripQuality: grip,
    });
  }, [sampleId, experimentalRgb, loadSample]);

  // Re-run PyTorch ST-GCN v5 backend inference when user adjusts Load/LPM/Grip in Replay mode
  useEffect(() => {
    if (!backendLive || mode !== 'replay' || !recording) return;
    const prev = lastLoadedRef.current;
    const sameId = prev.id === sampleId && prev.exp === experimentalRgb;
    const sameParams =
      Math.abs((prev.w ?? 0) - params.weightKg) < 0.05 &&
      Math.abs((prev.lpm ?? 2) - params.liftsPerMin) < 0.05 &&
      Math.abs((prev.grip ?? 0.95) - params.gripQuality) < 0.005;
    if (!sameId || sameParams) {
      return;
    }
    const timer = setTimeout(() => {
      fetchSampleRecording(sampleId, experimentalRgb, {
        weightKg: params.weightKg,
        liftsPerMin: params.liftsPerMin,
        gripQuality: params.gripQuality,
      })
        .then(({ data }) => {
          lastLoadedRef.current = {
            id: sampleId,
            exp: experimentalRgb,
            w: params.weightKg,
            lpm: params.liftsPerMin,
            grip: params.gripQuality,
          };
          setRecording((prev) =>
            prev
              ? {
                  ...prev,
                  v5_li: data.v5_li,
                  v5_risk: data.v5_risk,
                  v5_probs: data.v5_probs,
                  physics_series: data.physics_series,
                  bench_li: data.bench_li,
                  bench_rwl: data.bench_rwl,
                  bench_risk: data.bench_risk,
                  weight_kg: data.weight_kg,
                  title: data.title,
                }
              : data
          );
        })
        .catch(() => {});
    }, 300);
    return () => clearTimeout(timer);
  }, [params.weightKg, params.liftsPerMin, params.gripQuality, backendLive, mode, sampleId, experimentalRgb, recording]);

  // Compute full biomechanical + NIOSH + Part II Physics series whenever recording or load changes
  const pBasePa = useMemo(
    () =>
      computeDensityVolume({
        rho: params.rho,
        L: params.boxL,
        W: params.boxW,
        H: params.boxH,
      }).pBasePa,
    [params.rho, params.boxL, params.boxW, params.boxH]
  );

  const series = useMemo(() => {
    if (!recording) return [];
    return computeSeriesMetrics(recording, { ...params, pBasePa });
  }, [recording, params, pBasePa]);

  const currentReplayMetrics = series[frameIdx] || null;

  // Sync video source when recording changes
  useEffect(() => {
    const vid = videoRef.current;
    if (!vid || mode !== 'replay') return;
    vid.pause();
    if (recording?.video_url) {
      vid.src = recording.video_url;
      vid.load();
    } else {
      vid.removeAttribute('src');
      vid.load();
    }
  }, [recording, mode]);

  // Sync playback rate
  useEffect(() => {
    const vid = videoRef.current;
    if (vid && mode === 'replay') {
      vid.playbackRate = playbackSpeed;
    }
  }, [playbackSpeed, mode]);

  // Push alerts in replay mode as frame advances
  useEffect(() => {
    if (mode !== 'replay' || !currentReplayMetrics) return;
    pushAlert(
      `${currentReplayMetrics.t.toFixed(1)}s`,
      currentReplayMetrics.risk,
      currentReplayMetrics.alert
    );
  }, [mode, frameIdx, currentReplayMetrics, pushAlert]);

  // Replay timer loop (when no HTML5 video is driving playback)
  useEffect(() => {
    if (mode !== 'replay' || !isPlaying || !recording || recording.video_url) return;
    const intervalMs = Math.max(25, Math.round(100 / playbackSpeed));
    const timer = setInterval(() => {
      setFrameIdx((prev) => (prev + 1) % recording.times.length);
    }, intervalMs);
    return () => clearInterval(timer);
  }, [mode, isPlaying, recording, playbackSpeed]);

  // Control video play/pause when recording has video_url
  useEffect(() => {
    const vid = videoRef.current;
    if (mode !== 'replay' || !vid || !recording?.video_url) return;
    if (isPlaying) {
      vid.play().catch(() => setIsPlaying(false));
    } else {
      vid.pause();
    }
  }, [mode, isPlaying, recording]);

  const handleTogglePlay = () => {
    if (!recording) return;
    if (frameIdx >= recording.times.length - 1 && !isPlaying) {
      setFrameIdx(0);
      if (recording.video_url && videoRef.current) {
        videoRef.current.currentTime = 0;
      }
    }
    setIsPlaying((p) => !p);
  };

  const handleSeek = (idx) => {
    if (!recording) return;
    const clamped = Math.max(0, Math.min(recording.times.length - 1, idx));
    setFrameIdx(clamped);
    if (recording.video_url && videoRef.current) {
      videoRef.current.currentTime = recording.times[clamped];
    }
  };

  const handleStep = (delta) => {
    setIsPlaying(false);
    handleSeek(frameIdx + delta);
  };

  const handleRestart = () => {
    setAlerts([]);
    lastAlertMsgRef.current = '';
    handleSeek(0);
  };

  const handleVideoTimeSync = () => {
    const vid = videoRef.current;
    if (!vid || !recording?.times?.length) return;
    setFrameIdx(nearestFrameIndex(recording.times, vid.currentTime));
  };

  const handleUploadFile = async (file) => {
    if (file.size > 100 * 1024 * 1024) {
      setStatusError(true);
      setStatusText('Maximum upload size is 100 MB.');
      return;
    }
    setUploading(true);
    setIsPlaying(false);
    setStatusError(false);
    setStatusText(`Uploading & running ST-GCN v4 on ${file.name}…`);
    try {
      const data = await uploadRecordingFile(file, experimentalRgb);
      setRecording(data);
      setFrameIdx(0);
      setAlerts([]);
      lastAlertMsgRef.current = '';
      setIsPlaying(true);
      setStatusText(`Processed ${file.name} (${data.n_samples} frames, ${data.scored} ST-GCN scored).`);
    } catch (err) {
      setStatusError(true);
      setStatusText(
        backendLive
          ? `Upload error: ${err.message}`
          : 'Custom file uploads require the local Python PyTorch backend (run: py -3.11 ErgoLift_Showcase/app.py).'
      );
    } finally {
      setUploading(false);
    }
  };

  const handleExportCsv = () => {
    if (!recording || !series.length) return;
    const csv = exportTimelineCsv(recording, series, params);
    const blob = new Blob([csv], { type: 'text/csv;charset=utf-8' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `ergolift_${sampleId}_timeline.csv`;
    a.click();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  };

  // ---------- LIVE WEBCAM + MEDIAPIPE + ST-GCN V4 ----------
  const stopCamera = useCallback(() => {
    cancelAnimationFrame(rafRef.current);
    if (camStreamRef.current) {
      camStreamRef.current.getTracks().forEach((t) => t.stop());
      camStreamRef.current = null;
    }
    if (videoRef.current) {
      videoRef.current.srcObject = null;
    }
    setCamActive(false);
    setLiveModelOut(null);
    setVisionWeight(null);
    liveBufferRef.current = [];
    lastDetectionsRef.current = [];
  }, []);

  const initMediaPipe = useCallback(async () => {
    if (poseLandmarkerRef.current && objectDetectorRef.current) {
      return poseLandmarkerRef.current;
    }
    setStatusText('Loading MediaPipe Pose + ObjectDetector (vision weight estimation)…');
    let vision;
    try {
      vision = await FilesetResolver.forVisionTasks('/wasm');
    } catch {
      vision = await FilesetResolver.forVisionTasks(
        'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/wasm'
      );
    }
    if (!poseLandmarkerRef.current) {
      poseLandmarkerRef.current = await PoseLandmarker.createFromOptions(vision, {
        baseOptions: {
          modelAssetPath:
            'https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task',
          delegate: 'CPU',
        },
        runningMode: 'VIDEO',
        numPoses: 1,
      });
    }
    if (!objectDetectorRef.current) {
      try {
        objectDetectorRef.current = await ObjectDetector.createFromOptions(vision, {
          baseOptions: {
            modelAssetPath: '/models/efficientdet_lite0.tflite',
            delegate: 'CPU',
          },
          runningMode: 'VIDEO',
          scoreThreshold: 0.28,
          maxResults: 6,
        });
      } catch {
        try {
          objectDetectorRef.current = await ObjectDetector.createFromOptions(vision, {
            baseOptions: {
              modelAssetPath:
                'https://storage.googleapis.com/mediapipe-models/object_detector/efficientdet_lite0/int8/1/efficientdet_lite0.tflite',
              delegate: 'CPU',
            },
            runningMode: 'VIDEO',
            scoreThreshold: 0.28,
            maxResults: 6,
          });
        } catch {
          objectDetectorRef.current = null;
        }
      }
    }
    return poseLandmarkerRef.current;
  }, []);

  const runLiveLoop = useCallback(() => {
    const vid = videoRef.current;
    const canvas = liveCanvasRef.current;
    const landmarker = poseLandmarkerRef.current;
    if (!camStreamRef.current || !vid || !canvas || !landmarker) return;

    if (vid.readyState < 2 || vid.videoWidth === 0) {
      rafRef.current = requestAnimationFrame(runLiveLoop);
      return;
    }

    // Match canvas resolution to video stream pixels for exact landmark & bbox alignment
    if (canvas.width !== vid.videoWidth || canvas.height !== vid.videoHeight) {
      canvas.width = vid.videoWidth;
      canvas.height = vid.videoHeight;
    }

    const now = performance.now();
    let res;
    try {
      res = landmarker.detectForVideo(vid, now);
    } catch (err) {
      setStatusError(true);
      setStatusText(`Pose detection error: ${err.message}`);
      stopCamera();
      return;
    }

    // Run ObjectDetector every ~180 ms for continuous vision-based box/object weight detection
    const detector = objectDetectorRef.current;
    if (detector && now - lastDetectMsRef.current >= 180) {
      lastDetectMsRef.current = now;
      try {
        const detRes = detector.detectForVideo(vid, now);
        lastDetectionsRef.current = detRes?.detections || [];
      } catch {
        // ignore transient detector frame skips
      }
    }

    const ctx = canvas.getContext('2d');
    ctx.clearRect(0, 0, canvas.width, canvas.height);

    if (res.landmarks?.length > 0 && res.worldLandmarks?.length > 0) {
      const lm2d = res.landmarks[0];
      const lm3d = res.worldLandmarks[0];
      const vis33 = lm2d.map((p) => p.visibility ?? 1);
      const { pts: pts15_3d, vis: vis15 } = extract15FromSource(lm3d, vis33, 'rgb');
      const pts15_2d = MP_TO_15.map((i) => lm2d[i]);

      const dtSec = prevTimeMsRef.current ? Math.max(0.02, (now - prevTimeMsRef.current) / 1000) : 0.1;

      // Step 1: check posture/holding gesture first without forcing a predefined mass
      const probeErgo = computeErgonomics({
        pts15: pts15_3d,
        vis15,
        yUp: false,
        weightKg: 0,
        liftsPerMin: paramsRef.current.liftsPerMin,
        gripQuality: paramsRef.current.gripQuality,
        prevWristMid: prevWristRef.current,
        dtSec,
        strictFullBody: strictRef.current,
      });

      const wrSpan3D = Math.hypot(
        pts15_3d[5].x - pts15_3d[6].x,
        pts15_3d[5].y - pts15_3d[6].y,
        pts15_3d[5].z - pts15_3d[6].z
      );
      const isHoldingGesture =
        (vis15[5] >= 0.45 && vis15[6] >= 0.45 && wrSpan3D >= 0.12 && wrSpan3D <= 0.78) &&
        (probeErgo.trunk > 15 || probeErgo.knee > 20 || probeErgo.elbow < 145 || probeErgo.wristSpeed > 0.25);

      let activeWeightInput = paramsRef.current.weightKg;
      let curPBasePa = computeDensityVolume({
        rho: paramsRef.current.rho,
        L: paramsRef.current.boxL,
        W: paramsRef.current.boxW,
        H: paramsRef.current.boxH,
      }).pBasePa;
      let autoFlag = Boolean(paramsRef.current.autoWeightOnLift);
      let visEst = null;

      if (paramsRef.current.massInputMode === 'auto') {
        visEst = updateVisionWeightEstimate(visionTrackerRef.current, {
          videoEl: vid,
          lm2d,
          lm3d,
          detections: lastDetectionsRef.current,
          fallbackRho: paramsRef.current.rho || 400,
          isHoldingGesture,
        });
        activeWeightInput = visEst.massKg;
        curPBasePa = visEst.pBasePa;
        autoFlag = false; // Vision detector itself decides when an object is held vs 0 kg
        setVisionWeight(visEst);
      }

      const ergo = computeErgonomics({
        pts15: pts15_3d,
        vis15,
        yUp: false,
        weightKg: activeWeightInput,
        liftsPerMin: paramsRef.current.liftsPerMin,
        gripQuality: paramsRef.current.gripQuality,
        prevWristMid: prevWristRef.current,
        dtSec,
        timeSec: now / 1000,
        pBasePa: curPBasePa,
        physicsState: livePhysicsStateRef.current,
        strictFullBody: strictRef.current,
        autoWeightOnLift: autoFlag,
      });

      if (visEst) {
        ergo.visionEstimate = visEst;
        ergo.configuredWeight = visEst.massKg;
      }

      if (ergo.isValid) {
        prevWristRef.current = ergo.midWr;
        prevTimeMsRef.current = now;
      }

      const effRisk = ergo.isValid && ergo.physics ? ergo.physics.compactBand : ergo.risk;
      const pal = riskPalette(effRisk);
      ctx.lineCap = 'round';
      ctx.lineWidth = Math.max(3, canvas.width / 220);
      ctx.strokeStyle = pal.stroke;
      for (const [a, b] of BONES_15) {
        ctx.beginPath();
        ctx.moveTo((1 - pts15_2d[a].x) * canvas.width, pts15_2d[a].y * canvas.height);
        ctx.lineTo((1 - pts15_2d[b].x) * canvas.width, pts15_2d[b].y * canvas.height);
        ctx.stroke();
      }
      pts15_2d.forEach((p, idx) => {
        ctx.beginPath();
        ctx.arc((1 - p.x) * canvas.width, p.y * canvas.height, idx === 0 ? 6 : 4.5, 0, Math.PI * 2);
        ctx.fillStyle = (p.visibility ?? 1) < 0.5 ? '#64748b' : '#f8fafc';
        ctx.fill();
        ctx.strokeStyle = pal.stroke;
        ctx.lineWidth = 2;
        ctx.stroke();
      });

      // Draw genuine detected object bounding box (mirrored cleanly) when Vision Auto-Detect is active
      if (visEst?.detected && visEst.bboxRaw) {
        const { originX, originY, width, height } = visEst.bboxRaw;
        const bx = canvas.width - (originX + width);
        const by = originY;
        ctx.save();
        ctx.strokeStyle = pal.stroke;
        ctx.lineWidth = 2.2;
        ctx.setLineDash([6, 3]);
        ctx.strokeRect(bx, by, width, height);
        ctx.setLineDash([]);

        const tag = `${visEst.label} · ${visEst.massKg.toFixed(2)} kg (ρ=${visEst.rho})`;
        ctx.font = '700 11.5px ui-monospace, monospace';
        const tw = ctx.measureText(tag).width + 12;
        const tagY = Math.max(22, by - 4);
        ctx.fillStyle = 'rgba(13, 17, 23, 0.88)';
        ctx.fillRect(bx, tagY - 18, tw, 20);
        ctx.fillStyle = '#f8fafc';
        ctx.textAlign = 'left';
        ctx.fillText(tag, bx + 6, tagY - 4);

        const dimText = `${visEst.L.toFixed(2)}×${visEst.W.toFixed(2)}×${visEst.H.toFixed(2)}m · V=${visEst.volumeM3.toFixed(4)}m³`;
        ctx.font = '600 10.5px ui-monospace, monospace';
        ctx.fillStyle = '#38bdf8';
        ctx.fillText(dimText, bx + 4, Math.min(canvas.height - 6, by + height + 13));
        ctx.restore();
      } else if (ergo.isValid && ergo.weight > 0.05) {
        // Manual / Density mode held load indicator at wrist midpoint
        const lw = pts15_2d[5];
        const rw = pts15_2d[6];
        const wx = ((1 - lw.x + (1 - rw.x)) / 2) * canvas.width;
        const wy = ((lw.y + rw.y) / 2) * canvas.height;
        const boxW = 68;
        const boxH = 26;
        const bx = wx - boxW / 2;
        const by = wy - boxH / 2;
        ctx.save();
        ctx.fillStyle = 'rgba(13, 17, 23, 0.86)';
        ctx.strokeStyle = pal.stroke;
        ctx.lineWidth = 2;
        ctx.fillRect(bx, by, boxW, boxH);
        ctx.strokeRect(bx, by, boxW, boxH);
        ctx.font = '700 12px ui-monospace, monospace';
        ctx.fillStyle = '#f8fafc';
        ctx.textAlign = 'center';
        ctx.fillText(`${ergo.weight.toFixed(1)} kg`, wx, by + 17);
        ctx.restore();
      }

      if (ergo.isValid && ergo.physics && ergo.physics.tauDynNm > 150) {
        pushAlert(
          new Date().toLocaleTimeString(),
          'High Risk',
          `L5/S1 Lumbar Torque ${ergo.physics.tauDynNm.toFixed(1)} N·m > 150 N·m (r=${ergo.physics.rM.toFixed(2)} m, F_dyn=${ergo.physics.fDynN.toFixed(0)} N)`
        );
      } else if (ergo.isValid && ergo.physics && ergo.physics.pPalmKpa > 15) {
        pushAlert(
          new Date().toLocaleTimeString(),
          'Warning',
          `Palm Stress ${ergo.physics.pPalmKpa.toFixed(1)} kPa > 15.0 kPa (grip slippage risk)`
        );
      } else {
        pushAlert(new Date().toLocaleTimeString(), ergo.risk, ergo.alert);
      }
      setLiveMetrics(ergo);

      // Buffer ~10 Hz frames for real-time ST-GCN v4 backend inference when connected
      if (backendLiveRef.current && now - lastLiveSampleMsRef.current >= 95) {
        lastLiveSampleMsRef.current = now;
        const buf = liveBufferRef.current;
        const tSec = now / 1000;
        if (buf.length === 0 || tSec > buf[buf.length - 1].t) {
          buf.push({
            t: tSec,
            w: lm3d.map((p) => [p.x, p.y, p.z]),
            v: vis33,
          });
          if (buf.length > 32) buf.shift();
        }
        if (buf.length >= 8 && !inferBusyRef.current && now - lastInferPostMsRef.current >= 450) {
          lastInferPostMsRef.current = now;
          inferBusyRef.current = true;
          inferLivePoseWindow({
            timestamps_s: buf.map((f) => f.t),
            world_landmarks: buf.map((f) => f.w),
            visibility: buf.map((f) => f.v),
            weight_kg: ergo.weight,
            strict_full_body: strictRef.current,
          })
            .then((out) => setLiveModelOut(out))
            .catch(() => {})
            .finally(() => {
              inferBusyRef.current = false;
            });
        }
      }
    }

    rafRef.current = requestAnimationFrame(runLiveLoop);
  }, [pushAlert, stopCamera]);

  const startCamera = async () => {
    setStatusError(false);
    try {
      await initMediaPipe();
      const stream = await navigator.mediaDevices.getUserMedia({ video: true });
      camStreamRef.current = stream;
      const vid = videoRef.current;
      vid.srcObject = stream;
      await vid.play();
      prevWristRef.current = null;
      prevTimeMsRef.current = null;
      liveBufferRef.current = [];
      livePhysicsStateRef.current = createCausalKinematicsState();
      visionTrackerRef.current = createVisionWeightTracker();
      lastDetectionsRef.current = [];
      setVisionWeight(null);
      setAlerts([]);
      lastAlertMsgRef.current = '';
      setCamActive(true);
      setStatusText('Live webcam active — step back 2–3m so full body is visible.');
      rafRef.current = requestAnimationFrame(runLiveLoop);
    } catch (err) {
      setStatusError(true);
      setStatusText(`Camera / MediaPipe error: ${err.message}`);
      stopCamera();
    }
  };

  useEffect(() => () => stopCamera(), [stopCamera]);

  const handleModeChange = (nextMode) => {
    if (nextMode === mode) return;
    if (nextMode === 'replay') {
      stopCamera();
      setMode('replay');
      setParams((prev) => ({
        ...prev,
        massInputMode: prev.massInputMode === 'auto' ? 'density' : prev.massInputMode,
      }));
      setStatusError(false);
      setStatusText(recording ? `Replay mode: ${recording.title}` : 'Replay mode active.');
    } else {
      setIsPlaying(false);
      setMode('live');
      setParams((prev) => ({
        ...prev,
        massInputMode: 'auto',
      }));
      setAlerts([]);
      lastAlertMsgRef.current = '';
      setLiveMetrics(null);
      setStatusError(false);
      setStatusText('Live Vision Auto-Weight mode — click Start Camera to detect held objects & risk.');
    }
  };

  const handleParamChange = (key, value) => {
    setParams((prev) => ({ ...prev, [key]: value }));
  };

  const activeMetrics = mode === 'replay' ? currentReplayMetrics : liveMetrics;

  return (
    <div className="app-shell">
      <TopBar
        activeView={activeView}
        onViewChange={setActiveView}
        backendLive={backendLive}
        modelMeta={modelMetrics}
      />

      <main className="main-wrap">
        {activeView === 'monitor' ? (
          <>
            <ControlToolbar
              mode={mode}
              onModeChange={handleModeChange}
              sampleId={sampleId}
              onSampleChange={setSampleId}
              experimentalRgb={experimentalRgb}
              onExperimentalChange={setExperimentalRgb}
              recording={recording}
              onUploadFile={handleUploadFile}
              uploading={uploading}
              onExportCsv={handleExportCsv}
              camActive={camActive}
              onStartCam={startCamera}
              onStopCam={stopCamera}
              strictFullBody={strictFullBody}
              onStrictChange={setStrictFullBody}
              params={params}
              onParamChange={handleParamChange}
              visionWeight={visionWeight}
              statusText={statusText}
              statusError={statusError}
            />

            <div className="workbench-grid">
              <div className="stage-col">
                <MotionStage
                  mode={mode}
                  recording={recording}
                  frameIdx={frameIdx}
                  isPlaying={isPlaying}
                  playbackSpeed={playbackSpeed}
                  onTogglePlay={handleTogglePlay}
                  onStep={handleStep}
                  onRestart={handleRestart}
                  onSeek={handleSeek}
                  onSpeedChange={setPlaybackSpeed}
                  currentMetrics={activeMetrics}
                  videoRef={videoRef}
                  liveCanvasRef={liveCanvasRef}
                  camActive={camActive}
                  onVideoTimeSync={handleVideoTimeSync}
                  onVideoEnded={() => setIsPlaying(false)}
                />

                {mode === 'replay' && (
                  <TimelineChart
                    recording={recording}
                    series={series}
                    frameIdx={frameIdx}
                    onSeek={handleSeek}
                  />
                )}
              </div>

              <InspectorPanel
                metrics={activeMetrics}
                alerts={alerts}
                onClearAlerts={() => {
                  setAlerts([]);
                  lastAlertMsgRef.current = '';
                }}
                mode={mode}
                liveModelOut={liveModelOut}
                params={params}
                visionWeight={visionWeight}
              />
            </div>
          </>
        ) : (
          <ValidationView
            metrics={modelMetrics}
            csvRows={csvRows}
            backendLive={backendLive}
            v5Stats={v5Stats}
            physicsStats={physicsStats}
            rawAudit={rawAudit}
          />
        )}
      </main>
    </div>
  );
}
