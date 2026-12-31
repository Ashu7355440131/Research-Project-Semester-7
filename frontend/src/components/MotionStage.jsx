import React, { useEffect, useRef, useState } from 'react';
import { BONES_15, KINECT_TO_15, MP_TO_15, riskPalette } from '../utils/ergonomics';

export default function MotionStage({
  mode,
  recording,
  frameIdx,
  isPlaying,
  playbackSpeed,
  onTogglePlay,
  onStep,
  onRestart,
  onSeek,
  onSpeedChange,
  currentMetrics,
  videoRef,
  liveCanvasRef,
  camActive,
  onVideoTimeSync,
  onVideoEnded,
}) {
  const replayCanvasRef = useRef(null);
  const stageRef = useRef(null);
  const [rigView, setRigView] = useState('15'); // '15' | 'full'
  const [showVectors, setShowVectors] = useState(true);

  // Draw replay skeleton frame onto canvas
  useEffect(() => {
    if (mode !== 'replay') return;
    const canvas = replayCanvasRef.current;
    const stage = stageRef.current;
    if (!canvas || !stage) return;

    const draw = () => {
      const rect = stage.getBoundingClientRect();
      const dpr = window.devicePixelRatio || 1;
      const w = Math.max(1, Math.round(rect.width));
      const h = Math.max(1, Math.round(rect.height));
      if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {
        canvas.width = Math.round(w * dpr);
        canvas.height = Math.round(h * dpr);
      }
      const ctx = canvas.getContext('2d');
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx.clearRect(0, 0, w, h);

      if (!recording || !recording.joints?.[frameIdx]) return;

      const joints = recording.joints[frameIdx];
      const vis = recording.visibility[frameIdx] || [];
      const isRgb = recording.kind === 'rgb';
      const risk = currentMetrics?.risk || 'Safe';
      const pal = riskPalette(risk);

      let projected = [];
      let edges = [];
      let visSubset = [];

      if (isRgb) {
        const vid = videoRef.current;
        const vw = vid?.videoWidth || 16;
        const vh = vid?.videoHeight || 9;
        const scale = Math.min(w / vw, h / vh);
        const dw = vw * scale;
        const dh = vh * scale;
        const ox = (w - dw) / 2;
        const oy = (h - dh) / 2;

        if (!recording.video_url) {
          ctx.fillStyle = '#11161b';
          ctx.fillRect(0, 0, w, h);
        }

        if (rigView === '15') {
          projected = MP_TO_15.map((idx) => {
            const p = joints[idx];
            if (!p || p[0] == null || p[1] == null) return null;
            return [ox + p[0] * dw, oy + p[1] * dh];
          });
          visSubset = MP_TO_15.map((idx) => vis[idx] ?? 1);
          edges = BONES_15;
        } else {
          projected = joints.map((p) =>
            !p || p[0] == null || p[1] == null ? null : [ox + p[0] * dw, oy + p[1] * dh]
          );
          visSubset = vis;
          edges = recording.edges || [];
        }
      } else {
        // Calibrated background reference grid for 3D Kinect skeleton
        ctx.strokeStyle = 'rgba(148, 163, 184, 0.1)';
        ctx.lineWidth = 1;
        for (let k = 1; k < 6; k++) {
          const y = (h * k) / 6;
          ctx.beginPath();
          ctx.moveTo(24, y);
          ctx.lineTo(w - 24, y);
          ctx.stroke();
        }

        const sc = Math.min(h * 0.44, w * 0.28);
        const yaw = 0.34;
        const cy = h * 0.45;
        const floorY = cy + 0.98 * sc;

        ctx.strokeStyle = 'rgba(148, 163, 184, 0.28)';
        ctx.lineWidth = 1.5;
        ctx.beginPath();
        ctx.moveTo(32, floorY);
        ctx.lineTo(w - 32, floorY);
        ctx.stroke();

        const projectKinect = (p) => {
          if (!p || p[0] == null) return null;
          return [
            w / 2 + sc * (p[0] * Math.cos(yaw) + p[2] * Math.sin(yaw)),
            cy - sc * p[1],
          ];
        };

        if (recording.kind === 'replay15') {
          projected = joints.map(projectKinect);
          visSubset = vis;
          edges = BONES_15;
        } else if (rigView === '15') {
          projected = KINECT_TO_15.map((idx) => projectKinect(joints[idx]));
          visSubset = KINECT_TO_15.map((idx) => vis[idx] ?? 1);
          edges = BONES_15;
        } else {
          projected = joints.map(projectKinect);
          visSubset = vis;
          edges = recording.edges || [];
        }
      }

      // Draw bones
      ctx.lineCap = 'round';
      ctx.lineWidth = rigView === '15' ? 3.5 : 2.6;
      ctx.strokeStyle = pal.stroke;

      for (const [a, b] of edges) {
        const pa = projected[a];
        const pb = projected[b];
        if (!pa || !pb) continue;
        if ((visSubset[a] ?? 1) < 0.5 || (visSubset[b] ?? 1) < 0.5) continue;
        ctx.beginPath();
        ctx.moveTo(pa[0], pa[1]);
        ctx.lineTo(pb[0], pb[1]);
        ctx.stroke();
      }

      // Draw joints
      projected.forEach((p, idx) => {
        if (!p) return;
        const v = visSubset[idx] ?? 1;
        ctx.beginPath();
        ctx.arc(p[0], p[1], idx === 0 && rigView === '15' ? 5.5 : 3.8, 0, Math.PI * 2);
        ctx.fillStyle = v < 0.5 ? '#64748b' : '#f8fafc';
        ctx.fill();
        ctx.lineWidth = 1.8;
        ctx.strokeStyle = v < 0.5 ? '#475569' : pal.stroke;
        ctx.stroke();
      });

      // Draw mechanical lever arm r (L5/S1 hip midpoint -> wrist midpoint) & dynamic force vector
      const ph = currentMetrics?.physics;
      if (showVectors && ph && (recording.kind === 'replay15' || rigView === '15') && projected.length >= 13) {
        const lSh = projected[1];
        const rSh = projected[2];
        const lWr = projected[5];
        const rWr = projected[6];
        const lHp = projected[7];
        const rHp = projected[8];
        if (lHp && rHp && lWr && rWr) {
          const hx = 0.5 * (lHp[0] + rHp[0]);
          const hy = 0.5 * (lHp[1] + rHp[1]);
          const wx = 0.5 * (lWr[0] + rWr[0]);
          const wy = 0.5 * (lWr[1] + rWr[1]);

          // Horizontal lever arm caliper from L5/S1 to wrist drop line
          ctx.save();
          ctx.strokeStyle = '#d97706';
          ctx.lineWidth = 1.5;
          ctx.setLineDash([4, 3]);
          ctx.beginPath();
          ctx.moveTo(hx, hy);
          ctx.lineTo(wx, hy);
          ctx.lineTo(wx, wy);
          ctx.stroke();
          ctx.setLineDash([]);

          ctx.font = '600 10.5px ui-monospace, monospace';
          ctx.fillStyle = '#fbbf24';
          ctx.textAlign = 'center';
          ctx.fillText(`r=${ph.rM.toFixed(2)}m`, 0.5 * (hx + wx), hy + 13);

          // Trunk vertical reference & angle at L5/S1
          if (lSh && rSh) {
            const sx = 0.5 * (lSh[0] + rSh[0]);
            const sy = 0.5 * (lSh[1] + rSh[1]);
            const trunkLen = Math.hypot(sx - hx, sy - hy);
            ctx.strokeStyle = 'rgba(203, 213, 225, 0.35)';
            ctx.lineWidth = 1.2;
            ctx.setLineDash([3, 3]);
            ctx.beginPath();
            ctx.moveTo(hx, hy);
            ctx.lineTo(hx, hy - Math.max(40, trunkLen * 0.85));
            ctx.stroke();
            ctx.setLineDash([]);
          }

          // F_dyn arrow & Load Box + Weight label at wrist midpoint when carrying load
          if (currentMetrics.weight > 0.05) {
            const boxW = 46;
            const boxH = 22;
            const bx = wx - boxW / 2;
            const by = wy - boxH / 2 + 4;
            ctx.fillStyle = 'rgba(15, 23, 42, 0.85)';
            ctx.strokeStyle = pal.stroke;
            ctx.lineWidth = 1.8;
            ctx.beginPath();
            ctx.rect(bx, by, boxW, boxH);
            ctx.fill();
            ctx.stroke();

            ctx.font = '700 10.5px ui-monospace, monospace';
            ctx.fillStyle = '#f8fafc';
            ctx.textAlign = 'center';
            ctx.fillText(`${currentMetrics.weight.toFixed(1)}kg`, wx, by + 14.5);

            if (ph.fDynN > 1) {
              const arrowLen = Math.min(50, 14 + ph.fDynN * 0.12);
              ctx.strokeStyle = '#38bdf8';
              ctx.fillStyle = '#38bdf8';
              ctx.lineWidth = 2;
              ctx.beginPath();
              ctx.moveTo(wx, by);
              ctx.lineTo(wx, by - arrowLen);
              ctx.stroke();
              ctx.beginPath();
              ctx.moveTo(wx, by - arrowLen - 5);
              ctx.lineTo(wx - 4, by - arrowLen + 2);
              ctx.lineTo(wx + 4, by - arrowLen + 2);
              ctx.closePath();
              ctx.fill();
              ctx.textAlign = 'left';
              ctx.fillText(
                `F=${ph.fDynN.toFixed(0)}N (${ph.mEffKg.toFixed(1)}kg)`,
                wx + 7,
                by - arrowLen + 6
              );
            }
          }
          ctx.restore();
        }
      }
    };

    draw();
    const ro = new ResizeObserver(draw);
    ro.observe(stage);
    return () => ro.disconnect();
  }, [mode, recording, frameIdx, currentMetrics, rigView, showVectors, videoRef]);

  const effBand =
    currentMetrics?.isValid && currentMetrics?.physics
      ? currentMetrics.physics.compactBand
      : currentMetrics?.risk || 'Safe';
  const pal = riskPalette(effBand);
  const effWeight = currentMetrics?.weight ?? 0;
  const effMass = currentMetrics?.physics?.mEffKg ?? effWeight;
  const totalFrames = recording?.times?.length || 0;
  const currentT = recording?.times?.[frameIdx] ?? 0;
  const endT = totalFrames > 0 ? recording.times[totalFrames - 1] : 0;

  return (
    <div className="panel stage-panel">
      <div className="stage-viewport" ref={stageRef}>
        <video
          ref={videoRef}
          className={mode === 'live' ? 'video-mirrored' : ''}
          playsInline
          muted
          autoPlay={mode === 'live'}
          hidden={mode === 'replay' ? !recording?.video_url : !camActive}
          onTimeUpdate={mode === 'replay' ? onVideoTimeSync : undefined}
          onEnded={mode === 'replay' ? onVideoEnded : undefined}
        />

        {mode === 'replay' ? (
          <canvas ref={replayCanvasRef} className="stage-canvas" />
        ) : (
          <canvas ref={liveCanvasRef} className="stage-canvas" width={800} height={500} />
        )}

        <div className="hud-left-cluster">
          <div
            className="hud-risk"
            style={{
              backgroundColor: pal.bg,
              color: pal.fg,
              borderColor: pal.border,
            }}
          >
            {currentMetrics ? effBand.toUpperCase() : mode === 'live' ? 'STANDBY' : 'LOADING'}
          </div>
          {currentMetrics && (
            <div className={`hud-weight ${effWeight > 0.05 ? 'is-loaded' : ''}`}>
              {currentMetrics.visionEstimate?.detected ? (
                <>
                  {currentMetrics.visionEstimate.label}: <strong>{effWeight.toFixed(2)} kg</strong>
                  {` · m_eff ${effMass.toFixed(2)} kg`}
                </>
              ) : effWeight > 0.05 ? (
                <>
                  LIFTING <strong>{effWeight.toFixed(1)} kg</strong>
                  {Math.abs(effMass - effWeight) >= 0.4 ? ` · m_eff ${effMass.toFixed(1)} kg` : ''}
                </>
              ) : (
                <>NO LOAD · 0.0 kg</>
              )}
            </div>
          )}
        </div>

        <div className="hud-right">
          {mode === 'replay' && (
            <button
              type="button"
              className="hud-rig-btn"
              onClick={() => setShowVectors((v) => !v)}
              title="Toggle mechanical lever arm (r) and dynamic force (F_dyn) caliper"
            >
              {showVectors ? 'Vectors On' : 'Vectors Off'}
            </button>
          )}
          {mode === 'replay' && recording?.kind === 'replay15' && (
            <span className="hud-clock">
              {recording.worker_id} &middot; {recording.camera_id} &middot; {currentMetrics?.phase || 'Idle'}
            </span>
          )}
          {mode === 'replay' && recording?.kind !== 'replay15' && (
            <button
              type="button"
              className="hud-rig-btn"
              onClick={() => setRigView((v) => (v === '15' ? 'full' : '15'))}
              title="Switch between 15-joint ergonomic rig and full source skeleton"
            >
              {rigView === '15'
                ? '15-Joint Rig'
                : recording?.kind === 'rgb'
                ? '33-Joint MediaPipe'
                : '25-Joint Kinect'}
            </button>
          )}
          <span className="hud-clock">
            {mode === 'replay'
              ? `${currentT.toFixed(1)}s / ${endT.toFixed(1)}s · #${frameIdx + 1}`
              : camActive
              ? 'LIVE 15-JOINT'
              : 'CAMERA OFF'}
          </span>
        </div>

        {mode === 'live' && !camActive && (
          <div className="stage-placeholder">
            <p>Webcam idle. Click <strong>Start Camera</strong> above to run real-time 15-joint tracking.</p>
            <span>MediaPipe Pose Landmarker (CPU) + Weight-Aware ST-GCN v5 + ST-GCN v4</span>
          </div>
        )}
      </div>

      {mode === 'replay' && (
        <div className="transport-bar">
          <div className="transport-btns">
            <button
              type="button"
              className="icon-btn"
              onClick={onTogglePlay}
              disabled={!recording}
              title={isPlaying ? 'Pause' : 'Play'}
            >
              {isPlaying ? 'Pause' : 'Play'}
            </button>
            <button
              type="button"
              className="icon-btn"
              onClick={() => onStep(-1)}
              disabled={!recording}
              title="Previous frame"
            >
              &lsaquo;
            </button>
            <button
              type="button"
              className="icon-btn"
              onClick={() => onStep(1)}
              disabled={!recording}
              title="Next frame"
            >
              &rsaquo;
            </button>
            <button
              type="button"
              className="icon-btn"
              onClick={onRestart}
              disabled={!recording}
              title="Restart recording"
            >
              Reset
            </button>
          </div>

          <input
            type="range"
            className="scrubber"
            min={0}
            max={Math.max(0, totalFrames - 1)}
            value={frameIdx}
            disabled={!recording}
            onChange={(e) => onSeek(parseInt(e.target.value, 10))}
            aria-label="Timeline frame scrubber"
          />

          <select
            className="speed-select"
            value={playbackSpeed}
            onChange={(e) => onSpeedChange(parseFloat(e.target.value))}
            aria-label="Playback speed"
          >
            <option value="0.5">0.5&times;</option>
            <option value="1">1&times;</option>
            <option value="2">2&times;</option>
          </select>
        </div>
      )}

      {mode === 'replay' && recording?.notice && (
        <p className="stage-footnote">{recording.notice}</p>
      )}
    </div>
  );
}
