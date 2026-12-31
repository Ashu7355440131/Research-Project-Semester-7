import React, { useRef } from 'react';
import { SAMPLE_OPTIONS } from '../utils/api';
import { MATERIAL_PRESETS, computeDensityVolume } from '../utils/physics';

export default function ControlToolbar({
  mode,
  onModeChange,
  sampleId,
  onSampleChange,
  experimentalRgb,
  onExperimentalChange,
  recording,
  onUploadFile,
  uploading,
  onExportCsv,
  camActive,
  onStartCam,
  onStopCam,
  strictFullBody,
  onStrictChange,
  params,
  onParamChange,
  visionWeight,
  statusText,
  statusError,
}) {
  const fileRef = useRef(null);
  const replay15Samples = SAMPLE_OPTIONS.filter((s) => s.kind === 'replay15');
  const kinectSamples = SAMPLE_OPTIONS.filter((s) => s.kind === 'kinect');
  const rgbSamples = SAMPLE_OPTIONS.filter((s) => s.kind === 'rgb');

  const dv = computeDensityVolume({
    rho: params.rho,
    L: params.boxL,
    W: params.boxW,
    H: params.boxH,
  });

  const handleFilePick = (e) => {
    const file = e.target.files?.[0];
    if (file) {
      onUploadFile(file);
      e.target.value = '';
    }
  };

  const handleMaterialChange = (materialId) => {
    const mat = MATERIAL_PRESETS.find((m) => m.id === materialId);
    if (!mat) return;
    const nextDv = computeDensityVolume(mat);
    onParamChange('materialId', mat.id);
    onParamChange('rho', mat.rho);
    onParamChange('boxL', mat.L);
    onParamChange('boxW', mat.W);
    onParamChange('boxH', mat.H);
    onParamChange('weightKg', Number(nextDv.massKg.toFixed(2)));
  };

  const handleDimOrRhoChange = (key, val) => {
    const safe = Math.max(0, parseFloat(val) || 0);
    const next = {
      rho: key === 'rho' ? safe : params.rho,
      L: key === 'boxL' ? safe : params.boxL,
      W: key === 'boxW' ? safe : params.boxW,
      H: key === 'boxH' ? safe : params.boxH,
    };
    const nextDv = computeDensityVolume(next);
    onParamChange(key, safe);
    onParamChange('weightKg', Number(nextDv.massKg.toFixed(2)));
  };

  return (
    <section className="toolbar" aria-label="Session and physical parameters">
      <div className="toolbar-row">
        <div className="segmented" role="group" aria-label="Monitor mode">
          <button
            type="button"
            className={`seg-btn ${mode === 'replay' ? 'active' : ''}`}
            onClick={() => onModeChange('replay')}
          >
            CCTV Replay
          </button>
          <button
            type="button"
            className={`seg-btn ${mode === 'live' ? 'active' : ''}`}
            onClick={() => onModeChange('live')}
          >
            Live Webcam
          </button>
        </div>

        {mode === 'replay' ? (
          <div className="control-group">
            <label className="field-inline">
              <span>Source</span>
              <select
                value={sampleId}
                onChange={(e) => onSampleChange(e.target.value)}
                aria-label="Select recording"
              >
                <optgroup label="CCTV Weight-Aware Replay · ST-GCN v5 + Physics">
                  {replay15Samples.map((s) => (
                    <option key={s.id} value={s.id}>
                      {s.label}
                    </option>
                  ))}
                </optgroup>
                <optgroup label="Kinect · UW-IOM Held-Out (ST-GCN v4)">
                  {kinectSamples.map((s) => (
                    <option key={s.id} value={s.id}>
                      {s.label}
                    </option>
                  ))}
                </optgroup>
                <optgroup label="RGB · SAFELIFT Extracted Pose + Video">
                  {rgbSamples.map((s) => (
                    <option key={s.id} value={s.id}>
                      {s.label}
                    </option>
                  ))}
                </optgroup>
              </select>
            </label>

            <input
              ref={fileRef}
              type="file"
              accept=".npz,.mp4,.mov,.avi,.webm"
              style={{ display: 'none' }}
              onChange={handleFilePick}
            />
            <button
              type="button"
              className="btn-secondary"
              disabled={uploading}
              onClick={() => fileRef.current?.click()}
              title="Upload a Kinect/MediaPipe .npz or RGB .mp4 video (requires local Python backend)"
            >
              {uploading ? 'Processing…' : 'Upload .npz / .mp4'}
            </button>

            <label className="check-inline" title="Map MediaPipe 33 world landmarks to Kinect 25-joint ST-GCN input (experimental)">
              <input
                type="checkbox"
                checked={experimentalRgb}
                onChange={(e) => onExperimentalChange(e.target.checked)}
              />
              <span>Exp. RGB v4</span>
            </label>

            <button
              type="button"
              className="btn-secondary"
              disabled={!recording}
              onClick={onExportCsv}
            >
              Export CSV
            </button>
          </div>
        ) : (
          <div className="control-group">
            {!camActive ? (
              <button type="button" className="btn-primary" onClick={onStartCam}>
                Start Camera
              </button>
            ) : (
              <button type="button" className="btn-danger" onClick={onStopCam}>
                Stop Camera
              </button>
            )}

            <label
              className="check-inline"
              title="Require shoulders, wrists, hips, knees, and ankles >= 0.50 visibility; uncheck for upper-body webcam tracking"
            >
              <input
                type="checkbox"
                checked={strictFullBody}
                onChange={(e) => onStrictChange(e.target.checked)}
              />
              <span>Strict Full-Body (Vis &ge; 0.5)</span>
            </label>
          </div>
        )}

        <div className="control-group right-group">
          <div className="segmented mini" role="group" aria-label="Load specification mode">
            {mode === 'live' && (
              <button
                type="button"
                className={`seg-btn ${params.massInputMode === 'auto' ? 'active' : ''}`}
                onClick={() => onParamChange('massInputMode', 'auto')}
                title="Estimate mass automatically from detected object/box volume × density (no predefined mass)"
              >
                Auto-Detect (Vision &rho;&middot;V)
              </button>
            )}
            <button
              type="button"
              className={`seg-btn ${params.massInputMode === 'density' ? 'active' : ''}`}
              onClick={() => onParamChange('massInputMode', 'density')}
            >
              Density &times; Volume (&rho;&middot;V)
            </button>
            <button
              type="button"
              className={`seg-btn ${params.massInputMode === 'direct' ? 'active' : ''}`}
              onClick={() => onParamChange('massInputMode', 'direct')}
            >
              Direct Mass (m)
            </button>
          </div>
        </div>
      </div>

      {/* Row 2: Mechanical & Task Load Specification */}
      <div className="toolbar-row physics-param-row">
        {params.massInputMode === 'auto' ? (
          <div className="control-group">
            <span className="strip-cap">Vision &sect;1.3 &middot; Auto Mass</span>
            <label className="field-inline" title="Fallback bulk density for unlabeled cardboard boxes or cartons gripped between hands">
              <span>Unlabeled Box Material (&rho;)</span>
              <select
                value={String(params.rho || 400)}
                onChange={(e) => onParamChange('rho', parseFloat(e.target.value) || 400)}
              >
                <option value="250">Cardboard (250 kg/m&sup3;)</option>
                <option value="400">Plastic / Packed (400 kg/m&sup3;)</option>
                <option value="600">Wood / Heavy Crate (600 kg/m&sup3;)</option>
                <option value="1200">Metal Parts (1200 kg/m&sup3;)</option>
              </select>
            </label>
            <span className="derived-mass mono">
              {visionWeight?.detected
                ? `${visionWeight.label} · ${visionWeight.L.toFixed(2)}×${visionWeight.W.toFixed(2)}×${visionWeight.H.toFixed(2)}m (V=${visionWeight.volumeM3.toFixed(4)}m³) · ρ=${visionWeight.rho} → m=${visionWeight.massKg.toFixed(2)} kg`
                : camActive
                ? 'Scanning hands & object bbox… 0.00 kg (no predefined weight)'
                : 'Start Camera to detect held object volume & weight'}
            </span>
          </div>
        ) : params.massInputMode === 'direct' ? (
          <div className="control-group">
            <span className="strip-cap">Factor 1 · Static Mass</span>
            <div className="weight-presets" role="group" aria-label="Quick weight presets">
              {[0, 5, 7.5, 10, 12, 15, 18, 20, 25].map((preset) => (
                <button
                  key={preset}
                  type="button"
                  className={`preset-pill ${Math.abs(params.weightKg - preset) < 0.05 ? 'active' : ''}`}
                  onClick={() => onParamChange('weightKg', preset)}
                >
                  {preset}kg
                </button>
              ))}
            </div>
            <label className="field-inline compact">
              <span>m (kg)</span>
              <input
                type="number"
                min="0"
                max="50"
                step="0.5"
                value={params.weightKg}
                onChange={(e) =>
                  onParamChange('weightKg', Math.max(0, parseFloat(e.target.value) || 0))
                }
              />
            </label>
          </div>
        ) : (
          <div className="control-group">
            <span className="strip-cap">Factor 1 · m = &rho;&middot;L&middot;W&middot;H</span>
            <label className="field-inline">
              <span>SKU</span>
              <select
                value={params.materialId}
                onChange={(e) => handleMaterialChange(e.target.value)}
              >
                {MATERIAL_PRESETS.map((m) => (
                  <option key={m.id} value={m.id}>
                    {m.label}
                  </option>
                ))}
              </select>
            </label>
            <label className="field-inline compact">
              <span>&rho; (kg/m&sup3;)</span>
              <input
                type="number"
                min="0"
                max="3000"
                step="10"
                value={params.rho}
                onChange={(e) => handleDimOrRhoChange('rho', e.target.value)}
              />
            </label>
            <label className="field-inline tiny">
              <span>L</span>
              <input
                type="number"
                min="0"
                max="2"
                step="0.01"
                value={params.boxL}
                onChange={(e) => handleDimOrRhoChange('boxL', e.target.value)}
              />
            </label>
            <label className="field-inline tiny">
              <span>W</span>
              <input
                type="number"
                min="0"
                max="2"
                step="0.01"
                value={params.boxW}
                onChange={(e) => handleDimOrRhoChange('boxW', e.target.value)}
              />
            </label>
            <label className="field-inline tiny">
              <span>H (m)</span>
              <input
                type="number"
                min="0"
                max="2"
                step="0.01"
                value={params.boxH}
                onChange={(e) => handleDimOrRhoChange('boxH', e.target.value)}
              />
            </label>
            <span className="derived-mass mono">
              V={dv.volumeM3.toFixed(4)}m&sup3; &rarr; m={dv.massKg.toFixed(2)}kg ({dv.wStaticN.toFixed(1)}N, P<sub>base</sub>={dv.pBasePa.toFixed(0)}Pa)
            </span>
          </div>
        )}

        <div className="control-group right-group">
          {params.massInputMode !== 'auto' && (
            <label
              className="check-inline"
              title="Apply configured load mass only while lifting posture is detected (0 kg while upright/Idle)"
            >
              <input
                type="checkbox"
                checked={Boolean(params.autoWeightOnLift)}
                onChange={(e) => onParamChange('autoWeightOnLift', e.target.checked)}
              />
              <span>Weight Only on Lift</span>
            </label>
          )}
          <label className="field-inline compact">
            <span>Lifts/min</span>
            <input
              type="number"
              min="0"
              max="12"
              step="1"
              value={params.liftsPerMin}
              onChange={(e) =>
                onParamChange('liftsPerMin', Math.max(0, parseFloat(e.target.value) || 0))
              }
            />
          </label>
          <label className="field-inline compact">
            <span>Grip</span>
            <select
              value={String(params.gripQuality)}
              onChange={(e) => onParamChange('gripQuality', parseFloat(e.target.value))}
            >
              <option value="1">Good (1.00)</option>
              <option value="0.95">Fair (0.95)</option>
              <option value="0.9">Poor (0.90)</option>
            </select>
          </label>
        </div>
      </div>

      <div className={`toolbar-status ${statusError ? 'is-error' : ''}`}>
        <span>{statusText}</span>
        {mode === 'replay' && recording && (
          <span className="meta-right">
            Domain:{' '}
            {recording.kind === 'replay15'
              ? '15-pt CCTV Physics + ST-GCN v5'
              : recording.kind === 'kinect'
              ? 'Kinect 25-pt (UW-IOM)'
              : 'RGB 33-pt (MediaPipe)'}{' '}
            &middot; {recording.n_samples} frames &middot; {recording.scored} scored
          </span>
        )}
      </div>
    </section>
  );
}
