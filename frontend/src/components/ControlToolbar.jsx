import React, { useRef } from 'react';
import { SAMPLE_OPTIONS } from '../utils/api';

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
  statusText,
  statusError,
}) {
  const fileRef = useRef(null);
  const replay15Samples = SAMPLE_OPTIONS.filter((s) => s.kind === 'replay15');
  const kinectSamples = SAMPLE_OPTIONS.filter((s) => s.kind === 'kinect');
  const rgbSamples = SAMPLE_OPTIONS.filter((s) => s.kind === 'rgb');

  const handleFilePick = (e) => {
    const file = e.target.files?.[0];
    if (file) {
      onUploadFile(file);
      e.target.value = '';
    }
  };

  return (
    <section className="toolbar" aria-label="Session controls">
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
              <span>Recording</span>
              <select
                value={sampleId}
                onChange={(e) => onSampleChange(e.target.value)}
                aria-label="Select recording"
              >
                <optgroup label="CCTV Weight-Aware Replay · ST-GCN v5">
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
              <span>Experimental RGB ST-GCN</span>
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

        <div className="control-group weight-params">
          <div className="weight-presets" role="group" aria-label="Quick weight presets">
            {[0, 5, 10, 15, 20, 25].map((preset) => (
              <button
                key={preset}
                type="button"
                className={`preset-pill ${Math.abs(params.weightKg - preset) < 0.05 ? 'active' : ''}`}
                onClick={() => onParamChange('weightKg', preset)}
                title={preset === 0 ? 'Unloaded (0 kg)' : `Set load to ${preset} kg`}
              >
                {preset}kg
              </button>
            ))}
          </div>
          <label className="field-inline compact">
            <span>Load (kg)</span>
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
          <label
            className="check-inline"
            title="Apply configured load weight only while lifting posture is detected (0 kg while Idle)"
          >
            <input
              type="checkbox"
              checked={Boolean(params.autoWeightOnLift)}
              onChange={(e) => onParamChange('autoWeightOnLift', e.target.checked)}
            />
            <span>Weight Only on Lift</span>
          </label>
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
              ? '15-pt Weight-Aware (ST-GCN v5)'
              : recording.kind === 'kinect'
              ? 'Kinect 25-pt (UW-IOM)'
              : 'RGB 33-pt (MediaPipe)'}{' '}
            · {recording.n_samples} frames · {recording.scored} AI scored
          </span>
        )}
      </div>
    </section>
  );
}
