import React from 'react';

const BAND_LABELS = ['Negligible', 'Low', 'Medium', 'High', 'Very high'];

export default function ValidationView({ metrics, csvRows, backendLive, v5Stats, physicsStats, rawAudit }) {
  if (!metrics) {
    return (
      <div className="panel" style={{ padding: 24 }}>
        Loading model validation artifacts…
      </div>
    );
  }

  const head = metrics.test?.head;
  const valHead = metrics.validation?.head;
  const history = metrics.history || [];
  const confusion = head?.confusion_5_bands || [];
  const plotBase = backendLive ? '/model' : '/offline';

  // Build SVG polyline points for training curve
  const svgW = 520;
  const svgH = 180;
  const padL = 38;
  const padR = 16;
  const padT = 16;
  const padB = 26;
  const plotW = svgW - padL - padR;
  const plotH = svgH - padT - padB;
  const maxEp = Math.max(1, history.length);

  const mapX = (ep) => padL + ((ep - 1) / Math.max(1, maxEp - 1)) * plotW;
  const mapMaeY = (v) => padT + ((0.65 - Math.min(0.65, Math.max(0.45, v))) / 0.2) * plotH;
  const mapAccY = (v) => padT + ((0.85 - Math.min(0.85, Math.max(0.65, v))) / 0.2) * plotH;

  const maePts = history.map((h) => `${mapX(h.epoch).toFixed(1)},${mapMaeY(h.val_mae).toFixed(1)}`).join(' ');
  const accPts = history
    .map((h) => `${mapX(h.epoch).toFixed(1)},${mapAccY(h.val_head_accuracy).toFixed(1)}`)
    .join(' ');
  const bestItem = history.find((h) => h.epoch === metrics.best_epoch);

  return (
    <div className="validation-layout">
      {/* Top KPI summary strip */}
      <section className="val-kpi-strip">
        <div className="panel val-kpi">
          <span className="cell-lbl">Held-Out Kinect Accuracy</span>
          <strong className="mono">{((head?.risk_accuracy || 0) * 100).toFixed(2)}%</strong>
          <span className="cell-sub">4 unseen test participants (P06, P09, P17, P18)</span>
        </div>
        <div className="panel val-kpi">
          <span className="cell-lbl">REBA Mean Absolute Error</span>
          <strong className="mono">{(head?.mae || 0).toFixed(4)}</strong>
          <span className="cell-sub">RMSE {(head?.rmse || 0).toFixed(4)} · Epoch {metrics.best_epoch}</span>
        </div>
        <div className="panel val-kpi">
          <span className="cell-lbl">Macro F1 (3 Observed Bands)</span>
          <strong className="mono">{(head?.macro_f1_observed_3_bands || 0).toFixed(4)}</strong>
          <span className="cell-sub">Balanced acc {((head?.balanced_accuracy_observed || 0) * 100).toFixed(2)}%</span>
        </div>
        <div className="panel val-kpi">
          <span className="cell-lbl">Evaluated Test Frames</span>
          <strong className="mono">{(head?.n_frames || 0).toLocaleString()}</strong>
          <span className="cell-sub">{metrics.data_audit?.labeled_frames?.toLocaleString()} total labeled frames</span>
        </div>
      </section>

      <div className="val-grid-2">
        {/* Benchmark comparison from risk_results.csv */}
        <section className="panel">
          <div className="panel-head">
            <h2>Model Benchmark Comparison</h2>
            <span className="badge-subtle">risk_results.csv</span>
          </div>
          <table className="data-table">
            <thead>
              <tr>
                <th>Experiment</th>
                <th>Protocol</th>
                <th className="num">Risk Acc</th>
                <th className="num">REBA MAE</th>
                <th className="num">Macro F1</th>
              </tr>
            </thead>
            <tbody>
              {csvRows.map((r, i) => (
                <tr key={i}>
                  <td><strong>{r.experiment}</strong></td>
                  <td>{r.protocol}</td>
                  <td className="num mono">{Number(r.risk_accuracy_pct).toFixed(2)}%</td>
                  <td className="num mono">{Number(r.REBA_MAE).toFixed(4)}</td>
                  <td className="num mono">{Number(r.macro_F1_3).toFixed(4)}</td>
                </tr>
              ))}
            </tbody>
          </table>

          <div className="split-pills">
            <div>
              <span>Train ({metrics.participant_split?.train?.length})</span>
              <code className="mono">{metrics.participant_split?.train?.join(', ')}</code>
            </div>
            <div>
              <span>Validation ({metrics.participant_split?.val?.length})</span>
              <code className="mono">{metrics.participant_split?.val?.join(', ')}</code>
            </div>
            <div>
              <span>Held-Out Test ({metrics.participant_split?.test?.length})</span>
              <code className="mono">{metrics.participant_split?.test?.join(', ')}</code>
            </div>
          </div>
        </section>

        {/* Interactive Epoch Curve from metrics.json */}
        <section className="panel">
          <div className="panel-head">
            <h2>Validation Training Trajectory (Epochs 1&ndash;{history.length})</h2>
            <div className="chart-legend">
              <span><i className="sw-stgcn" /> Val MAE</span>
              <span><i className="sw-truth" /> Val Head Acc</span>
            </div>
          </div>
          <svg viewBox={`0 0 ${svgW} ${svgH}`} className="epoch-svg">
            {[0.48, 0.52, 0.56, 0.6].map((v) => (
              <g key={v}>
                <line
                  x1={padL}
                  y1={mapMaeY(v)}
                  x2={svgW - padR}
                  y2={mapMaeY(v)}
                  stroke="#eef1f4"
                  strokeWidth="1"
                />
                <text
                  x={padL - 5}
                  y={mapMaeY(v) + 3}
                  textAnchor="end"
                  fontSize="9"
                  fill="#6e7781"
                  fontFamily="ui-monospace, monospace"
                >
                  {v.toFixed(2)}
                </text>
              </g>
            ))}
            {bestItem && (
              <line
                x1={mapX(bestItem.epoch)}
                y1={padT}
                x2={mapX(bestItem.epoch)}
                y2={svgH - padB}
                stroke="#0f5c5c"
                strokeDasharray="3 3"
                strokeWidth="1.2"
              />
            )}
            <polyline fill="none" stroke="#0f5c5c" strokeWidth="2" points={maePts} />
            <polyline fill="none" stroke="#9a6700" strokeWidth="1.8" strokeDasharray="4 2" points={accPts} />
            {history.map((h) => (
              <circle
                key={h.epoch}
                cx={mapX(h.epoch)}
                cy={mapMaeY(h.val_mae)}
                r={h.epoch === metrics.best_epoch ? 4.5 : 2.5}
                fill={h.epoch === metrics.best_epoch ? '#cf222e' : '#0f5c5c'}
              >
                <title>
                  Epoch {h.epoch}: MAE {h.val_mae.toFixed(4)}, Head Acc {(h.val_head_accuracy * 100).toFixed(2)}%
                </title>
              </circle>
            ))}
            {history.filter((_, idx) => idx % 2 === 0).map((h) => (
              <text
                key={h.epoch}
                x={mapX(h.epoch)}
                y={svgH - 7}
                textAnchor="middle"
                fontSize="9"
                fill="#6e7781"
                fontFamily="ui-monospace, monospace"
              >
                E{h.epoch}
              </text>
            ))}
          </svg>
          <p className="stage-footnote">
            Selected checkpoint: <strong>Epoch {metrics.best_epoch}</strong> (lowest validation REBA MAE:{' '}
            {bestItem?.val_mae.toFixed(4)}, val head accuracy {(bestItem?.val_head_accuracy * 100).toFixed(2)}%).
          </p>
        </section>
      </div>

      <div className="val-grid-2">
        {/* Per-Participant Breakdown */}
        <section className="panel">
          <div className="panel-head">
            <h2>Per-Participant Performance</h2>
            <span className="badge-subtle">Test &amp; Validation Splits</span>
          </div>
          <div className="pid-columns">
            <div>
              <h3 className="subhead">Held-Out Test Split</h3>
              {Object.entries(head?.by_pid || {}).map(([pid, stats]) => (
                <div key={pid} className="pid-row">
                  <div className="pid-top">
                    <strong className="mono">{pid}</strong>
                    <span className="mono">
                      {(stats.accuracy * 100).toFixed(2)}% &middot; MAE {stats.mae.toFixed(3)} ({stats.n} fr)
                    </span>
                  </div>
                  <div className="pid-track">
                    <div style={{ width: `${stats.accuracy * 100}%` }} />
                  </div>
                </div>
              ))}
            </div>
            <div>
              <h3 className="subhead">Validation Split</h3>
              {Object.entries(valHead?.by_pid || {}).map(([pid, stats]) => (
                <div key={pid} className="pid-row">
                  <div className="pid-top">
                    <strong className="mono">{pid}</strong>
                    <span className="mono">
                      {(stats.accuracy * 100).toFixed(2)}% &middot; MAE {stats.mae.toFixed(3)} ({stats.n} fr)
                    </span>
                  </div>
                  <div className="pid-track val">
                    <div style={{ width: `${stats.accuracy * 100}%` }} />
                  </div>
                </div>
              ))}
            </div>
          </div>
        </section>

        {/* Confusion Matrix */}
        <section className="panel">
          <div className="panel-head">
            <h2>5-Band Test Confusion Matrix</h2>
            <span className="badge-subtle">attention_stgcn_v4.pt</span>
          </div>
          <table className="data-table matrix-table">
            <thead>
              <tr>
                <th>True \ Pred</th>
                {BAND_LABELS.map((lbl) => (
                  <th key={lbl} className="num">{lbl}</th>
                ))}
              </tr>
            </thead>
            <tbody>
              {confusion.map((row, rIdx) => (
                <tr key={BAND_LABELS[rIdx]}>
                  <td><strong>{BAND_LABELS[rIdx]}</strong></td>
                  {row.map((cell, cIdx) => (
                    <td
                      key={cIdx}
                      className={`num mono ${rIdx === cIdx && cell > 0 ? 'diag-hit' : ''}`}
                    >
                      {cell.toLocaleString()}
                    </td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
          <div className="limits-box">
            <strong>Measured Scope &amp; Limitations:</strong>
            <ul>
              {(metrics.limitations || []).map((lim, i) => (
                <li key={i}>{lim}</li>
              ))}
            </ul>
          </div>
        </section>
      </div>

      {/* Weight-Aware ST-GCN v5 Specification */}
      {v5Stats && (
        <section className="panel">
          <div className="panel-head">
            <h2>Weight-Aware Multimodal ST-GCN v5 Architecture &amp; Normalization</h2>
            <span className="badge-subtle">ergolift_weight_v5.pt · 15 Joints + 8 Bio/Load Features</span>
          </div>
          <div className="val-grid-2">
            <div>
              <table className="data-table">
                <thead>
                  <tr>
                    <th>Multimodal Bio / Load Feature</th>
                    <th className="num">Train Mean (&mu;)</th>
                    <th className="num">Train Std (&sigma;)</th>
                  </tr>
                </thead>
                <tbody>
                  {(v5Stats.bio_cols || []).map((col, idx) => (
                    <tr key={col}>
                      <td className="mono">{col}</td>
                      <td className="num mono">{Number(v5Stats.bio_mu?.[idx] ?? 0).toFixed(3)}</td>
                      <td className="num mono">{Number(v5Stats.bio_std?.[idx] ?? 1).toFixed(3)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
            <div>
              <table className="data-table">
                <thead>
                  <tr>
                    <th>Model Specification / Axis</th>
                    <th>Configuration / Stats</th>
                  </tr>
                </thead>
                <tbody>
                  <tr>
                    <td><strong>Backbone</strong></td>
                    <td className="mono">3&times; Adaptive ST-GCN (6&rarr;32&rarr;64&rarr;64, edge_logits + LayerNorm)</td>
                  </tr>
                  <tr>
                    <td><strong>Fusion &amp; Heads</strong></td>
                    <td className="mono">Linear(64+8, 64) &rarr; risk_head(3) + li_head(1)</td>
                  </tr>
                  <tr>
                    <td><strong>Output Classes</strong></td>
                    <td className="mono">{Object.values(v5Stats.risk_labels || {}).join(' / ')}</td>
                  </tr>
                  <tr>
                    <td><strong>3D Pos Mean (x, y, z)</strong></td>
                    <td className="mono">{(v5Stats.pos_mu || []).map((v) => v.toFixed(4)).join(', ')}</td>
                  </tr>
                  <tr>
                    <td><strong>3D Pos Std (x, y, z)</strong></td>
                    <td className="mono">{(v5Stats.pos_std || []).map((v) => v.toFixed(4)).join(', ')}</td>
                  </tr>
                  <tr>
                    <td><strong>Joints ({v5Stats.joints?.length})</strong></td>
                    <td className="mono">{(v5Stats.joints || []).join(', ')}</td>
                  </tr>
                </tbody>
              </table>
            </div>
          </div>
        </section>
      )}

      {/* Raw CCTV Dataset & Stage 2-4 Preprocessing Audit */}
      {rawAudit && (
        <section className="panel">
          <div className="panel-head">
            <h2>Raw CCTV Pose Dataset &amp; Stage 2&ndash;4 Preprocessing Audit</h2>
            <span className="badge-subtle">
              raw_cctv_worker_pose_data.csv &middot; {rawAudit.raw_frames_total?.toLocaleString()} raw frames &rarr;{' '}
              {rawAudit.stage2?.total_10hz_frames?.toLocaleString()} 10 Hz frames
            </span>
          </div>
          <div className="val-kpi-strip" style={{ marginBottom: 14 }}>
            <div className="panel val-kpi">
              <span className="cell-lbl">Raw CCTV Frames (25/30 FPS)</span>
              <strong className="mono">{rawAudit.raw_frames_total?.toLocaleString()}</strong>
              <span className="cell-sub">
                {rawAudit.videos_count} videos &middot; Workers {rawAudit.workers?.join(', ')}
              </span>
            </div>
            <div className="panel val-kpi">
              <span className="cell-lbl">Dropped NaN Detections</span>
              <strong className="mono">{rawAudit.nan_rows_total}</strong>
              <span className="cell-sub">Failed pose detector rows removed</span>
            </div>
            <div className="panel val-kpi">
              <span className="cell-lbl">Occluded Raw Frames (&lt;0.50)</span>
              <strong className="mono">{rawAudit.occluded_rows_total}</strong>
              <span className="cell-sub">
                {rawAudit.stage2?.occluded_10hz_frames} occluded @ 10 Hz suppressed cleanly
              </span>
            </div>
            <div className="panel val-kpi">
              <span className="cell-lbl">10 Hz Continuous Spans</span>
              <strong className="mono">{rawAudit.stage2?.continuous_spans}</strong>
              <span className="cell-sub">
                Split on {rawAudit.gaps_total} gaps &gt; 0.30s &middot; Root-centered + SavGol(7,2)
              </span>
            </div>
          </div>

          <table className="data-table">
            <thead>
              <tr>
                <th>Video</th>
                <th>Camera / Worker</th>
                <th className="num">FPS</th>
                <th className="num">Load (kg)</th>
                <th>Grip</th>
                <th className="num">Raw</th>
                <th className="num">NaN</th>
                <th className="num">Occ</th>
                <th className="num">Gaps</th>
                <th className="num">10 Hz Valid</th>
                <th className="num">V5 Match</th>
                <th className="num">V5 LI MAE</th>
              </tr>
            </thead>
            <tbody>
              {(rawAudit.per_video || []).map((v) => (
                <tr key={v.video_id}>
                  <td title={v.notes}><strong>{v.video_id}</strong></td>
                  <td className="mono">{v.camera_id} / {v.worker_id}</td>
                  <td className="num mono">{v.native_fps}</td>
                  <td className="num mono">{v.weight_kg.toFixed(1)}</td>
                  <td>{v.coupling}</td>
                  <td className="num mono">{v.raw_frames}</td>
                  <td className="num mono">{v.nan_rows}</td>
                  <td className="num mono">{v.occluded_rows}</td>
                  <td className="num mono">{v.gaps_gt_03s}</td>
                  <td className="num mono">{v.valid_10hz} / {v.frames_10hz}</td>
                  <td className="num mono">{v.v5_risk_match_pct != null ? `${v.v5_risk_match_pct.toFixed(1)}%` : '—'}</td>
                  <td className="num mono">{v.v5_li_mae != null ? v.v5_li_mae.toFixed(3) : '—'}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </section>
      )}

      {/* Part II Mechanical & Physics Verification (Tables 2-6 + Causal Physics ST-GCN) */}
      {(physicsStats || rawAudit?.per_video?.[0]?.physics) && (
        <section className="panel">
          <div className="panel-head">
            <h2>Part II Mechanical &amp; Physics-Based Factors Verification (Tables 2&ndash;6 &amp; Causal ST-GCN)</h2>
            <span className="badge-subtle">
              ergolift_physics_stgcn.pt &middot; Left-pad k<sub>t</sub>&minus;1=4 Causal &middot; Train W01&ndash;W03 / Held-Out W04
            </span>
          </div>

          {physicsStats && (
            <div className="val-kpi-strip" style={{ marginBottom: 14 }}>
              <div className="panel val-kpi">
                <span className="cell-lbl">Held-Out W04 Band Accuracy</span>
                <strong className="mono">{(physicsStats.test_accuracy * 100).toFixed(2)}%</strong>
                <span className="cell-sub">
                  {physicsStats.evaluated_frames} unseen frames &middot; Safe/Warning classes
                </span>
              </div>
              <div className="panel val-kpi">
                <span className="cell-lbl">Compact Score MAE (0&ndash;100)</span>
                <strong className="mono">{physicsStats.test_score_mae?.toFixed(2)}</strong>
                <span className="cell-sub">Observed Macro-F1 {physicsStats.test_macro_f1?.toFixed(4)}</span>
              </div>
              <div className="panel val-kpi">
                <span className="cell-lbl">Causal Convolution Padding</span>
                <strong className="mono">k<sub>t</sub>=5, L-pad=4</strong>
                <span className="cell-sub">Zero future frame lookahead</span>
              </div>
              <div className="panel val-kpi">
                <span className="cell-lbl">8 Physics Fusion Channels</span>
                <strong className="mono">m, F<sub>dyn</sub>, m<sub>eff</sub>, r, &tau;, P, P<sub>palm</sub>, &theta;</strong>
                <span className="cell-sub">Fused with 15-joint 6-ch skeleton</span>
              </div>
            </div>
          )}

          {rawAudit?.per_video?.[0]?.physics && (
            <div style={{ overflowX: 'auto' }}>
              <table className="data-table">
                <thead>
                  <tr>
                    <th>Video</th>
                    <th className="num">&rho; (kg/m&sup3;)</th>
                    <th className="num">Vol (m&sup3;)</th>
                    <th className="num">m (kg)</th>
                    <th className="num">Max a<sub>y</sub></th>
                    <th className="num">Peak F<sub>dyn</sub> (N)</th>
                    <th className="num">Peak m<sub>eff</sub> (kg)</th>
                    <th className="num">Avg r (m)</th>
                    <th className="num">Peak &tau;<sub>dyn</sub> (N&middot;m)</th>
                    <th className="num">Peak P<sub>mech</sub> (W)</th>
                    <th className="num">Peak P<sub>palm</sub> (kPa)</th>
                    <th className="num">Max &theta; (&deg;)</th>
                    <th className="num">Peak Risk</th>
                    <th className="num">AI Acc / MAE</th>
                  </tr>
                </thead>
                <tbody>
                  {(rawAudit.per_video || []).map((v) => {
                    const p = v.physics;
                    if (!p) return null;
                    return (
                      <tr key={v.video_id}>
                        <td><strong>{v.video_id}</strong></td>
                        <td className="num mono">{p.rho.toFixed(0)}</td>
                        <td className="num mono">{p.volume_m3.toFixed(4)}</td>
                        <td className="num mono">{p.static_mass_kg.toFixed(2)}</td>
                        <td className="num mono">{p.max_ay_m_s2.toFixed(2)}</td>
                        <td className="num mono">{p.peak_f_dyn_N.toFixed(1)}</td>
                        <td className="num mono">{p.peak_m_eff_kg.toFixed(2)}</td>
                        <td className="num mono">{p.avg_r_m.toFixed(2)}</td>
                        <td className="num mono" style={{ color: p.peak_tau_dyn_Nm > 150 ? '#cf222e' : undefined }}>
                          {p.peak_tau_dyn_Nm.toFixed(1)}
                        </td>
                        <td className="num mono">{p.peak_p_mech_W.toFixed(1)}</td>
                        <td className="num mono" style={{ color: p.peak_p_palm_kPa > 15 ? '#cf222e' : undefined }}>
                          {p.peak_p_palm_kPa.toFixed(2)}
                        </td>
                        <td className="num mono">{p.max_trunk_deg.toFixed(1)}&deg;</td>
                        <td className="num mono"><strong>{p.peak_compact_risk.toFixed(1)}</strong></td>
                        <td className="num mono">
                          {v.phys_risk_match_pct != null ? `${v.phys_risk_match_pct.toFixed(1)}% / ${v.phys_score_mae?.toFixed(1)}` : '—'}
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          )}
        </section>
      )}

      {/* Original Artifact Figures */}
      <section className="panel">
        <div className="panel-head">
          <h2>Saved Checkpoint Figures</h2>
          <span className="badge-subtle">model/stgcn_confusion.png &amp; model/stgcn_training.png</span>
        </div>
        <div className="artifact-imgs">
          <figure>
            <img src={`${plotBase}/stgcn_confusion.png`} alt="Held-out ST-GCN confusion matrix" />
            <figcaption>Held-out UW-IOM confusion matrix from training run</figcaption>
          </figure>
          <figure>
            <img src={`${plotBase}/stgcn_training.png`} alt="ST-GCN validation training curve" />
            <figcaption>Validation MAE &amp; classification training progression</figcaption>
          </figure>
        </div>
      </section>
    </div>
  );
}
