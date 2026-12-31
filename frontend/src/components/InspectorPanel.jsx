import React, { useState } from 'react';
import { riskPalette } from '../utils/ergonomics';
import {
  NIOSH_LOAD_CONSTANT_KG,
  NIOSH_LIMIT_N,
  LUMBAR_TORQUE_LIMIT_NM,
  LIFT_POWER_LIMIT_W,
  PALM_PRESSURE_LIMIT_KPA,
  TRUNK_LIMIT_DEG,
  computeDensityVolume,
} from '../utils/physics';

function LimitRow({ label, valueText, ratio, limitText }) {
  const pct = Math.min(100, Math.max(0, ratio * 100));
  const tone = ratio >= 1.0 ? 'is-high' : ratio >= 0.7 ? 'is-warn' : 'is-safe';
  return (
    <div className="limit-row">
      <div className="limit-head">
        <span className="limit-lbl">{label}</span>
        <span className="limit-val mono">
          <strong>{valueText}</strong>
          <span className="limit-ref"> / {limitText}</span>
        </span>
      </div>
      <div className="limit-track">
        <div className={`limit-fill ${tone}`} style={{ width: `${pct.toFixed(1)}%` }} />
      </div>
    </div>
  );
}

export default function InspectorPanel({
  metrics,
  alerts,
  onClearAlerts,
  mode,
  liveModelOut,
  params,
  visionWeight,
}) {
  const [tab, setTab] = useState('factors'); // 'factors' | 'effect' | 'niosh'

  const m = metrics || {
    isValid: true,
    risk: 'Safe',
    li: 0,
    rwl: 0,
    weight: 0,
    rebaAdj: 0,
    trunk: 0,
    knee: 0,
    twist: 0,
    elbow: 0,
    H: 25,
    V: 75,
    phase: 'Idle',
    stgcnScore: null,
    stgcnBand: null,
    stgcnProb: null,
    v5Li: null,
    v5Risk: null,
    v5Probs: null,
    physAiScore: null,
    physAiBand: null,
    physAiProbs: null,
    truth: null,
    checks: { backOk: true, kneeOk: true, twistOk: true, loadOk: true },
    physics: null,
  };

  const livePhys = mode === 'live' ? liveModelOut?.physics : null;
  const ph = m.physics || {
    mKg: m.weight || 0,
    wStaticN: (m.weight || 0) * 9.81,
    pBasePa: 0,
    vy: 0,
    ay: 0,
    fDynN: 0,
    mEffKg: 0,
    rM: 0.25,
    tauStaticNm: 0,
    tauDynNm: 0,
    fMuscleN: 0,
    hM: 0.75,
    ePotJ: 0,
    eKinJ: 0,
    pMechW: 0,
    pPalmKpa: 0,
    compactScore: 0,
    compactBand: m.risk || 'Safe',
    contribs: {
      torque: 0,
      dynamicForce: 0,
      trunk: 0,
      staticMass: 0,
      power: 0,
      palmPressure: 0,
    },
  };

  const dv = computeDensityVolume({
    rho: params?.rho ?? 0,
    L: params?.boxL ?? 0,
    W: params?.boxW ?? 0,
    H: params?.boxH ?? 0,
  });

  // Authoritative Neural Causal Physics ST-GCN readout (replay or live backend)
  const aiPhysScore = mode === 'replay' ? m.physAiScore : (livePhys?.eligible ? livePhys.ai_score : null);
  const aiPhysBand = mode === 'replay' ? m.physAiBand : (livePhys?.eligible ? livePhys.ai_band : null);
  const aiPhysProbs = mode === 'replay' ? m.physAiProbs : (livePhys?.eligible ? livePhys.ai_probs : null);

  const physBand = m.isValid ? ph.compactBand : 'Occluded';
  const physPal = riskPalette(physBand);
  const nioshPal = riskPalette(m.risk);
  const aiPhysPal = riskPalette(aiPhysBand || physBand);

  // V5 & V4 status
  let v5Headline = 'Physics Engine';
  let v5Sub = 'PyTorch backend idle';
  let v5Pal = nioshPal;
  if (mode === 'replay') {
    if (!m.isValid || m.v5Risk === 'Occluded') {
      v5Headline = 'Occluded';
      v5Sub = 'Visibility < 0.50 (suppressed)';
      v5Pal = riskPalette('Occluded');
    } else if (m.v5Risk && m.v5Li != null) {
      v5Headline = `${m.v5Risk} · ${m.v5Li.toFixed(2)}`;
      v5Pal = riskPalette(m.v5Risk);
      v5Sub = '15-pt Weight-Aware ST-GCN v5';
    }
  } else if (liveModelOut?.v5?.eligible && liveModelOut.v5.li != null) {
    v5Headline = `${liveModelOut.v5.risk} · ${liveModelOut.v5.li.toFixed(2)}`;
    v5Pal = riskPalette(liveModelOut.v5.risk);
    v5Sub = 'Live 15-pt ST-GCN v5';
  }

  let v4Text = 'N/A on 15-joint domain';
  if (mode === 'replay' && m.stgcnScore != null && m.stgcnBand) {
    v4Text = `${m.stgcnBand} (${m.stgcnScore.toFixed(2)} REBA)`;
  } else if (mode === 'live' && liveModelOut?.eligible && liveModelOut.score != null) {
    v4Text = `${liveModelOut.band} (${liveModelOut.score.toFixed(2)} REBA)`;
  }

  const contribRows = [
    { key: 'torque', label: 'Lumbar Torque (τ_dyn)', w: '0.30', val: ph.contribs.torque, raw: `${ph.tauDynNm.toFixed(1)} N·m / 150` },
    { key: 'dynamicForce', label: 'Dynamic Force (F_dyn)', w: '0.25', val: ph.contribs.dynamicForce, raw: `${ph.fDynN.toFixed(1)} N / 225.6` },
    { key: 'trunk', label: 'Trunk Lean (θ_trunk · I)', w: '0.15', val: ph.contribs.trunk, raw: `${m.trunk.toFixed(1)}° / 60°` },
    { key: 'staticMass', label: 'Static Mass (m)', w: '0.10', val: ph.contribs.staticMass, raw: `${ph.mKg.toFixed(2)} kg / 23` },
    { key: 'power', label: 'Lift Power (P_mech)', w: '0.10', val: ph.contribs.power, raw: `${ph.pMechW.toFixed(1)} W / 250` },
    { key: 'palmPressure', label: 'Palm Pressure (P_palm)', w: '0.10', val: ph.contribs.palmPressure, raw: `${ph.pPalmKpa.toFixed(2)} kPa / 15` },
  ];

  const displayScore = m.isValid ? ph.compactScore : 0;

  return (
    <aside className="inspector-col">
      {/* Primary Instrumentation Readout */}
      <section className="panel">
        <div className="panel-head">
          <h2>Mechanical &amp; Ergonomic Telemetry</h2>
          <span
            className="status-tag"
            style={{ backgroundColor: physPal.bg, color: physPal.fg, borderColor: physPal.border }}
          >
            {physBand}
          </span>
        </div>

        <div className="assess-split">
          <div className="assess-cell">
            <span className="cell-lbl">Compact Risk(t) · Eq. (16)</span>
            <strong className="cell-val mono" style={{ color: physPal.fg }}>
              {displayScore.toFixed(1)}
              <span className="unit-sm"> / 100</span>
            </strong>
            <span className="cell-sub mono">
              &lt;35 Safe &middot; 35&ndash;65 Warn &middot; &ge;65 High
            </span>
          </div>

          <div className="assess-cell">
            <span className="cell-lbl">Causal Physics ST-GCN</span>
            <strong className="cell-val mono" style={{ color: aiPhysPal.fg, fontSize: '17px' }}>
              {aiPhysScore != null ? `${aiPhysBand} · ${aiPhysScore.toFixed(1)}` : 'Analytical Mode'}
            </strong>
            <span className="cell-sub mono">
              {aiPhysProbs
                ? `Safe ${Math.round((aiPhysProbs.Safe ?? aiPhysProbs[0] ?? 0) * 100)}% · Warn ${Math.round((aiPhysProbs.Warning ?? aiPhysProbs[1] ?? 0) * 100)}% · High ${Math.round((aiPhysProbs['High Risk'] ?? aiPhysProbs[2] ?? 0) * 100)}%`
                : '8 Physics Features · kt-1=4 Causal'}
            </span>
          </div>
        </div>

        {/* Active Load Bar (Always visible across tabs) */}
        <div className={`load-status-bar ${m.weight > 0.05 ? 'is-active' : ''}`}>
          <span className="load-state mono">
            {mode === 'live' && params?.massInputMode === 'auto'
              ? visionWeight?.detected
                ? `DETECTED: ${m.weight.toFixed(2)} kg`
                : 'SCANNING · 0.00 kg'
              : m.weight > 0.05
              ? `LIFTING ${m.weight.toFixed(1)} kg`
              : 'IDLE · 0.0 kg'}
          </span>
          <span className="load-detail mono">
            {m.weight > 0.05
              ? `${visionWeight?.detected && mode === 'live' && params?.massInputMode === 'auto' ? `${visionWeight.label} · ` : ''}m_eff ${ph.mEffKg.toFixed(1)} kg · F_dyn ${ph.fDynN.toFixed(0)} N · τ ${ph.tauDynNm.toFixed(0)} N·m`
              : mode === 'live' && params?.massInputMode === 'auto'
              ? 'Hold any object or parcel in camera view'
              : `Configured ${(m.configuredWeight ?? params?.weightKg ?? 0).toFixed(1)} kg (activates on lift)`}
          </span>
        </div>

        {/* Inspector Sub-Tabs */}
        <div className="insp-tabs" role="tablist" aria-label="Telemetry details">
          <button
            type="button"
            role="tab"
            aria-selected={tab === 'factors'}
            className={`insp-tab ${tab === 'factors' ? 'active' : ''}`}
            onClick={() => setTab('factors')}
          >
            Factors 1&ndash;5 (SI)
          </button>
          <button
            type="button"
            role="tab"
            aria-selected={tab === 'effect'}
            className={`insp-tab ${tab === 'effect' ? 'active' : ''}`}
            onClick={() => setTab('effect')}
          >
            Score Effect (Eq. 16)
          </button>
          <button
            type="button"
            role="tab"
            aria-selected={tab === 'niosh'}
            className={`insp-tab ${tab === 'niosh' ? 'active' : ''}`}
            onClick={() => setTab('niosh')}
          >
            NIOSH &amp; AI Models
          </button>
        </div>

        {tab === 'factors' && (
          <div className="tab-body">
            <div className="limits-stack">
              <LimitRow
                label="F3 Lumbar Torque τ_dyn"
                valueText={`${ph.tauDynNm.toFixed(1)} N·m`}
                ratio={ph.tauDynNm / LUMBAR_TORQUE_LIMIT_NM}
                limitText={`${LUMBAR_TORQUE_LIMIT_NM} N·m`}
              />
              <LimitRow
                label="F2 Dynamic Load F_dyn"
                valueText={`${ph.fDynN.toFixed(1)} N (${ph.mEffKg.toFixed(1)} kg eq.)`}
                ratio={ph.fDynN / NIOSH_LIMIT_N}
                limitText={`${NIOSH_LIMIT_N.toFixed(0)} N (23 kg)`}
              />
              <LimitRow
                label="F4 Lifting Power P_mech"
                valueText={`${ph.pMechW.toFixed(1)} W`}
                ratio={ph.pMechW / LIFT_POWER_LIMIT_W}
                limitText={`${LIFT_POWER_LIMIT_W} W`}
              />
              <LimitRow
                label="F5 Palm Pressure P_palm"
                valueText={`${ph.pPalmKpa.toFixed(2)} kPa`}
                ratio={ph.pPalmKpa / PALM_PRESSURE_LIMIT_KPA}
                limitText={`${PALM_PRESSURE_LIMIT_KPA.toFixed(0)} kPa`}
              />
              <LimitRow
                label="F5 Trunk Lean θ_trunk"
                valueText={`${m.trunk.toFixed(1)}°`}
                ratio={(ph.mKg > 0.1 ? m.trunk : 0) / TRUNK_LIMIT_DEG}
                limitText={`${TRUNK_LIMIT_DEG}° (loaded)`}
              />
            </div>

            <dl className="kin-table" style={{ marginTop: 10 }}>
              <div>
                <dt>F1 Mass m / W_static</dt>
                <dd className="mono">{ph.mKg.toFixed(2)} kg / {ph.wStaticN.toFixed(1)} N</dd>
              </div>
              <div>
                <dt>F1 Volume / Base Pres.</dt>
                <dd className="mono">
                  {params?.massInputMode === 'density'
                    ? `${dv.volumeM3.toFixed(4)} m³ / ${dv.pBasePa.toFixed(0)} Pa`
                    : `${(ph.pBasePa || dv.pBasePa).toFixed(0)} Pa`}
                </dd>
              </div>
              <div>
                <dt>F2 Wrist Vel v_y / Acc a_y</dt>
                <dd className="mono">{ph.vy.toFixed(2)} m/s / {ph.ay.toFixed(2)} m/s&sup2;</dd>
              </div>
              <div>
                <dt>F3 Lever r / Muscle F_m</dt>
                <dd className="mono">{ph.rM.toFixed(2)} m / {ph.fMuscleN.toFixed(0)} N</dd>
              </div>
              <div>
                <dt>F4 Energy E_p / E_k (h)</dt>
                <dd className="mono">{ph.ePotJ.toFixed(1)} J / {ph.eKinJ.toFixed(2)} J ({ph.hM.toFixed(2)}m)</dd>
              </div>
              <div>
                <dt>Phase / Knee / Twist</dt>
                <dd className="mono">{m.phase} · {m.knee.toFixed(0)}° / {m.twist.toFixed(0)}°</dd>
              </div>
            </dl>
          </div>
        )}

        {tab === 'effect' && (
          <div className="tab-body">
            <div className="contrib-list">
              {contribRows.map((c) => (
                <div key={c.key} className="contrib-row">
                  <div className="contrib-top">
                    <span>
                      <strong>{c.label}</strong> <span className="mono muted-sm">(w={c.w})</span>
                    </span>
                    <span className="mono">
                      <strong>+{c.val.toFixed(1)}</strong> pts <span className="muted-sm">({c.raw})</span>
                    </span>
                  </div>
                  <div className="limit-track">
                    <div
                      className={`limit-fill ${c.val >= 20 ? 'is-high' : c.val >= 10 ? 'is-warn' : 'is-safe'}`}
                      style={{ width: `${Math.min(100, (c.val / 30) * 100).toFixed(1)}%` }}
                    />
                  </div>
                </div>
              ))}
            </div>
            <div className="eq-note mono">
              Risk(t) = 100&middot;clip(0.10 m/23 + F<sub>dyn</sub>[0.25/23g + 0.30r/150 + 0.10v<sub>up</sub>/250 + 0.10/(15000A<sub>p</sub>)] + 0.15(&theta;/60)I<sub>m&gt;0.1</sub>) = <strong>{displayScore.toFixed(2)}</strong>
            </div>
          </div>
        )}

        {tab === 'niosh' && (
          <div className="tab-body">
            <div className="assess-split" style={{ marginBottom: 8 }}>
              <div className="assess-cell">
                <span className="cell-lbl">NIOSH Lifting Index</span>
                <strong className="cell-val mono" style={{ color: nioshPal.fg }}>
                  {m.li.toFixed(2)}
                </strong>
                <span className="cell-sub mono">
                  RWL {m.rwl.toFixed(1)} kg / Eff. {m.weight.toFixed(1)} kg
                </span>
              </div>
              <div className="assess-cell">
                <span className="cell-lbl">ST-GCN v5 (NIOSH AI)</span>
                <strong className="cell-val mono" style={{ color: v5Pal.fg, fontSize: '16px' }}>
                  {v5Headline}
                </strong>
                <span className="cell-sub">{v5Sub}</span>
              </div>
            </div>
            <div className="model-v4-strip">
              <span className="strip-lbl">UW-IOM ST-GCN v4 (25-pt)</span>
              <span className="strip-val mono">{v4Text}</span>
            </div>
            <dl className="kin-table">
              <div>
                <dt>Reach (H) / Height (V)</dt>
                <dd className="mono">{m.H.toFixed(0)} cm / {m.V.toFixed(0)} cm</dd>
              </div>
              <div>
                <dt>REBA Load / Shock Adj</dt>
                <dd className="mono">+{m.rebaAdj}</dd>
              </div>
              <div>
                <dt>Elbow / Trunk / Knee</dt>
                <dd className="mono">{Number.isFinite(m.elbow) ? `${m.elbow.toFixed(0)}°` : '—'} / {m.trunk.toFixed(0)}° / {m.knee.toFixed(0)}°</dd>
              </div>
              <div>
                <dt>Published UW-IOM REBA</dt>
                <dd className="mono">{m.truth != null ? Number(m.truth).toFixed(0) : '—'}</dd>
              </div>
            </dl>
          </div>
        )}
      </section>

      {/* Benchmark Deviation Alerts */}
      <section className="panel">
        <div className="panel-head">
          <h2>Mechanical &amp; Benchmark Alerts</h2>
          <button type="button" className="link-btn" onClick={onClearAlerts}>
            Clear
          </button>
        </div>
        <div className="alert-feed" role="log" aria-live="polite">
          {alerts.length === 0 ? (
            <div className="alert-empty">No threshold violations logged in this session.</div>
          ) : (
            alerts.map((a) => (
              <div key={a.id} className={`alert-row sev-${riskPalette(a.risk).key}`}>
                <span className="alert-time mono">{a.tStr}</span>
                <div className="alert-body">
                  <strong>{a.risk}:</strong> {a.msg}
                </div>
              </div>
            ))
          )}
        </div>
      </section>

      {/* Ideal Squat Posture Reference & Live Checklist */}
      <section className="panel">
        <div className="panel-head">
          <h2>Posture Safety Constraints</h2>
          <span className="badge-subtle">Ideal Squat</span>
        </div>
        <div className="squat-guide">
          <svg
            width="84"
            height="94"
            viewBox="0 0 100 110"
            className="squat-svg"
            aria-label="Ideal squat lift posture diagram"
          >
            <line x1="10" y1="100" x2="90" y2="100" stroke="#cbd5e1" strokeWidth="2" />
            <rect x="56" y="64" width="24" height="22" rx="2" fill="#0f5c5c" fillOpacity="0.12" stroke="#0f5c5c" strokeWidth="1.8" />
            <text x="68" y="79" fill="#0f5c5c" fontSize="9" textAnchor="middle" fontWeight="700" fontFamily="ui-monospace, monospace">W</text>
            <circle cx="48" cy="20" r="7.5" fill="#1a7f37" />
            <line x1="46" y1="28" x2="36" y2="62" stroke="#1a7f37" strokeWidth="4" strokeLinecap="round" />
            <line x1="36" y1="62" x2="54" y2="76" stroke="#1a7f37" strokeWidth="4" strokeLinecap="round" />
            <line x1="54" y1="76" x2="42" y2="98" stroke="#1a7f37" strokeWidth="4" strokeLinecap="round" />
            <line x1="44" y1="36" x2="52" y2="58" stroke="#1a7f37" strokeWidth="3.2" strokeLinecap="round" />
            <line x1="52" y1="58" x2="62" y2="72" stroke="#1a7f37" strokeWidth="3.2" strokeLinecap="round" />
          </svg>

          <ul className="posture-checks">
            <li className={m.checks.backOk ? 'ok' : 'bad'}>
              <span className="chk-mark mono">{m.checks.backOk ? 'PASS' : 'FAIL'}</span>
              <span>Trunk angle &lt; 35&deg; ({m.trunk.toFixed(0)}&deg;)</span>
            </li>
            <li className={m.checks.kneeOk ? 'ok' : 'bad'}>
              <span className="chk-mark mono">{m.checks.kneeOk ? 'PASS' : 'FAIL'}</span>
              <span>Bend knees (avoid stoop under load)</span>
            </li>
            <li className={ph.tauDynNm <= LUMBAR_TORQUE_LIMIT_NM ? 'ok' : 'bad'}>
              <span className="chk-mark mono">{ph.tauDynNm <= LUMBAR_TORQUE_LIMIT_NM ? 'PASS' : 'FAIL'}</span>
              <span>L5/S1 torque &le; 150 N&middot;m ({ph.tauDynNm.toFixed(0)})</span>
            </li>
            <li className={ph.pPalmKpa <= PALM_PRESSURE_LIMIT_KPA ? 'ok' : 'bad'}>
              <span className="chk-mark mono">{ph.pPalmKpa <= PALM_PRESSURE_LIMIT_KPA ? 'PASS' : 'FAIL'}</span>
              <span>Palm stress &le; 15 kPa ({ph.pPalmKpa.toFixed(1)})</span>
            </li>
          </ul>
        </div>
      </section>
    </aside>
  );
}
