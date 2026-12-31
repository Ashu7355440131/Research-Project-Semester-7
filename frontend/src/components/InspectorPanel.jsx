import React from 'react';
import { riskPalette } from '../utils/ergonomics';

export default function InspectorPanel({
  metrics,
  alerts,
  onClearAlerts,
  mode,
  liveModelOut,
}) {
  const m = metrics || {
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
    truth: null,
    checks: { backOk: true, kneeOk: true, twistOk: true, loadOk: true },
  };

  const pal = riskPalette(m.risk);

  // Resolve Weight-Aware ST-GCN v5 display
  let v5Headline = 'Physics Engine';
  let v5Sub = 'Start PyTorch backend for live AI scoring';
  let v5Pal = riskPalette(m.risk);
  let v5Confidence = null;

  if (mode === 'replay') {
    if (!m.isValid || m.v5Risk === 'Occluded') {
      v5Headline = 'Occluded';
      v5Sub = 'Joint visibility < 0.50 (suppressed)';
      v5Pal = riskPalette('Occluded');
    } else if (m.v5Risk && m.v5Li != null) {
      v5Headline = `${m.v5Risk} · ${m.v5Li.toFixed(2)}`;
      v5Pal = riskPalette(m.v5Risk);
      if (Array.isArray(m.v5Probs) && m.v5Probs.length === 3) {
        const maxP = Math.max(...m.v5Probs);
        v5Confidence = maxP;
        v5Sub = `P(${m.v5Risk}): ${(maxP * 100).toFixed(0)}% · 15-pt ST-GCN v5`;
      } else {
        v5Sub = `AI Lifting Index · 15-pt ST-GCN v5`;
      }
    } else {
      v5Headline = 'Unassessed';
      v5Sub = 'No ST-GCN v5 score on this frame';
    }
  } else if (liveModelOut?.v5?.eligible && liveModelOut.v5.li != null) {
    const v5 = liveModelOut.v5;
    v5Headline = `${v5.risk} · ${v5.li.toFixed(2)}`;
    v5Pal = riskPalette(v5.risk);
    const pMap = v5.probs || {};
    v5Confidence = pMap[v5.risk] ?? null;
    v5Sub =
      v5Confidence != null
        ? `Live V5 · P(${v5.risk}) ${(v5Confidence * 100).toFixed(0)}%`
        : 'Live Weight-Aware ST-GCN v5';
  } else if (liveModelOut && !liveModelOut.eligible) {
    v5Headline = 'Occluded';
    v5Sub = 'Essential joint visibility < 0.50';
    v5Pal = riskPalette('Occluded');
  }

  // Resolve UW-IOM ST-GCN v4 display
  let v4Text = 'Unassessed (experimental RGB off)';
  if (mode === 'replay') {
    if (m.stgcnScore != null && m.stgcnBand) {
      const pct = m.stgcnProb != null ? ` · P(Med) ${(m.stgcnProb * 100).toFixed(0)}%` : '';
      v4Text = `${m.stgcnBand} (${m.stgcnScore.toFixed(2)} REBA)${pct}`;
    } else if (m.v5Li != null && m.stgcnScore == null) {
      v4Text = 'N/A on 15-joint CCTV domain (V5 active)';
    }
  } else if (liveModelOut?.eligible && liveModelOut.score != null) {
    v4Text = `${liveModelOut.band} (${liveModelOut.score.toFixed(2)} REBA) · P(Med) ${(liveModelOut.p_medium * 100).toFixed(0)}%`;
  } else if (liveModelOut && !liveModelOut.eligible) {
    v4Text = 'Withheld (occluded)';
  } else {
    v4Text = 'Needs live camera + Python backend';
  }

  return (
    <aside className="inspector-col">
      {/* Assessment Split */}
      <section className="panel">
        <div className="panel-head">
          <h2>Ergonomic Assessment</h2>
          <span
            className="status-tag"
            style={{ backgroundColor: pal.bg, color: pal.fg, borderColor: pal.border }}
          >
            {m.risk}
          </span>
        </div>

        <div className="assess-split">
          <div className="assess-cell">
            <span className="cell-lbl">NIOSH Lifting Index</span>
            <strong className="cell-val mono" style={{ color: pal.fg }}>
              {m.li.toFixed(2)}
            </strong>
            <span className="cell-sub mono">
              RWL {m.rwl.toFixed(1)} kg / Load {m.weight.toFixed(1)} kg
            </span>
          </div>

          <div className="assess-cell">
            <span className="cell-lbl">AI Model · ST-GCN v5</span>
            <strong className="cell-val mono" style={{ color: v5Pal.fg, fontSize: '17px' }}>
              {v5Headline}
            </strong>
            <span className="cell-sub">{v5Sub}</span>
            {v5Confidence != null && (
              <div className="prob-bar" aria-label="ST-GCN v5 class probability">
                <div
                  className="prob-fill"
                  style={{ width: `${Math.round(v5Confidence * 100)}%`, backgroundColor: v5Pal.fg }}
                />
              </div>
            )}
          </div>
        </div>

        <div className="model-v4-strip">
          <span className="strip-lbl">UW-IOM ST-GCN v4 (25-pt)</span>
          <span className="strip-val mono">{v4Text}</span>
        </div>

        {/* Kinematics & Load Table */}
        <dl className="kin-table">
          <div>
            <dt>Trunk / Knee Angle</dt>
            <dd className="mono">{m.trunk.toFixed(0)}&deg; / {m.knee.toFixed(0)}&deg;</dd>
          </div>
          <div>
            <dt>Torso Twist / Phase</dt>
            <dd className="mono">{m.twist.toFixed(0)}&deg; / {m.phase}</dd>
          </div>
          <div>
            <dt>Elbow Angle</dt>
            <dd className="mono">{Number.isFinite(m.elbow) ? `${m.elbow.toFixed(0)}°` : '—'}</dd>
          </div>
          <div>
            <dt>Reach (H) / Height (V)</dt>
            <dd className="mono">{m.H.toFixed(0)} cm / {m.V.toFixed(0)} cm</dd>
          </div>
          <div>
            <dt>REBA Load / Shock Adj</dt>
            <dd className="mono">+{m.rebaAdj}</dd>
          </div>
          {mode === 'replay' && (
            <div>
              <dt>Published UW-IOM REBA</dt>
              <dd className="mono">{m.truth != null ? Number(m.truth).toFixed(0) : '—'}</dd>
            </div>
          )}
        </dl>
      </section>

      {/* Benchmark Deviation Alerts */}
      <section className="panel">
        <div className="panel-head">
          <h2>Benchmark Deviation Alerts</h2>
          <button type="button" className="link-btn" onClick={onClearAlerts}>
            Clear
          </button>
        </div>
        <div className="alert-feed" role="log" aria-live="polite">
          {alerts.length === 0 ? (
            <div className="alert-empty">No posture or NIOSH deviations logged in this session.</div>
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
          <h2>Correct Position to Lift Weight</h2>
          <span className="badge-subtle">Ideal Squat</span>
        </div>
        <div className="squat-guide">
          <svg
            width="92"
            height="102"
            viewBox="0 0 100 110"
            className="squat-svg"
            aria-label="Ideal squat lift posture diagram"
          >
            <line x1="10" y1="100" x2="90" y2="100" stroke="#cbd5e1" strokeWidth="2" />
            <rect
              x="56"
              y="64"
              width="24"
              height="22"
              rx="2"
              fill="#0f5c5c"
              fillOpacity="0.12"
              stroke="#0f5c5c"
              strokeWidth="1.8"
            />
            <text
              x="68"
              y="79"
              fill="#0f5c5c"
              fontSize="9"
              textAnchor="middle"
              fontWeight="700"
              fontFamily="ui-monospace, monospace"
            >
              W
            </text>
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
              <span>Keep back straight (Trunk &lt; 35&deg;)</span>
            </li>
            <li className={m.checks.kneeOk ? 'ok' : 'bad'}>
              <span className="chk-mark mono">{m.checks.kneeOk ? 'PASS' : 'FAIL'}</span>
              <span>Bend knees, not spine (Squat)</span>
            </li>
            <li className={m.checks.twistOk ? 'ok' : 'bad'}>
              <span className="chk-mark mono">{m.checks.twistOk ? 'PASS' : 'FAIL'}</span>
              <span>Avoid torso twist (&lt; 20&deg;)</span>
            </li>
            <li className={m.checks.loadOk ? 'ok' : 'bad'}>
              <span className="chk-mark mono">{m.checks.loadOk ? 'PASS' : 'FAIL'}</span>
              <span>Keep load close (LI &le; 1.0)</span>
            </li>
          </ul>
        </div>
      </section>
    </aside>
  );
}
