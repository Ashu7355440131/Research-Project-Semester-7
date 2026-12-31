import React, { useEffect, useRef, useState } from 'react';

export default function TimelineChart({ recording, series, frameIdx, onSeek }) {
  const canvasRef = useRef(null);
  const wrapRef = useRef(null);
  const [channel, setChannel] = useState('physics'); // 'physics' | 'mechanics' | 'niosh'

  useEffect(() => {
    const canvas = canvasRef.current;
    const wrap = wrapRef.current;
    if (!canvas || !wrap) return;

    const draw = () => {
      const rect = wrap.getBoundingClientRect();
      const dpr = window.devicePixelRatio || 1;
      const w = Math.max(1, Math.round(rect.width));
      const h = 168;
      if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {
        canvas.width = Math.round(w * dpr);
        canvas.height = Math.round(h * dpr);
      }
      const ctx = canvas.getContext('2d');
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx.clearRect(0, 0, w, h);

      if (!recording || !series.length) return;

      const left = 40;
      const right = 42;
      const top = 14;
      const bottom = 24;
      const pw = w - left - right;
      const ph = h - top - bottom;
      const times = recording.times;
      const endT = Math.max(times[times.length - 1] || 0.1, 0.1);

      const mx = (t) => left + (t / endT) * pw;
      const isReplay15 = recording.kind === 'replay15';

      const myScore = (v) => top + ((100 - Math.min(100, Math.max(0, v))) / 100) * ph;
      const myTorque = (v) => top + ((250 - Math.min(250, Math.max(0, v))) / 250) * ph;
      const myEffMass = (v) => top + ((35 - Math.min(35, Math.max(0, v))) / 35) * ph;
      const myLi = (v) => top + (((isReplay15 ? 3.5 : 3.0) - Math.min(isReplay15 ? 3.5 : 3.0, Math.max(0, v))) / (isReplay15 ? 3.5 : 3.0)) * ph;
      const myReba = (v) => top + ((15 - v) / 14) * ph;

      ctx.font = '10px ui-monospace, SFMono-Regular, monospace';

      if (channel === 'physics') {
        ctx.textAlign = 'right';
        for (const sv of [0, 35, 65, 100]) {
          const y = myScore(sv);
          ctx.strokeStyle = sv === 65 ? '#fecaca' : sv === 35 ? '#fde68a' : '#eef1f4';
          ctx.lineWidth = 1;
          ctx.beginPath();
          ctx.moveTo(left, y);
          ctx.lineTo(w - right, y);
          ctx.stroke();
          ctx.fillStyle = sv === 65 ? '#cf222e' : sv === 35 ? '#9a6700' : '#6e7781';
          ctx.fillText(String(sv), left - 6, y + 3);
        }
        ctx.textAlign = 'left';
        ctx.fillStyle = '#cf222e';
        ctx.fillText('High', w - right + 5, myScore(65) + 3);
        ctx.fillStyle = '#9a6700';
        ctx.fillText('Warn', w - right + 5, myScore(35) + 3);
      } else if (channel === 'mechanics') {
        ctx.textAlign = 'right';
        for (const tv of [0, 75, 150, 250]) {
          const y = myTorque(tv);
          ctx.strokeStyle = tv === 150 ? '#fecaca' : '#eef1f4';
          ctx.lineWidth = 1;
          ctx.beginPath();
          ctx.moveTo(left, y);
          ctx.lineTo(w - right, y);
          ctx.stroke();
          ctx.fillStyle = tv === 150 ? '#cf222e' : '#6e7781';
          ctx.fillText(`${tv}`, left - 6, y + 3);
        }
        ctx.textAlign = 'left';
        for (const mv of [0, 15, 23, 35]) {
          const y = myEffMass(mv);
          ctx.fillStyle = mv === 23 ? '#0f5c5c' : '#8b949e';
          ctx.fillText(`${mv}kg`, w - right + 5, y + 3);
        }
      } else if (isReplay15) {
        ctx.textAlign = 'right';
        for (const lv of [0, 1, 1.5, 2, 3]) {
          const y = myLi(lv);
          ctx.strokeStyle = lv === 1 || lv === 2 ? '#dfe3e8' : '#eef1f4';
          ctx.lineWidth = 1;
          ctx.beginPath();
          ctx.moveTo(left, y);
          ctx.lineTo(w - right, y);
          ctx.stroke();
          ctx.fillStyle = lv === 1.5 ? '#cf222e' : '#6e7781';
          ctx.fillText(lv.toFixed(1), left - 6, y + 3);
        }
      } else {
        ctx.textAlign = 'right';
        for (const v of [1, 4, 7, 11, 15]) {
          const y = myReba(v);
          ctx.strokeStyle = v === 4 || v === 7 ? '#dfe3e8' : '#eef1f4';
          ctx.lineWidth = 1;
          ctx.beginPath();
          ctx.moveTo(left, y);
          ctx.lineTo(w - right, y);
          ctx.stroke();
          ctx.fillStyle = '#6e7781';
          ctx.fillText(String(v), left - 6, y + 3);
        }
        ctx.textAlign = 'left';
        for (const liVal of [0, 1, 1.5, 3]) {
          const y = myLi(liVal);
          ctx.fillStyle = liVal === 1.5 ? '#cf222e' : '#8b949e';
          ctx.fillText(liVal.toFixed(1), w - right + 6, y + 3);
        }
      }

      // Time axis ticks
      ctx.textAlign = 'center';
      ctx.fillStyle = '#6e7781';
      for (let i = 0; i <= 4; i++) {
        const t = (endT * i) / 4;
        ctx.fillText(`${t.toFixed(1)}s`, mx(t), h - 6);
      }

      const drawLine = (vals, mapY, color, width = 1.7, dashed = false) => {
        ctx.save();
        ctx.strokeStyle = color;
        ctx.lineWidth = width;
        if (dashed) ctx.setLineDash([4, 3]);
        ctx.beginPath();
        let started = false;
        for (let i = 0; i < vals.length; i++) {
          const val = vals[i];
          if (val == null || !Number.isFinite(val)) {
            started = false;
            continue;
          }
          const x = mx(times[i]);
          const y = mapY(val);
          if (!started || (i > 0 && times[i] - times[i - 1] > 0.35)) {
            ctx.moveTo(x, y);
            started = true;
          } else {
            ctx.lineTo(x, y);
          }
        }
        ctx.stroke();
        ctx.restore();
      };

      if (channel === 'physics') {
        drawLine(
          series.map((m) => (m.isValid && m.physics ? m.physics.compactScore : null)),
          myScore,
          '#0f5c5c',
          2.1,
          false
        );
        drawLine(
          series.map((m) => (m.isValid ? m.physAiScore : null)),
          myScore,
          '#2563eb',
          1.6,
          true
        );
      } else if (channel === 'mechanics') {
        drawLine(
          series.map((m) => (m.isValid && m.physics ? m.physics.tauDynNm : null)),
          myTorque,
          '#cf222e',
          1.9,
          false
        );
        drawLine(
          series.map((m) => (m.isValid && m.physics ? m.physics.mEffKg : null)),
          myEffMass,
          '#0f5c5c',
          1.7,
          true
        );
      } else if (isReplay15) {
        drawLine(
          series.map((m) => (m.isValid ? m.li : null)),
          myLi,
          '#cf222e',
          1.6,
          true
        );
        drawLine(
          series.map((m) => (m.isValid ? m.v5Li : null)),
          myLi,
          '#0f5c5c',
          2.2,
          false
        );
      } else {
        drawLine(series.map((m) => m.truth), myReba, '#9a6700', 1.5, true);
        drawLine(series.map((m) => m.li), myLi, '#cf222e', 1.5, false);
        drawLine(series.map((m) => m.v5Li), myLi, '#2563eb', 1.5, true);
        drawLine(series.map((m) => m.stgcnScore), myReba, '#0f5c5c', 2.0, false);
      }

      // Playhead cursor
      const curX = mx(times[frameIdx] ?? 0);
      ctx.strokeStyle = '#161b22';
      ctx.lineWidth = 1.2;
      ctx.setLineDash([3, 3]);
      ctx.beginPath();
      ctx.moveTo(curX, top);
      ctx.lineTo(curX, h - bottom);
      ctx.stroke();
      ctx.setLineDash([]);
    };

    draw();
    const ro = new ResizeObserver(draw);
    ro.observe(wrap);
    return () => ro.disconnect();
  }, [recording, series, frameIdx, channel]);

  const handleClick = (e) => {
    if (!recording?.times?.length || !canvasRef.current) return;
    const rect = canvasRef.current.getBoundingClientRect();
    const left = 40;
    const right = 42;
    const ratio = Math.max(0, Math.min(1, (e.clientX - rect.left - left) / (rect.width - left - right)));
    const targetT = ratio * (recording.times[recording.times.length - 1] || 0);
    const arr = recording.times;
    let lo = 0;
    let hi = arr.length - 1;
    while (lo < hi) {
      const mid = (lo + hi) >> 1;
      if (arr[mid] < targetT) lo = mid + 1;
      else hi = mid;
    }
    const best = lo > 0 && Math.abs(arr[lo - 1] - targetT) < Math.abs(arr[lo] - targetT) ? lo - 1 : lo;
    onSeek(best);
  };

  return (
    <div className="panel timeline-panel" ref={wrapRef}>
      <div className="panel-head">
        <div className="segmented mini" role="group" aria-label="Timeline channel">
          <button
            type="button"
            className={`seg-btn ${channel === 'physics' ? 'active' : ''}`}
            onClick={() => setChannel('physics')}
          >
            Compact Risk (0&ndash;100)
          </button>
          <button
            type="button"
            className={`seg-btn ${channel === 'mechanics' ? 'active' : ''}`}
            onClick={() => setChannel('mechanics')}
          >
            Torque &amp; Eff. Mass
          </button>
          <button
            type="button"
            className={`seg-btn ${channel === 'niosh' ? 'active' : ''}`}
            onClick={() => setChannel('niosh')}
          >
            NIOSH &amp; ST-GCN
          </button>
        </div>

        <div className="chart-legend">
          {channel === 'physics' ? (
            <>
              <span><i className="sw-stgcn" /> Compact Risk(t)</span>
              <span><i className="sw-v5" /> Causal Physics ST-GCN</span>
            </>
          ) : channel === 'mechanics' ? (
            <>
              <span><i className="sw-li" /> &tau;<sub>dyn</sub> (N&middot;m, L)</span>
              <span><i className="sw-stgcn" /> m<sub>eff</sub> (kg, R)</span>
            </>
          ) : (
            <>
              <span><i className="sw-stgcn" /> ST-GCN v5 / v4</span>
              <span><i className="sw-li" /> NIOSH LI</span>
            </>
          )}
        </div>
      </div>
      <canvas
        ref={canvasRef}
        className="timeline-canvas"
        onClick={handleClick}
        title="Click anywhere on the timeline to jump to that frame"
      />
    </div>
  );
}
