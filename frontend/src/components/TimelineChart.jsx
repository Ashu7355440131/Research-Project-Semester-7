import React, { useEffect, useRef } from 'react';

export default function TimelineChart({ recording, series, frameIdx, onSeek }) {
  const canvasRef = useRef(null);
  const wrapRef = useRef(null);

  useEffect(() => {
    const canvas = canvasRef.current;
    const wrap = wrapRef.current;
    if (!canvas || !wrap) return;

    const draw = () => {
      const rect = wrap.getBoundingClientRect();
      const dpr = window.devicePixelRatio || 1;
      const w = Math.max(1, Math.round(rect.width));
      const h = 164;
      if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {
        canvas.width = Math.round(w * dpr);
        canvas.height = Math.round(h * dpr);
      }
      const ctx = canvas.getContext('2d');
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx.clearRect(0, 0, w, h);

      if (!recording || !series.length) return;

      const left = 36;
      const right = 38;
      const top = 14;
      const bottom = 24;
      const pw = w - left - right;
      const ph = h - top - bottom;
      const times = recording.times;
      const endT = Math.max(times[times.length - 1] || 0.1, 0.1);

      const mx = (t) => left + (t / endT) * pw;
      const isReplay15 = recording.kind === 'replay15';
      const myReba = (v) => top + ((15 - v) / 14) * ph;
      const myLi = (v) => top + (((isReplay15 ? 3.5 : 3.0) - Math.min(isReplay15 ? 3.5 : 3.0, Math.max(0, v))) / (isReplay15 ? 3.5 : 3.0)) * ph;

      ctx.font = '10px ui-monospace, SFMono-Regular, monospace';
      if (isReplay15) {
        // Horizontal NIOSH & AI LI gridlines (0 .. 3.5)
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
        // Horizontal REBA gridlines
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

        // Right axis ticks for LI (0..3)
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

      if (isReplay15) {
        // Weight-aware NIOSH benchmark LI
        drawLine(
          series.map((m) => (m.isValid ? m.li : null)),
          myLi,
          '#cf222e',
          1.6,
          true
        );
        // Weight-aware ST-GCN v5 AI LI
        drawLine(
          series.map((m) => (m.isValid ? m.v5Li : null)),
          myLi,
          '#0f5c5c',
          2.2,
          false
        );
      } else {
        // Ground-truth published REBA
        drawLine(
          series.map((m) => m.truth),
          myReba,
          '#9a6700',
          1.5,
          true
        );
        // Weight-aware NIOSH LI
        drawLine(
          series.map((m) => m.li),
          myLi,
          '#cf222e',
          1.5,
          false
        );
        // Weight-aware ST-GCN v5 AI LI
        drawLine(
          series.map((m) => m.v5Li),
          myLi,
          '#2563eb',
          1.5,
          true
        );
        // ST-GCN v4 predicted REBA
        drawLine(
          series.map((m) => m.stgcnScore),
          myReba,
          '#0f5c5c',
          2.0,
          false
        );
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
  }, [recording, series, frameIdx]);

  const handleClick = (e) => {
    if (!recording?.times?.length || !canvasRef.current) return;
    const rect = canvasRef.current.getBoundingClientRect();
    const left = 36;
    const right = 38;
    const ratio = Math.max(0, Math.min(1, (e.clientX - rect.left - left) / (rect.width - left - right)));
    const targetT = ratio * (recording.times[recording.times.length - 1] || 0);
    // Binary search nearest frame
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

  const isReplay15 = recording?.kind === 'replay15';

  return (
    <div className="panel timeline-panel" ref={wrapRef}>
      <div className="panel-head">
        <h2>{isReplay15 ? 'Synchronized Weight-Aware AI & NIOSH Timeline' : 'Synchronized Risk & REBA Timeline'}</h2>
        <div className="chart-legend">
          {isReplay15 ? (
            <>
              <span><i className="sw-stgcn" /> ST-GCN v5 AI LI</span>
              <span><i className="sw-li" /> NIOSH Benchmark LI</span>
            </>
          ) : (
            <>
              <span><i className="sw-stgcn" /> ST-GCN v4 REBA (L)</span>
              <span><i className="sw-truth" /> Published REBA (L)</span>
              <span><i className="sw-li" /> NIOSH LI (R)</span>
              <span><i className="sw-v5" /> ST-GCN v5 AI LI (R)</span>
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
