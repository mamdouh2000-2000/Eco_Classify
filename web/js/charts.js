(() => {
  const COLORS = {
    mint: '#7cf2c7', cyan: '#58e7e1', violet: '#b5a0ff', orange: '#ffbd85',
    red: '#ff7f93', grid: 'rgba(139,173,182,.14)', text: '#6e8a93', track: '#1a3441',
  };

  function setup(canvas) {
    if (!canvas) return null;
    const rect = canvas.getBoundingClientRect();
    if (!rect.width || !rect.height) return null;
    const scale = Math.min(window.devicePixelRatio || 1, 2);
    canvas.width = Math.round(rect.width * scale);
    canvas.height = Math.round(rect.height * scale);
    const ctx = canvas.getContext('2d');
    ctx.setTransform(scale, 0, 0, scale, 0, 0);
    return { ctx, width: rect.width, height: rect.height };
  }

  function donut(canvas, values, colors) {
    const p = setup(canvas);
    if (!p) return;
    const { ctx, width, height } = p;
    ctx.clearRect(0, 0, width, height);
    const total = values.reduce((s, v) => s + Math.max(0, v), 0);
    const radius = Math.min(width, height) * 0.37;
    const cx = width / 2, cy = height / 2;
    ctx.lineWidth = Math.max(10, Math.min(width, height) * 0.075);
    ctx.lineCap = 'round';
    ctx.beginPath(); ctx.arc(cx, cy, radius, 0, Math.PI * 2); ctx.strokeStyle = COLORS.track; ctx.stroke();
    if (!total) return;
    let angle = -Math.PI / 2;
    values.forEach((value, idx) => {
      if (value <= 0) return;
      const next = angle + (value / total) * Math.PI * 2;
      ctx.beginPath(); ctx.arc(cx, cy, radius, angle + 0.025, next - 0.025);
      ctx.strokeStyle = colors[idx] || COLORS.cyan;
      ctx.shadowColor = colors[idx] || COLORS.cyan; ctx.shadowBlur = 9; ctx.stroke(); ctx.shadowBlur = 0;
      angle = next;
    });
  }

  function responseBars(canvas, averageSeconds = 1.48, targetSeconds = 1.0) {
    const p = setup(canvas);
    if (!p) return;
    const { ctx, width, height } = p;
    ctx.clearRect(0, 0, width, height);
    const left = 42, right = 20, top = 20, bottom = 34;
    const ch = height - top - bottom, cw = width - left - right, max = 2.0;
    ctx.font = '10px "DM Mono", monospace'; ctx.textBaseline = 'middle';
    [0, 0.5, 1, 1.5, 2].forEach((tick) => {
      const y = top + ch - (tick / max) * ch;
      ctx.strokeStyle = COLORS.grid; ctx.beginPath(); ctx.moveTo(left, y); ctx.lineTo(width - right, y); ctx.stroke();
      ctx.fillStyle = COLORS.text; ctx.textAlign = 'right'; ctx.fillText(`${tick.toFixed(1)}s`, left - 8, y);
    });
    const ty = top + ch - (targetSeconds / max) * ch;
    ctx.save(); ctx.setLineDash([5, 4]); ctx.strokeStyle = COLORS.orange; ctx.lineWidth = 1.5;
    ctx.beginPath(); ctx.moveTo(left, ty); ctx.lineTo(width - right, ty); ctx.stroke(); ctx.restore();
    ctx.fillStyle = COLORS.orange; ctx.textAlign = 'right'; ctx.fillText(`TARGET ${targetSeconds.toFixed(1)}s`, width - right, ty - 10);

    const bw = Math.min(112, cw * 0.28), x = left + cw * 0.31, bh = (averageSeconds / max) * ch, y = top + ch - bh;
    const grad = ctx.createLinearGradient(0, y, 0, y + bh);
    grad.addColorStop(0, COLORS.cyan); grad.addColorStop(1, 'rgba(76,163,166,.32)');
    ctx.fillStyle = grad; ctx.beginPath(); ctx.roundRect(x, y, bw, bh, [7, 7, 2, 2]); ctx.fill();
    ctx.fillStyle = '#d9fff5'; ctx.textAlign = 'center'; ctx.font = 'bold 12px "DM Mono", monospace';
    ctx.fillText(`${averageSeconds.toFixed(2)}s`, x + bw / 2, y - 13);
    ctx.fillStyle = COLORS.text; ctx.font = '10px "DM Mono", monospace';
    ctx.fillText('REPORTED AVG', x + bw / 2, height - 14);
  }

  function categoryBars(canvas, values) {
    const p = setup(canvas);
    if (!p) return;
    const { ctx, width, height } = p;
    ctx.clearRect(0, 0, width, height);
    const names = ['Plastic', 'Glass', 'Paper', 'Metal'];
    const colors = [COLORS.mint, COLORS.cyan, COLORS.violet, COLORS.orange];
    const max = Math.max(1, ...values);
    const top = 8, left = 55, right = 28, gap = 8;
    const barH = Math.max(10, (height - top - gap * 3) / 4 - 5);
    const maxW = width - left - right;
    ctx.font = '9px "DM Mono", monospace';
    names.forEach((name, idx) => {
      const y = top + idx * (barH + gap);
      ctx.fillStyle = COLORS.text; ctx.textAlign = 'right'; ctx.textBaseline = 'middle';
      ctx.fillText(name.toUpperCase(), left - 9, y + barH / 2);
      ctx.fillStyle = 'rgba(113,151,161,.12)'; ctx.beginPath(); ctx.roundRect(left, y, maxW, barH, 4); ctx.fill();
      const bw = (values[idx] / max) * maxW;
      if (bw > 0) {
        ctx.fillStyle = colors[idx]; ctx.beginPath(); ctx.roundRect(left, y, bw, barH, 4); ctx.fill();
      }
      ctx.fillStyle = '#d5e5e0'; ctx.textAlign = 'left';
      ctx.fillText(String(values[idx]), Math.min(width - 17, left + bw + 7), y + barH / 2);
    });
  }

  function renderUltrasonicGraph(canvas, ring, fullThreshold = 15) {
    const p = setup(canvas);
    if (!p) return;
    const { ctx, width, height } = p;
    ctx.clearRect(0, 0, width, height);
    const left = 36, right = 12, top = 16, bottom = 22;
    const ch = height - top - bottom, cw = width - left - right, maxCm = 50;
    ctx.font = '9px "DM Mono", monospace'; ctx.textBaseline = 'middle';
    [0, 15, 30, 45].forEach(v => {
      const y = top + ch - (v / maxCm) * ch;
      ctx.strokeStyle = COLORS.grid; ctx.beginPath(); ctx.moveTo(left, y); ctx.lineTo(width - right, y); ctx.stroke();
      ctx.fillStyle = COLORS.text; ctx.textAlign = 'right'; ctx.fillText(`${v}cm`, left - 5, y);
    });
    const ty = top + ch - (Math.min(maxCm, fullThreshold) / maxCm) * ch;
    ctx.save(); ctx.setLineDash([5, 4]); ctx.strokeStyle = COLORS.red; ctx.lineWidth = 1.4;
    ctx.beginPath(); ctx.moveTo(left, ty); ctx.lineTo(width - right, ty); ctx.stroke(); ctx.restore();
    ctx.fillStyle = COLORS.red; ctx.textAlign = 'right'; ctx.fillText(`FULL <= ${fullThreshold}cm`, width - right, ty - 8);

    if (!ring || ring.length < 2) return;
    const series = [
      { key: 'us1', col: COLORS.mint, dash: [] },
      { key: 'us2', col: COLORS.cyan, dash: [] },
      { key: 'us3', col: COLORS.violet, dash: [4, 3] },
      { key: 'us4', col: COLORS.orange, dash: [4, 3] },
    ];
    series.forEach(s => {
      ctx.save(); ctx.strokeStyle = s.col; ctx.lineWidth = 1.8; ctx.setLineDash(s.dash);
      ctx.beginPath();
      let started = false;
      ring.forEach((pt, i) => {
        const val = pt[s.key];
        if (val == null || Number.isNaN(Number(val))) { started = false; return; }
        const x = left + (i / Math.max(1, ring.length - 1)) * cw;
        const y = top + ch - (Math.min(maxCm, Math.max(0, Number(val))) / maxCm) * ch;
        if (!started) { ctx.moveTo(x, y); started = true; } else ctx.lineTo(x, y);
      });
      ctx.stroke(); ctx.restore();
    });
  }

  function renderDigitalGraph(canvas, ring) {
    const p = setup(canvas);
    if (!p) return;
    const { ctx, width, height } = p;
    ctx.clearRect(0, 0, width, height);
    const left = 48, right = 12, top = 16, bottom = 20;
    const ch = height - top - bottom, cw = width - left - right;
    const lanes = [
      { key: 'ir', label: 'IR', col: COLORS.violet, yBase: top + ch * 0.28 },
      { key: 'ind', label: 'METAL', col: COLORS.orange, yBase: top + ch * 0.62 },
      { key: 'motor', label: 'MOTOR', col: COLORS.mint, yBase: top + ch * 0.94, scale: 100 },
    ];
    ctx.font = '9px "DM Mono", monospace'; ctx.textBaseline = 'middle';
    lanes.forEach(l => {
      ctx.fillStyle = l.col; ctx.textAlign = 'right'; ctx.fillText(l.label, left - 6, l.yBase - 8);
      ctx.strokeStyle = COLORS.grid; ctx.beginPath(); ctx.moveTo(left, l.yBase); ctx.lineTo(width - right, l.yBase); ctx.stroke();
      if (!ring || ring.length < 2) return;
      ctx.strokeStyle = l.col; ctx.lineWidth = 1.8; ctx.beginPath();
      ring.forEach((pt, i) => {
        const x = left + (i / Math.max(1, ring.length - 1)) * cw;
        const raw = Number(pt[l.key] || 0);
        const norm = l.scale ? Math.min(1, raw / l.scale) : (raw ? 1 : 0);
        const y = l.yBase - norm * (ch * 0.22);
        if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
      });
      ctx.stroke();
    });
  }

  function renderBaseline() {
    donut(document.getElementById('ai-chart'), [26, 4], [COLORS.mint, COLORS.red]);
    responseBars(document.getElementById('response-chart'), 1.48, 1.0);
    donut(document.getElementById('sorting-chart'), [14, 1], [COLORS.mint, COLORS.red]);
    donut(document.getElementById('iot-chart'), [29, 1], [COLORS.cyan, COLORS.red]);
  }

  function renderLive(values = [0, 0, 0, 0]) {
    categoryBars(document.getElementById('live-category-chart'), values);
  }

  window.EcoCharts = { renderBaseline, renderLive, renderUltrasonicGraph, renderDigitalGraph };
  window.addEventListener('resize', () => {
    renderBaseline();
    renderLive(window.EcoState?.categoryValues || [0, 0, 0, 0]);
    if (window.EcoState?.ring) {
      renderUltrasonicGraph(document.getElementById('live-us-chart'), window.EcoState.ring, window.EcoState.fullThreshold || 15);
      renderDigitalGraph(document.getElementById('live-digital-chart'), window.EcoState.ring);
    }
  });
})();
