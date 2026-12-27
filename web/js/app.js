(() => {
  const $ = (id) => document.getElementById(id);
  const esc = (s) => String(s ?? '').replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));

  const isGhPages = window.location.hostname.endsWith('github.io');
  const isHttps = window.location.protocol === 'https:';

  const S = {
    backendOrigin: isGhPages ? '' : window.location.origin,
    offlineCloud: false,
    ws: null,
    pollTimer: null,
    probeTimer: null,
    camMode: 'standby', // pi | browser | upload | standby
    browserStream: null,
    uploadedFile: null,
    reports: {},
    categoryValues: [0, 0, 0, 0],
    ring: [],
    fullThreshold: 15,
    voiceLang: 'en',
    lastDetection: null,
    activePage: 'overview', autoLive: false, autoTimer: null, autoState: 'READY', prevThumb: null, emptyTicks: 0, lastUiSeq: 0, autoBusy: false,
  };
  window.EcoState = S;

  const apiBase = () => S.backendOrigin || '';
  const fullUrl = (u) => (!u || u.startsWith('http') || u.startsWith('./') || u.startsWith('data:')) ? u : (apiBase() + u);

  function toast(msg) {
    if (!msg) return;
    const t = $('toast');
    t.textContent = msg;
    t.classList.add('show');
    clearTimeout(t._tm);
    t._tm = setTimeout(() => t.classList.remove('show'), 3600);
  }

  async function api(path, opts = {}) {
    if (S.offlineCloud) throw new Error('Raspberry Pi is currently offline (24/7 GitHub Cloud Analytics Mode).');
    const r = await fetch(apiBase() + path, opts);
    const data = await r.json().catch(() => ({}));
    if (!r.ok) throw new Error(data.detail || data.message || `HTTP ${r.status}`);
    return data;
  }

  function postJSON(path, body) {
    return api(path, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) });
  }

  // ---- Navigation (6 Clean Pages) ----
  function openPage(name) {
    S.activePage = name;
    document.querySelectorAll('.page-section').forEach((sec) => sec.classList.remove('active-page'));
    document.querySelectorAll('.nav-link').forEach((a) => a.classList.toggle('active', a.dataset.page === name));
    const target = $(`page-${name}`);
    if (target) target.classList.add('active-page');
    $('main-nav')?.classList.remove('open');
    window.scrollTo({ top: 0, behavior: 'smooth' });
    setTimeout(() => {
      if (name === 'analytics') window.EcoCharts?.renderBaseline();
      if (name === 'vision') window.EcoCharts?.renderLive(S.categoryValues);
      if (name === 'hardware') {
        window.EcoCharts?.renderUltrasonicGraph($('live-us-chart'), S.ring, S.fullThreshold);
        window.EcoCharts?.renderDigitalGraph($('live-digital-chart'), S.ring);
      }
      if (name === 'leaderboard') refreshEvents();
    }, 60);
  }

  // ---- Render Hardware & Sensor Telemetry ----
  function applyHardware(hw) {
    if (!hw) return;
    S.ring = hw.history_ring || [];
    S.fullThreshold = Number(hw.bin_full_threshold_cm || 15);

    const isSim = Boolean(hw.simulation_mode || hw.has_manual_overrides);
    const banner = $('hw-mode-banner');
    if (banner) banner.classList.toggle('sim-active', isSim);
    const mb = $('hw-mode-badge');
    if (mb) { mb.textContent = hw.mode || 'REAL HARDWARE MODE'; mb.className = 'mode-badge' + (isSim ? ' sim' : ''); }
    if ($('ov-mode-label')) $('ov-mode-label').textContent = hw.mode || 'REAL HARDWARE MODE';

    if ($('telemetry-time')) $('telemetry-time').textContent = `PI UPTIME ${Math.floor((hw.uptime_seconds || 0) / 60)}m · ${hw.timestamp?.slice(11) || ''}`;
    if ($('chk-hw-arm')) $('chk-hw-arm').checked = Boolean(hw.hardware_outputs_enabled);
    if ($('chk-auto-sort')) $('chk-auto-sort').checked = Boolean(hw.auto_sort_enabled);
    if ($('chk-sim-mode')) $('chk-sim-mode').checked = Boolean(hw.simulation_mode);
    if ($('chk-s3-inv') && hw.servos?.inverted) $('chk-s3-inv').checked = Boolean(hw.servos.inverted[3]);
    if ($('rng-bin-thr')) { $('rng-bin-thr').value = S.fullThreshold; $('lbl-bin-thr').textContent = `${S.fullThreshold} cm`; }

    // 4 Ultrasonics
    const us = hw.ultrasonics || {};
    ['us1', 'us2', 'us3', 'us4'].forEach((k, idx) => {
      const u = us[k] || {};
      const n = idx + 1;
      const stEl = $(`${k}-state`);
      if (stEl) {
        stEl.textContent = u.full ? 'FULL ALERT' : (u.status || '—');
        stEl.classList.toggle('live', u.status === 'LIVE' && !u.full);
      }
      if ($(`${k}-tag`) && idx < 2) {
        $(`${k}-tag`).textContent = u.is_simulated ? 'SIMULATED DATA' : (idx === 0 ? 'REAL GPIO5/6' : 'REAL GPIO13/16');
        $(`${k}-tag`).className = u.is_simulated ? 'sim-tag' : 'live-tag';
      }
      if ($(`${k}-reading`)) $(`${k}-reading`).innerHTML = `${u.distance_cm != null ? u.distance_cm : '—'} <i>cm</i>`;
      if ($(`bin${n}-fill-bar`)) $(`bin${n}-fill-bar`).style.width = `${u.fill_pct != null ? u.fill_pct : 0}%`;
      if ($(`bin${n}-fill-label`)) $(`bin${n}-fill-label`).textContent = u.fill_pct != null ? `Fill: ${u.fill_pct}% · ${u.full ? '🚨 EMPTY BIN NOW' : 'OK'}` : `${u.status || 'No reading'} (${u.pins || ''})`;
    });

    // IR & Inductive
    const ir = hw.ir || {};
    if ($('ir-state')) { $('ir-state').textContent = ir.status || '—'; $('ir-state').classList.toggle('live', ir.status === 'LIVE'); }
    if ($('ir-reading')) $('ir-reading').textContent = ir.state || '—';
    const ind = hw.inductive || {};
    if ($('inductive-state')) { $('inductive-state').textContent = ind.status || '—'; $('inductive-state').classList.toggle('live', ind.status === 'LIVE'); }
    if ($('inductive-reading')) $('inductive-reading').textContent = ind.state || '—';

    // Motor & Servos
    const m = hw.motor || {};
    if ($('motor-state')) { $('motor-state').textContent = m.state || 'STOPPED'; $('motor-state').classList.toggle('live', m.running); }
    if ($('motor-run-state')) $('motor-run-state').textContent = m.state || 'STOPPED';
    if ($('motor-speed')) $('motor-speed').textContent = `${m.speed_percent ?? 0}%`;
    if ($('motor-speed-line')) $('motor-speed-line').style.width = `${m.speed_percent ?? 0}%`;
    if ($('ov-motor')) $('ov-motor').textContent = m.running ? `RUN ${m.speed_percent}%` : (m.state || 'STOPPED');

    const sv = hw.servos || {};
    if ($('servo-driver-state')) { $('servo-driver-state').textContent = sv.driver_status || 'PCA9685'; $('servo-driver-state').classList.toggle('live', sv.driver_online); }
    [1, 2, 3].forEach((sid) => {
      const ang = sv.angles?.[sid] ?? sv.angles?.[String(sid)] ?? 90;
      if ($(`servo${sid}-angle`)) $(`servo${sid}-angle`).textContent = `${ang}°`;
    });

    // LCD
    const lcd = hw.lcd || {};
    if ($('lcd-status')) $('lcd-status').textContent = lcd.status || 'I2C LCD';
    if ($('lcd-line1')) $('lcd-line1').textContent = lcd.line_1 || 'ECO CLASSIFY AI';
    if ($('lcd-line2')) $('lcd-line2').textContent = lcd.line_2 || 'STANDBY';

    // Sensor AI 10-State Prediction
    const sai = hw.sensor_ai || {};
    const aiLabel = `${sai.state_name || 'IDLE_STANDBY'} (${Math.round((sai.confidence || 0) * 100)}%)`;
    if ($('hw-ai-state-badge')) { $('hw-ai-state-badge').textContent = `SENSOR AI: ${aiLabel}`; $('hw-ai-state-badge').className = 'mode-badge' + ((sai.alert_level || 0) >= 2 ? ' danger' : ((sai.alert_level || 0) === 1 ? ' sim' : '')); }
    if ($('ov-ai-state')) $('ov-ai-state').textContent = sai.state_name || 'IDLE_STANDBY';
    if ($('lab-ai-pred')) $('lab-ai-pred').textContent = `${sai.display_name || sai.state_name} · ${(sai.confidence * 100).toFixed(1)}% (${sai.inference_ms ?? 0.06} ms)`;
    if ($('lab-ai-advice')) $('lab-ai-advice').textContent = sai.advice || '';
    document.querySelectorAll('.scenario-btn').forEach((b) => b.classList.toggle('active-sim', Number(b.dataset.sid) === hw.sim_scenario_id));

    if (S.activePage === 'hardware') {
      window.EcoCharts?.renderUltrasonicGraph($('live-us-chart'), S.ring, S.fullThreshold);
      window.EcoCharts?.renderDigitalGraph($('live-digital-chart'), S.ring);
    }
  }

  function applyMetrics(m) {
    if (!m) return;
    const bc = m.by_category || {};
    S.categoryValues = ['Plastic', 'Glass', 'Paper', 'Metal'].map((k) => Number(bc[k] || 0));
    if ($('ov-det')) $('ov-det').textContent = m.total_detections ?? 0;
    if ($('ov-sorted')) $('ov-sorted').textContent = `${m.total_sorted ?? 0} sorted`;
    if ($('ov-pts')) $('ov-pts').textContent = m.total_points_awarded ?? 0;
    if ($('live-total')) $('live-total').textContent = `${m.total_detections ?? 0} DETECTIONS`;
    ['plastic', 'glass', 'paper', 'metal'].forEach((k) => {
      const cap = k[0].toUpperCase() + k.slice(1);
      if ($(`live-${k}`)) $(`live-${k}`).textContent = bc[cap] || 0;
    });
    window.EcoCharts?.renderLive(S.categoryValues);
  }

  function applyModelStatus(mod) {
    if (!mod) return;
    if ($('vis-colab-badge')) {
      $('vis-colab-badge').textContent = mod.colab_online ? 'COLAB GPU YOLO: ONLINE' : (mod.colab_url ? 'COLAB GPU: OFFLINE' : 'COLAB GPU: NOT SET');
      $('vis-colab-badge').className = 'mode-badge' + (mod.colab_online ? '' : ' sim');
    }
    if ($('vis-gemini-badge')) {
      $('vis-gemini-badge').textContent = mod.gemini_vision_ready ? `GEMINI VISION: READY` : 'GEMINI VISION: SET KEY';
      $('vis-gemini-badge').className = 'mode-badge' + (mod.gemini_vision_ready ? '' : ' sim');
    }
    if ($('vis-ai-conf')) $('vis-ai-conf').textContent = mod.ai_confidence ?? 0.35;
    if ($('vis-sort-conf')) $('vis-sort-conf').textContent = mod.sort_min_confidence ?? 0.75;
    if ($('in-colab-url') && mod.colab_url && !$('in-colab-url').value) $('in-colab-url').value = mod.colab_url;
    if ($('set-colab-st')) $('set-colab-st').textContent = mod.colab_online ? 'ONLINE ✅' : (mod.colab_url ? 'UNREACHABLE' : 'Not Set');
    if ($('set-gem-st')) $('set-gem-st').textContent = mod.gemini_vision_ready ? 'SAVED ✅' : 'Not Set';
    if ($('rng-ai-c') && mod.ai_confidence) { $('rng-ai-c').value = mod.ai_confidence; $('lbl-ai-c').textContent = mod.ai_confidence; }
    if ($('rng-sort-c') && mod.sort_min_confidence) { $('rng-sort-c').value = mod.sort_min_confidence; $('lbl-sort-c').textContent = mod.sort_min_confidence; }
  }

  function applyVoiceStatus(v) {
    if (!v) return;
    S.voiceLang = v.lang || 'en';
    if ($('voice-status-tag')) $('voice-status-tag').textContent = `${v.status || 'STANDBY'} · ${(v.lang || 'en').toUpperCase()}`;
    if ($('btn-v-live')) $('btn-v-live').classList.toggle('active', v.status === 'LIVE');
    if ($('btn-v-mic')) { const muted = v.mic_muted !== false; $('btn-v-mic').textContent = muted ? '🔇 Mic: MUTED' : '🎙 Mic: LIVE'; $('btn-v-mic').classList.toggle('active', !muted && v.status === 'LIVE'); }
    if ($('btn-v-lang')) $('btn-v-lang').textContent = S.voiceLang === 'ar' ? 'العربية → EN' : 'EN → عربي';
  }

  function applyLeaderboard(lb, activeUser) {
    if (activeUser) {
      if ($('ov-user')) $('ov-user').textContent = activeUser;
      if ($('vision-user-input') && document.activeElement !== $('vision-user-input')) $('vision-user-input').value = activeUser;
    }
    if (!lb) return;
    const tb = $('leaderboard-table');
    if (tb) {
      const users = lb.users || [];
      tb.innerHTML = users.length ? users.map((u) => `
        <tr>
          <td><span class="rank-badge ${u.rank === 1 ? 'rank-1' : ''}">#${u.rank}</span></td>
          <td><b>${esc(u.name)}</b></td>
          <td>${esc(u.badge)}</td>
          <td style="color:var(--mint);font-weight:700;">${u.total_points} pts</td>
          <td>${u.items_count}</td>
          <td>${u.metal_count}/${u.glass_count}/${u.plastic_count}/${u.paper_count}</td>
        </tr>
      `).join('') : '<tr><td colspan="6" class="empty-row">No recyclers yet.</td></tr>';
    }
    const tx = $('tx-table');
    if (tx) {
      const txs = lb.recent_transactions || [];
      tx.innerHTML = txs.length ? txs.map((t) => `
        <tr><td>${esc((t.timestamp || '').slice(11, 19))}</td><td>${esc(t.user_name)}</td><td><span class="category-pill">${esc(t.material)}</span></td><td style="color:var(--mint);">+${t.points}</td></tr>
      `).join('') : '<tr><td colspan="4" class="empty-row">No point transactions yet.</td></tr>';
    }
  }

  function applyDetection(det) {
    if (!det) return;
    S.lastDetection = det;
    $('inference-empty')?.classList.add('hidden');
    $('inference-result')?.classList.remove('hidden');
    const sym = { Plastic: '♻', Glass: '◇', Paper: '▤', Metal: '⬡' }[det.final_category] || '◎';
    $('result-symbol').textContent = sym;
    $('result-category').textContent = det.final_category || 'Unknown';
    $('result-confidence').textContent = `${(Number(det.confidence || 0) * 100).toFixed(1)}%`;
    $('result-engine').textContent = det.engine || '—';
    $('result-raw').textContent = det.raw_label || '—';
    $('result-time').textContent = `${det.response_ms ?? 0} ms`;
    $('result-decision').textContent = det.decision || '—';
    $('result-route').textContent = det.route_action || 'NO_SORT';
    $('result-points').textContent = det.points ? `+${det.points} pts` : '+0 pts';
    $('result-warning').textContent = `${det.execution_message || ''} ${det.notes || ''}`.trim();
    $('model-tag').textContent = det.verified_by_gemini ? 'GEMINI VERIFIED' : 'YOLO DETECTED';
    if ($('pip-last-det')) $('pip-last-det').textContent = `Last: ${det.final_category} (${Math.round((det.confidence || 0) * 100)}%)`;
  }

  // ---- Render Dual AI Reports (Part A: 300k Sensor AI | Part B: Colab Vision Slot) ----
  function renderMatrixHTML(mat) {
    if (!mat || !mat.headers || !mat.headers.length) return '<div style="padding:14px;color:var(--muted);">No confusion matrix CSV found yet.</div>';
    let html = '<table class="cm-table"><thead><tr>' + mat.headers.map((h) => `<th>${esc(h)}</th>`).join('') + '</tr></thead><tbody>';
    (mat.rows || []).forEach((row, rIdx) => {
      html += '<tr>' + row.map((cell, cIdx) => {
        if (cIdx === 0) return `<th>${esc(cell)}</th>`;
        const num = Number(cell);
        const cls = (cIdx - 1 === rIdx) ? 'diag' : (num > 0 ? 'off-nz' : '');
        return `<td class="${cls}">${esc(cell)}</td>`;
      }).join('') + '</tr>';
    });
    return html + '</tbody></table>';
  }

  function applyReports(rep) {
    if (!rep) return;
    S.reports = rep;
    const s = rep.sensors || {}, sm = s.summary || {};
    if (sm.accuracy) {
      $('ai-s-acc').innerHTML = `${(sm.accuracy * 100).toFixed(2)}<span>%</span>`;
      $('ov-sensor-acc').innerHTML = `${(sm.accuracy * 100).toFixed(2)}<span>%</span>`;
      $('ai-s-rows').textContent = `${Number(sm.dataset_rows || 300000).toLocaleString()} rows`;
      $('ai-s-f1').textContent = Number(sm.macro_f1 || 0).toFixed(4);
      $('ai-s-auc').textContent = `AUC ${Number(sm.macro_roc_auc || 0).toFixed(5)}`;
      $('ai-s-bin').innerHTML = `${((sm.binary_alert_accuracy || 0) * 100).toFixed(2)}<span>%</span>`;
      $('ai-s-brier').textContent = `Brier ${sm.brier_score ?? '--'}`;
      $('ai-s-lat').textContent = `${sm.fast_ms ?? '--'} ms`;
      $('ov-sensor-lat').textContent = `${sm.fast_ms ?? '--'} ms`;
      $('ai-s-sk').textContent = `Sklearn ${sm.sklearn_ms ?? '--'} ms`;
    }
    if ($('cm-sensors-box')) $('cm-sensors-box').innerHTML = renderMatrixHTML(s.cm);
    updateThresholdView();
    if ($('sensor-charts-gallery')) {
      $('sensor-charts-gallery').innerHTML = (s.images || []).map((im) => `
        <div class="gallery-card">
          <div class="gallery-head"><strong>${esc(im.title)}</strong><a class="mini-btn" href="${esc(fullUrl(im.url))}" download>PNG</a></div>
          <img src="${esc(fullUrl(im.url))}" alt="${esc(im.title)}" onclick="EcoUI.zoomImg('${esc(fullUrl(im.url))}','${esc(im.title)}')" />
        </div>
      `).join('');
    }

    // Part B: Vision Model Slot (Colab YOLO)
    const v = rep.vision || {}, vm = v.summary || {};
    if ($('vision-slot-title') && vm.model_name) $('vision-slot-title').textContent = vm.model_name;
    if ($('vision-slot-badge')) {
      const ready = (v.images && v.images.length > 0) || (v.cm && v.cm.headers && v.cm.headers.length > 0);
      $('vision-slot-badge').textContent = ready ? 'COLAB VISION REPORTS LOADED ✅' : 'SLOT READY FOR COLAB DROP';
      $('vision-slot-badge').className = 'mode-badge' + (ready ? '' : ' sim');
    }
    if ($('vision-slot-note') && vm.notes) $('vision-slot-note').textContent = vm.notes;
    if (v.cm && v.cm.headers && v.cm.headers.length) {
      $('cm-vision-box').style.display = 'block';
      $('cm-vision-box').innerHTML = renderMatrixHTML(v.cm);
    }
    if ($('vision-files-list')) {
      $('vision-files-list').innerHTML = (v.files || []).map((f) => `<a class="button button-outline button-small" href="${esc(fullUrl(f.url))}" download>⬇ ${esc(f.name)}</a>`).join('');
    }
    if ($('vision-charts-gallery')) {
      $('vision-charts-gallery').innerHTML = (v.images || []).map((im) => `
        <div class="gallery-card">
          <div class="gallery-head"><strong>${esc(im.title)}</strong><a class="mini-btn" href="${esc(fullUrl(im.url))}" download>PNG</a></div>
          <img src="${esc(fullUrl(im.url))}" alt="${esc(im.title)}" onclick="EcoUI.zoomImg('${esc(fullUrl(im.url))}','${esc(im.title)}')" />
        </div>
      `).join('');
    }
  }

  function updateThresholdView() {
    const curve = S.reports?.sensors?.summary?.threshold_curve || [];
    const idx = Number($('thr-slider')?.value || 5);
    const pt = curve[idx];
    if (pt && $('thr-summary')) {
      $('thr-summary').textContent = `Threshold ${pt.threshold.toFixed(2)} → Accuracy ${(pt.accuracy * 100).toFixed(2)}% | Coverage ${(pt.coverage * 100).toFixed(1)}%`;
    }
  }

  // ---- Multi-Source Camera Controller (Pi Camera / Mobile Browser Camera / Photo Upload) ----
  function stopCameras() {
    S.browserStream?.getTracks?.().forEach((t) => t.stop());
    S.browserStream = null;
    if ($('browser-video')) $('browser-video').srcObject = null;
    if ($('pip-vid')) $('pip-vid').srcObject = null;
    if ($('pi-camera-stream')) $('pi-camera-stream').src = '';
    if ($('pip-img')) $('pip-img').src = '';
    if ($('upload-preview-img')) { $('upload-preview-img').src = ''; $('upload-preview-img').style.display = 'none'; }
    $('camera-stage')?.classList.remove('video-live', 'pi-live');
    $('pip-body')?.classList.remove('show-img', 'show-vid');
    $('camera-placeholder').style.display = 'flex';
    $('pip-placeholder').style.display = 'block';
    $('camera-state').textContent = 'STANDBY'; $('camera-state').classList.remove('live');
    $('pip-src-tag').textContent = 'STANDBY';
    S.camMode = 'standby';
  }

  async function selectCameraMode(mode) {
    stopCameras();
    S.camMode = mode;
    if (mode === 'pi') {
      if (S.offlineCloud) { toast('Pi is offline — switch to Mobile Camera or Photo Upload.'); return; }
      const url = `${apiBase()}/api/camera/stream.mjpg?ts=${Date.now()}`;
      $('pi-camera-stream').src = url;
      $('pip-img').src = url;
      $('camera-stage').classList.add('pi-live');
      $('camera-placeholder').style.display = 'none';
      $('pip-body').classList.add('show-img');
      $('pip-placeholder').style.display = 'none';
      $('camera-state').textContent = 'PI CAMERA LIVE'; $('camera-state').classList.add('live');
      $('camera-source-label').textContent = 'SOURCE: RASPBERRY PI 4 CAMERA';
      $('pip-src-tag').textContent = 'PI CAM';
      toast('Connected to Raspberry Pi 4 Live Camera.');
    } else if (mode === 'browser') {
      if (!navigator.mediaDevices?.getUserMedia) { toast('Browser camera requires HTTPS or localhost.'); return; }
      try {
        const stream = await navigator.mediaDevices.getUserMedia({ video: { facingMode: { ideal: 'environment' }, width: { ideal: 1280 }, height: { ideal: 720 } }, audio: false });
        S.browserStream = stream;
        $('browser-video').srcObject = stream; await $('browser-video').play().catch(() => {});
        $('pip-vid').srcObject = stream; await $('pip-vid').play().catch(() => {});
        $('camera-stage').classList.add('video-live');
        $('camera-placeholder').style.display = 'none';
        $('pip-body').classList.add('show-vid');
        $('pip-placeholder').style.display = 'none';
        $('camera-state').textContent = 'MOBILE / BROWSER LIVE'; $('camera-state').classList.add('live');
        $('camera-source-label').textContent = 'SOURCE: MOBILE / BROWSER CAMERA';
        $('pip-src-tag').textContent = 'MOBILE CAM';
        toast('Mobile/Browser camera connected! Capture to run Hybrid AI.');
      } catch (e) {
        toast(`Camera error: ${e.message}`);
      }
    }
  }

  function handleImageUpload(input) {
    const f = input?.files?.[0];
    if (!f) return;
    stopCameras();
    S.camMode = 'upload';
    S.uploadedFile = f;
    const reader = new FileReader();
    reader.onload = () => {
      const img = $('upload-preview-img');
      img.src = reader.result; img.style.display = 'block';
      $('camera-placeholder').style.display = 'none';
      $('pip-img').src = reader.result; $('pip-body').classList.add('show-img'); $('pip-placeholder').style.display = 'none';
      $('camera-state').textContent = 'PHOTO READY'; $('camera-state').classList.add('live');
      $('camera-source-label').textContent = `SOURCE: UPLOAD (${f.name})`;
      $('pip-src-tag').textContent = 'UPLOAD';
      analyzeCurrentFrame('classify');
    };
    reader.readAsDataURL(f);
  }

  async function analyzeCurrentFrame(mode = 'classify') {
    const btn = $('analyze-frame');
    const oldTxt = btn ? btn.innerHTML : '';
    if (btn) { btn.disabled = true; btn.textContent = 'Analyzing (Hybrid AI)...'; }
    const uname = $('vision-user-input')?.value?.trim() || 'Eco Guest';
    try {
      let res;
      if (S.camMode === 'browser' && S.browserStream) {
        const v = $('browser-video'), c = $('capture-canvas');
        c.width = v.videoWidth || 640; c.height = v.videoHeight || 480;
        c.getContext('2d').drawImage(v, 0, 0, c.width, c.height);
        const blob = await new Promise((resolve) => c.toBlob(resolve, 'image/jpeg', 0.88));
        const fd = new FormData();
        fd.append('frame', blob, 'mobile_capture.jpg'); fd.append('source', 'mobile_browser_cam'); fd.append('mode', mode); fd.append('user_name', uname);
        res = await api('/api/detect', { method: 'POST', body: fd });
      } else if (S.camMode === 'upload' && S.uploadedFile) {
        const fd = new FormData();
        fd.append('frame', S.uploadedFile, S.uploadedFile.name); fd.append('source', 'photo_upload'); fd.append('mode', mode); fd.append('user_name', uname);
        res = await api('/api/detect', { method: 'POST', body: fd });
      } else {
        res = await postJSON('/api/camera/analyze', { mode, user_name: uname });
      }
      applyDetection(res);
      toast(`${res.final_category} (${(res.confidence * 100).toFixed(1)}%) — ${res.decision}`);
      await refreshState();
    } catch (e) {
      toast(e.message || 'Vision analysis failed.');
    } finally {
      if (btn) { btn.disabled = false; btn.innerHTML = oldTxt; }
    }
  }

  // ---- Chat & Voice ----
  function appendChat(role, text) {
    const f = $('chat-feed');
    if (!f || !text) return;
    const d = document.createElement('div');
    d.className = 'chat-msg ' + (role === 'user' ? 'user' : 'assistant');
    d.textContent = text;
    f.appendChild(d);
    f.scrollTop = f.scrollHeight;
  }

  async function sendChat(customText) {
    const inp = $('chat-input');
    const txt = (customText != null ? customText : inp.value).trim();
    if (!txt) return;
    if (customText == null) inp.value = '';
    $('chat-dock')?.classList.remove('collapsed');
    appendChat('user', txt);
    try {
      const r = await postJSON('/api/voice/chat', { text: txt });
      if (r.reply) appendChat('assistant', r.reply);
    } catch (e) {
      appendChat('assistant', `Offline/Error: ${e.message}`);
    }
  }

  async function voiceAction(action, extra = {}) {
    try {
      const r = await postJSON('/api/voice/control', { action, ...extra });
      applyVoiceStatus(r.voice);
      toast(`Voice Assistant -> ${action.toUpperCase()}`);
    } catch (e) { toast(e.message); }
  }

  function toggleVoiceLang() {
    const next = S.voiceLang === 'en' ? 'ar' : 'en';
    voiceAction('lang', { lang: next });
  }

  // ---- Hardware, Lab, Leaderboard & Settings Actions ----
  async function sendCmd(command, value) {
    try {
      const r = await postJSON('/api/command', value === undefined ? { command } : { command, value });
      toast(r.message || 'Command sent.');
      await refreshState();
    } catch (e) { toast(e.message); }
  }

  async function applyLab(patch) {
    try {
      const r = await postJSON('/api/manual_lab', patch);
      applyHardware(r.hardware);
      toast('Manual Lab updated.');
    } catch (e) { toast(e.message); }
  }

  function submitLabOverrides() {
    applyLab({
      simulation_mode: true,
      bin_full_threshold_cm: Number($('rng-bin-thr').value),
      us1_cm: Number($('rng-ov-us1').value),
      us2_cm: Number($('rng-ov-us2').value),
      us3_cm: Number($('rng-ov-us3').value),
      us4_cm: Number($('rng-ov-us4').value),
    });
  }

  async function triggerSim(sid) {
    try {
      const r = await postJSON('/api/simulate', { state_id: sid });
      applyHardware(r.hardware);
      toast(`Triggered State ${sid}: ${r.hardware.sensor_ai.display_name}`);
    } catch (e) { toast(e.message); }
  }

  async function setActiveUser(inputId) {
    const name = $(inputId)?.value?.trim();
    if (!name) return;
    try {
      const r = await postJSON('/api/leaderboard/user', { name, welcome: true });
      applyLeaderboard(r.leaderboard, r.active_user);
      toast(`Active Recycler -> ${r.active_user}`);
    } catch (e) { toast(e.message); }
  }

  async function refreshEvents() {
    if (S.offlineCloud) return;
    try {
      const evType = $('event-filter')?.value || '';
      const r = await api(`/api/events?limit=120${evType ? '&event_type=' + encodeURIComponent(evType) : ''}`);
      const evs = r.events || [];
      $('record-count').textContent = `${evs.length} RECORDS`;
      $('events-table').innerHTML = evs.length ? evs.map((e) => `
        <tr>
          <td>${esc((e.timestamp || '').slice(5, 19).replace('T', ' '))}</td>
          <td>${esc(String(e.event_type || '').replaceAll('_', ' ').toUpperCase())}</td>
          <td><span class="category-pill">${esc(e.category_or_device || '—')}</span></td>
          <td>${e.confidence != null ? (Number(e.confidence) * 100).toFixed(1) + '%' : '—'}</td>
          <td>${e.response_ms != null ? Number(e.response_ms).toFixed(0) + ' ms' : '—'}</td>
          <td>${esc(e.result || '—')}</td>
        </tr>
      `).join('') : '<tr><td colspan="6" class="empty-row">No events recorded yet.</td></tr>';
    } catch (_) {}
  }

  async function applyFullState(st) {
    if (!st) return;
    applyHardware(st.hardware);
    applyMetrics(st.metrics);
    applyModelStatus(st.model);
    applyVoiceStatus(st.voice);
    applyLeaderboard(st.leaderboard, st.active_user);
    if (st.latest_detection) applyDetection(st.latest_detection);
    if (st.last_ui_action && st.last_ui_action.seq > S.lastUiSeq) handleUiAction(st.last_ui_action);
    if (st.reports) applyReports(st.reports);
    if (st.telegram) {
      if ($('set-tg-st')) $('set-tg-st').textContent = st.telegram.configured ? 'CONNECTED ✅' : 'Not Set';
      if ($('in-tg-cid') && st.telegram.chat_id && !$('in-tg-cid').value) $('in-tg-cid').value = st.telegram.chat_id;
      if ($('chk-tg-all')) $('chk-tg-all').checked = Boolean(st.telegram.send_all_detections);
    }
    if (st.chat_history && !$('chat-feed').dataset.loaded) {
      $('chat-feed').dataset.loaded = '1';
      st.chat_history.forEach((m) => appendChat(m.role, m.text));
    }
  }

  async function refreshState() {
    if (S.offlineCloud) return;
    try {
      const st = await api('/api/state');
      await applyFullState(st);
    } catch (_) {}
  }

  // ---- 24/7 GitHub Pages Offline Analytics Fallback ----
  function parseCsvMatrix(t) {
    const ls = (t || '').trim().split(/\r?\n/).filter(Boolean);
    if (!ls.length) return { headers: [], rows: [] };
    const rs = ls.map((l) => l.split(',').map((c) => c.trim()));
    return { headers: rs[0], rows: rs.slice(1) };
  }

  async function loadOfflineCloudMode() {
    S.offlineCloud = true;
    $('connection-pill')?.classList.add('offline');
    $('connection-label').textContent = '24/7 CLOUD (PI OFFLINE)';
    try {
      const [sSum, sCm, vSum, vCm] = await Promise.all([
        fetch('./reports/sensors/metrics_summary.json').then((r) => r.json()).catch(() => ({})),
        fetch('./reports/sensors/confusion_matrix_sensors.csv').then((r) => r.text()).catch(() => ''),
        fetch('./reports/vision/vision_metrics.json').then((r) => r.json()).catch(() => ({})),
        fetch('./reports/vision/confusion_matrix_vision.csv').then((r) => r.ok ? r.text() : '').catch(() => ''),
      ]);
      const sImgs = [
        '01_ultrasonic_operating_regimes.png', '02_vision_and_motor_regimes.png',
        '03_confusion_matrix_10class.png', '04_binary_alert_and_calibration.png',
        '05_per_class_precision_recall_f1.png', '06_training_curves_f1_logloss.png',
        '07_roc_auc_multiclass.png', '08_feature_importance.png', '09_latency_and_threshold_curve.png',
      ].map((n) => ({ name: n, url: `./reports/sensors/${n}`, title: n.replace(/^\d+_/, '').replace('.png', '').replace(/_/g, ' ') }));
      applyReports({
        sensors: { summary: sSum, cm: parseCsvMatrix(sCm), images: sImgs },
        vision: {
          summary: vSum,
          cm: parseCsvMatrix(vCm),
          images: [
            '01_vision_confusion_matrix.png', '02_vision_per_class_f1.png',
            '03_vision_4stream_routing_matrix.png', '04_vision_confidence_distribution.png',
          ].map((n) => ({ name: n, url: `./reports/vision/${n}`, title: n.replace(/^\d+_/, '').replace('.png', '').replace(/_/g, ' ') })),
          files: [
            { name: 'confusion_matrix_vision.csv', url: './reports/vision/confusion_matrix_vision.csv' },
            { name: 'classification_report_vision.csv', url: './reports/vision/classification_report_vision.csv' },
          ],
        },
      });
    } catch (_) {}
    // Auto-probe live_url.json every 15s to jump straight to LIVE Pi when powered on!
    clearInterval(S.probeTimer);
    S.probeTimer = setInterval(async () => {
      try {
        const lu = await fetch(`./live_url.json?t=${Date.now()}`).then((r) => r.json());
        if (lu?.public_url) {
          const ac = new AbortController(); setTimeout(() => ac.abort(), 3000);
          const r = await fetch(lu.public_url.replace(/\/$/, '') + '/api/health', { signal: ac.signal });
          if (r.ok) window.location.reload();
        }
      } catch (_) {}
    }, 15000);
  }

  function connectLiveSocket() {
    if (isHttps || isGhPages) {
      // Over Cloudflare HTTPS, smooth 1.5s HTTP polling avoids mixed-content/WS proxy issues
      $('connection-pill')?.classList.add('connected');
      $('connection-label').textContent = 'PI 4 CLOUD LIVE';
      clearInterval(S.pollTimer);
      S.pollTimer = setInterval(refreshState, 1600);
      return;
    }
    const wsUrl = `ws://${window.location.host}/ws`;
    S.ws = new WebSocket(wsUrl);
    S.ws.onopen = () => { $('connection-pill')?.classList.add('connected'); $('connection-label').textContent = 'PI 4 LOCAL LIVE'; };
    S.ws.onclose = () => { $('connection-pill')?.classList.remove('connected'); $('connection-label').textContent = 'RECONNECTING...'; setTimeout(connectLiveSocket, 3000); };
    S.ws.onmessage = (ev) => {
      let m; try { m = JSON.parse(ev.data); } catch (_) { return; }
      if (m.type === 'init') applyFullState(m.state);
      else if (m.type === 'tick') { applyHardware(m.hardware); applyMetrics(m.metrics); applyVoiceStatus(m.voice); }
      else if (m.type === 'detection') { applyDetection(m.detection); applyMetrics(m.metrics); applyLeaderboard(m.leaderboard); }
      else if (m.type === 'chat_message') appendChat(m.role, m.text);
      else if (m.type === 'voice_status') applyVoiceStatus(m.voice);
      else if (m.type === 'toast') toast(m.message);
      else if (m.type === 'ui_action') handleUiAction(m);
    };
  }

  async function boot() {
    setInterval(() => { if ($('clock')) $('clock').textContent = new Date().toLocaleTimeString([], { hour12: false }); }, 1000);
    document.querySelectorAll('.nav-link').forEach((a) => a.addEventListener('click', () => openPage(a.dataset.page)));
    $('menu-toggle')?.addEventListener('click', () => $('main-nav')?.classList.toggle('open'));

    // 3D Tilt on Team Cards
    document.querySelectorAll('[data-tilt]').forEach((card) => {
      card.addEventListener('mousemove', (e) => {
        const r = card.getBoundingClientRect();
        const x = (e.clientX - r.left) / r.width - 0.5, y = (e.clientY - r.top) / r.height - 0.5;
        card.style.transform = `perspective(900px) rotateX(${(-y * 4).toFixed(2)}deg) rotateY(${(x * 5).toFixed(2)}deg) translateY(-2px)`;
      });
      card.addEventListener('mouseleave', () => { card.style.transform = ''; });
    });

    if (isGhPages) {
      try {
        const lu = await fetch(`./live_url.json?t=${Date.now()}`).then((r) => r.json());
        if (lu?.public_url) S.backendOrigin = lu.public_url.replace(/\/$/, '');
      } catch (_) {}
    }

    if (S.backendOrigin) {
      try {
        const ac = new AbortController(); setTimeout(() => ac.abort(), 4000);
        const r = await fetch(apiBase() + '/api/state', { signal: ac.signal });
        if (!r.ok) throw new Error('HTTP ' + r.status);
        const st = await r.json();
        await applyFullState(st);
        connectLiveSocket();
        return;
      } catch (_) {
        if (isGhPages) { await loadOfflineCloudMode(); return; }
      }
    }
    if (isGhPages) await loadOfflineCloudMode();
    else connectLiveSocket();
  }


  function handleUiAction(actObj) {
    if (!actObj || !actObj.action) return;
    if (actObj.seq && actObj.seq <= S.lastUiSeq) return;
    if (actObj.seq) S.lastUiSeq = actObj.seq;
    const a = String(actObj.action).toLowerCase();
    if (a === 'open_mobile' || a === 'mobile') { openPage('vision'); selectCameraMode('browser'); toast('🎙 Voice Assistant opened Mobile Camera!'); }
    else if (a === 'open_pi' || a === 'pi') { openPage('vision'); selectCameraMode('pi'); toast('🎙 Voice Assistant opened Pi Camera!'); }
    else if (a === 'scan' || a === 'classify') { openPage('vision'); analyzeCurrentFrame('classify'); }
    else if (a === 'check_belt') { openPage('vision'); analyzeCurrentFrame('belt_check'); }
    else if (a === 'toggle_auto') { openPage('vision'); toggleAutoLive(); }
    else if (a === 'close' || a === 'stop') { stopCameras(); toast('🎙 Camera closed by Voice Assistant.'); }
  }

  function grabThumbDiff() {
    const el = S.camMode === 'browser' ? $('browser-video') : (S.camMode === 'pi' ? $('pi-camera-stream') : null);
    if (!el) return -1;
    const w = el.videoWidth || el.naturalWidth || 0, h = el.videoHeight || el.naturalHeight || 0;
    if (!w || !h) return -1;
    const c = $('capture-canvas'); c.width = 48; c.height = 36;
    const ctx = c.getContext('2d', { willReadFrequently: true });
    try { ctx.drawImage(el, 0, 0, 48, 36); } catch (_) { return -1; }
    const data = ctx.getImageData(0, 0, 48, 36).data;
    if (!S.prevThumb) { S.prevThumb = new Uint8ClampedArray(data); return 99; }
    let sum = 0;
    for (let i = 0; i < data.length; i += 4) sum += Math.abs(data[i] - S.prevThumb[i]) + Math.abs(data[i+1] - S.prevThumb[i+1]) + Math.abs(data[i+2] - S.prevThumb[i+2]);
    const diff = sum / ((data.length / 4) * 3);
    S.prevThumb = new Uint8ClampedArray(data);
    return diff;
  }

  function setAutoBadge(txt) {
    if ($('auto-live-lock-badge')) $('auto-live-lock-badge').textContent = 'LOCK: ' + txt;
  }

  function toggleAutoLive() {
    S.autoLive = !S.autoLive;
    const btn = $('btn-auto-live');
    if (btn) { btn.textContent = S.autoLive ? '🔴 Auto Live: ON' : '🟢 Auto Live: OFF'; btn.classList.toggle('button-primary', S.autoLive); }
    clearInterval(S.autoTimer);
    if (!S.autoLive) { S.autoState = 'READY'; S.prevThumb = null; setAutoBadge('OFF'); return; }
    if (S.camMode === 'standby') selectCameraMode('pi');
    S.autoState = 'READY'; S.emptyTicks = 0; S.prevThumb = null; setAutoBadge('READY (WATCHING)');
    toast('Auto Live Detection ON with Smart Object Lock (no duplicate counting!).');
    S.autoTimer = setInterval(async () => {
      if (!S.autoLive || S.autoBusy || S.offlineCloud) return;
      const diff = grabThumbDiff();
      if (diff < 0) return;
      if (S.autoState === 'LOCKED_SORTED') {
        if (diff > 11) { S.emptyTicks = 0; setAutoBadge('OBJECT MOVING OUT...'); }
        else { S.emptyTicks += 1; setAutoBadge(`CLEARING (${S.emptyTicks}/3)`); }
        if (S.emptyTicks >= 3) { S.autoState = 'READY'; S.emptyTicks = 0; setAutoBadge('READY FOR NEXT ITEM'); }
        return;
      }
      if (S.autoState === 'READY' && diff >= 10) {
        S.autoBusy = true; setAutoBadge('SCANNING NEW ITEM...');
        try {
          await analyzeCurrentFrame('classify');
          if (S.lastDetection && S.lastDetection.belt_has_item && S.lastDetection.final_category !== 'Unknown') {
            S.autoState = 'LOCKED_SORTED'; S.emptyTicks = 0;
            setAutoBadge('LOCKED (SORTING — NO DUPLICATE)');
          } else {
            setAutoBadge('EMPTY BELT (WATCHING)');
          }
        } finally { S.autoBusy = false; }
      }
    }, 900);
  }

  window.EcoUI = {
    toggleAutoLive,
    openPage, refreshState, refreshEvents, selectCameraMode, stopCameras, handleImageUpload, analyzeCurrentFrame,
    sendCmd, applyLab, submitLabOverrides, triggerSim, setActiveUser, sendChat, voiceAction, toggleVoiceLang,
    quickChat: (t) => sendChat(t),
    toggleChatDock: () => $('chat-dock')?.classList.toggle('collapsed'),
    updateThresholdView,
    triggerManualSortFromLast: () => S.lastDetection?.final_category ? sendCmd('sort_route', S.lastDetection.final_category) : toast('Run a detection first.'),
    zoomImg: (u, t) => { $('lightbox-img').src = u; $('lightbox-cap').textContent = t; $('lightbox').classList.add('show'); },
    downloadReport: (fmt) => { if (S.offlineCloud) { toast('Connect Pi to export live reports.'); return; } window.location.href = `${apiBase()}/api/export/${fmt}`; },
    saveColabUrl: async () => { try { const r = await postJSON('/api/settings', { colab_yolo_url: $('in-colab-url').value.trim() }); applyModelStatus(r.model); toast('Colab URL saved!'); } catch (e) { toast(e.message); } },
    pingColab: async () => { try { const r = await postJSON('/api/colab/ping', {}); toast(r.ok ? 'Colab GPU YOLO ONLINE ✅' : `Colab unreachable: ${r.colab?.error || 'not set'}`); await refreshState(); } catch (e) { toast(e.message); } },
    saveGeminiSettings: async () => {
      const p = { ai_confidence: Number($('rng-ai-c').value), sort_min_confidence: Number($('rng-sort-c').value) };
      const k = $('in-gem-key').value.trim(); if (k) p.gemini_api_key = k;
      try { const r = await postJSON('/api/settings', p); $('in-gem-key').value = ''; applyModelStatus(r.model); toast('Gemini & Threshold settings saved!'); } catch (e) { toast(e.message); }
    },
    saveTelegram: async () => {
      const p = { telegram_chat_id: $('in-tg-cid').value.trim(), telegram_send_all_detections: $('chk-tg-all').checked };
      const t = $('in-tg-tok').value.trim(); if (t) p.telegram_bot_token = t;
      try { await postJSON('/api/settings', p); $('in-tg-tok').value = ''; toast('Telegram config saved!'); await refreshState(); } catch (e) { toast(e.message); }
    },
    testTelegram: async () => { try { const r = await postJSON('/api/telegram/test', {}); toast(r.message); } catch (e) { toast(e.message); } },
    sendTelegramReport: async (fmt) => { try { const r = await postJSON('/api/telegram/send_report', { format: fmt }); toast(r.message); } catch (e) { toast(e.message); } },
    saveCodecraft: async () => {
      const p = { codecraft_vision_model: $('in-cc-mod').value.trim() };
      const k = $('in-cc-key').value.trim(); if (k) p.codecraft_api_key = k;
      try { await postJSON('/api/settings', p); $('in-cc-key').value = ''; toast('CodeCraft fallback saved!'); } catch (e) { toast(e.message); }
    },
  };

  document.addEventListener('DOMContentLoaded', boot);
})();
