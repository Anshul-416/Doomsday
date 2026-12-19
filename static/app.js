(() => {
  'use strict';

  const $ = (id) => document.getElementById(id);
  const css = getComputedStyle(document.documentElement);
  const cv = (name) => css.getPropertyValue(name).trim();
  const COL = {
    ok: cv('--ok'), watch: cv('--watch'), warn: cv('--warn'), crit: cv('--crit'),
    dim: cv('--dim'), line: cv('--line'), accent: cv('--accent'), text: cv('--text'),
  };
  const SEV_COL = { Watch: COL.watch, Warning: COL.warn, Critical: COL.crit, Clear: COL.ok, Action: COL.accent, Nominal: COL.ok };
  const HISTORY = 120;
  const FEATURES = ['energy', 'flux', 'curvature', 'entropy', 'boundary'];

  const S = {
    ws: null,
    topo: null,
    frame: null,
    hist: {},
    series: [],
    events: [],     // oldest first, only used for timeline marks
    sel: null,
    net: null,
    nodes: null,
    edges: null,
    online: false,
  };

  const bandColor = (s) => (s >= 75 ? COL.ok : s >= 55 ? COL.watch : s >= 35 ? COL.warn : COL.crit);
  const short = (id) => id.replace('U-', '');
  const pct = (x) => Math.round(x * 100) + '%';

  /* ------------------------------------------------------------ socket */

  function connect() {
    const proto = location.protocol === 'https:' ? 'wss' : 'ws';
    const ws = new WebSocket(`${proto}://${location.host}/ws`);
    S.ws = ws;
    ws.onopen = () => setOnline(true);
    ws.onclose = () => { setOnline(false); setTimeout(connect, 1500); };
    ws.onerror = () => ws.close();
    ws.onmessage = (e) => {
      const m = JSON.parse(e.data);
      if (m.type === 'init') onInit(m);
      else if (m.type === 'tick') onTick(m);
      else if (m.type === 'events') m.events.forEach(addEvent);
      else if (m.type === 'reset') { $('events').innerHTML = ''; S.events = []; $('evCount').textContent = '0'; }
    };
  }

  function setOnline(on) {
    S.online = on;
    $('dot').classList.toggle('on', on);
    $('conn').textContent = on ? 'live' : 'reconnecting';
    ['btnCollide', 'btnStab', 'btnReset'].forEach((id) => { $(id).disabled = !on; });
  }

  function onInit(m) {
    S.topo = m.topology;
    S.hist = m.hist;
    S.series = m.series;
    S.events = [];
    $('events').innerHTML = '';
    if (!S.net) buildNetwork();
    if (!$('target').options.length) {
      S.topo.ids.forEach((id) => $('target').add(new Option(id, id)));
      S.sel = S.topo.ids[0];
      buildTiles();
    }
    m.events.forEach(addEvent);
    if (m.frame) applyFrame(m.frame);
    renderStatus(m.status);
  }

  function onTick(f) {
    f.universes.forEach((u) => {
      const h = (S.hist[u.universe_id] = S.hist[u.universe_id] || []);
      h.push(u.stability_score);
      if (h.length > HISTORY) h.shift();
    });
    S.series.push({ t: f.t, mean: f.mean_stability, risk: f.peak_risk });
    if (S.series.length > HISTORY) S.series.shift();
    f.events.forEach(addEvent);
    applyFrame(f);
  }

  /* ------------------------------------------------------------ graph */

  function buildNetwork() {
    const W = 1000, H = 640;
    S.nodes = new vis.DataSet(S.topo.ids.map((id) => ({
      id, label: short(id),
      x: S.topo.pos[id][0] * W, y: S.topo.pos[id][1] * H,
      color: { background: COL.ok, border: '#0a0d10' },
    })));
    S.edges = new vis.DataSet(S.topo.edges.map(([a, b, c]) => ({
      id: `${a}|${b}`, from: a, to: b, closeness: c,
      color: { color: '#232b35' }, width: 1,
    })));
    S.net = new vis.Network($('net'), { nodes: S.nodes, edges: S.edges }, {
      physics: false,
      layout: { improvedLayout: false },
      nodes: {
        shape: 'dot', size: 12, borderWidth: 1,
        font: { color: '#aab4c0', face: 'ui-monospace, Menlo, Consolas, monospace', size: 11, vadjust: -2 },
      },
      edges: { smooth: false, selectionWidth: 0, hoverWidth: 0 },
      interaction: { hover: true, dragNodes: false, tooltipDelay: 120 },
    });
    S.net.on('click', (p) => { if (p.nodes.length) select(p.nodes[0]); });
    S.net.once('afterDrawing', () => S.net.fit({ animation: false }));
    window.addEventListener('resize', () => S.net.fit({ animation: false }));
  }

  function updateNetwork(f) {
    const nodeUpd = f.universes.map((u) => {
      const s = u.stability_score;
      const crit = u.severity === 'Critical';
      return {
        id: u.universe_id,
        size: 9 + (100 - s) * 0.13,
        borderWidth: crit ? 3 : 1,
        color: {
          background: bandColor(s),
          border: crit ? '#f3f6fa' : '#0a0d10',
          highlight: { background: bandColor(s), border: '#f3f6fa' },
          hover: { background: bandColor(s), border: '#f3f6fa' },
        },
        title: `${u.universe_id}\nstability ${s.toFixed(1)}\nanomaly ${u.anomaly_score.toFixed(2)}`,
      };
    });
    S.nodes.update(nodeUpd);

    const active = {};
    f.pairs.forEach((p) => { active[`${p.a}|${p.b}`] = p; });
    S.edges.update(S.edges.get().map((e) => {
      const p = active[e.id];
      return p
        ? { id: e.id, width: 1.5 + p.risk * 5, color: { color: SEV_COL[p.severity] } }
        : { id: e.id, width: 1, color: { color: '#232b35' } };
    }));
  }

  /* ------------------------------------------------------------ frame */

  function applyFrame(f) {
    S.frame = f;
    $('tick').textContent = f.t;
    $('meanStab').textContent = f.mean_stability.toFixed(1);
    $('peakRisk').textContent = pct(f.peak_risk);
    updateNetwork(f);
    updateTiles(f);
    updateAdvisory(f);
    renderDetail();
    drawTimeline();
  }

  function updateAdvisory(f) {
    const top = f.pairs[0];
    const box = document.querySelector('.advisory');
    if (!top) {
      $('advisory').textContent = 'All universes nominal.';
      $('advSev').textContent = '';
      box.classList.remove('hot');
      return;
    }
    $('advisory').textContent = top.message;
    $('advSev').textContent = top.severity;
    $('advSev').style.color = SEV_COL[top.severity];
    box.classList.toggle('hot', top.severity === 'Critical');
  }

  /* ------------------------------------------------------------ feed */

  function addEvent(ev) {
    S.events.push(ev);
    if (S.events.length > 200) S.events.shift();
    const li = document.createElement('li');
    const col = SEV_COL[ev.severity] || COL.dim;
    li.style.borderLeftColor = col;
    li.innerHTML =
      `<span class="when">${ev.wall}</span>` +
      `<span class="sev" style="color:${col}">${ev.severity}${ev.kind === 'resolved' && ev.pair.length > 2 ? '' : ev.pair && ev.pair.length === 2 ? ' &middot; ' + ev.pair.join(' / ') : ev.pair ? ' &middot; ' + ev.pair[0] : ''}</span>` +
      `<span class="txt"></span>`;
    li.querySelector('.txt').textContent = ev.message;
    const list = $('events');
    list.prepend(li);
    while (list.children.length > 80) list.lastChild.remove();
    $('evCount').textContent = S.events.length;
  }

  /* ------------------------------------------------------------ stability map */

  function buildTiles() {
    const box = $('tiles');
    box.innerHTML = '';
    S.topo.ids.forEach((id) => {
      const d = document.createElement('div');
      d.className = 'tile';
      d.id = 'tile-' + id;
      d.innerHTML = `<small>${short(id)}</small><b>--</b>`;
      d.onclick = () => select(id);
      box.appendChild(d);
    });
  }

  function updateTiles(f) {
    f.universes.forEach((u) => {
      const t = $('tile-' + u.universe_id);
      if (!t) return;
      t.style.background = bandColor(u.stability_score);
      t.lastChild.textContent = Math.round(u.stability_score);
      t.classList.toggle('sel', u.universe_id === S.sel);
    });
  }

  /* ------------------------------------------------------------ detail */

  function select(id) {
    S.sel = id;
    $('target').value = id;
    if (S.net) S.net.selectNodes([id]);
    if (S.frame) { updateTiles(S.frame); renderDetail(); }
  }

  function renderDetail() {
    const u = S.frame && S.frame.universes.find((x) => x.universe_id === S.sel);
    if (!u) return;
    $('dTitle').textContent = u.universe_id;
    $('dSev').textContent = u.severity === 'Nominal' ? '' : u.severity;
    $('dSev').style.color = SEV_COL[u.severity];
    $('dStab').textContent = u.stability_score.toFixed(1);
    $('dStab').style.color = bandColor(u.stability_score);
    $('dRead').innerHTML = FEATURES.map((k) => {
      const v = u.readings[k];
      return `<tr><td>${k}</td><td>${v == null ? '--' : v.toFixed(2)}</td></tr>`;
    }).join('');

    const links = Object.entries(u.collision_risk).sort((a, b) => b[1] - a[1]).slice(0, 4);
    $('dLinks').innerHTML = links.length
      ? links.map(([id, r]) => `<span>${id} <b style="color:${SEV_COL[sevOf(r)]}">${pct(r)}</b></span>`).join('')
      : 'no neighbour above watch level';

    drawSpark(S.hist[u.universe_id] || []);
  }

  const sevOf = (r) => (r >= 0.75 ? 'Critical' : r >= 0.55 ? 'Warning' : 'Watch');

  /* ------------------------------------------------------------ canvas helpers */

  function prep(canvas) {
    const dpr = window.devicePixelRatio || 1;
    const w = canvas.clientWidth, h = canvas.clientHeight;
    if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {
      canvas.width = Math.round(w * dpr);
      canvas.height = Math.round(h * dpr);
    }
    const ctx = canvas.getContext('2d');
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, h);
    return { ctx, w, h };
  }

  function drawSpark(vals) {
    const { ctx, w, h } = prep($('spark'));
    ctx.strokeStyle = COL.line;
    ctx.lineWidth = 1;
    [0, 50, 100].forEach((v) => {
      const y = h - (v / 100) * (h - 2) - 1;
      ctx.beginPath(); ctx.moveTo(0, y); ctx.lineTo(w, y); ctx.stroke();
    });
    if (vals.length < 2) return;
    const step = w / (HISTORY - 1);
    ctx.strokeStyle = COL.accent;
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    vals.forEach((v, i) => {
      const x = w - (vals.length - 1 - i) * step;
      const y = h - (v / 100) * (h - 2) - 1;
      i ? ctx.lineTo(x, y) : ctx.moveTo(x, y);
    });
    ctx.stroke();
  }

  function drawTimeline() {
    const { ctx, w, h } = prep($('timeline'));
    const padL = 30, padR = 10, padT = 10, padB = 16;
    const iw = w - padL - padR, ih = h - padT - padB;
    const X = (i, n) => padL + iw - (n - 1 - i) * (iw / (HISTORY - 1));
    const Y = (v) => padT + ih - (v / 100) * ih;

    ctx.font = '10px ui-monospace, Menlo, Consolas, monospace';
    ctx.textBaseline = 'middle';
    ctx.lineWidth = 1;

    [0, 25, 50, 75, 100].forEach((v) => {
      ctx.strokeStyle = COL.line;
      ctx.beginPath(); ctx.moveTo(padL, Y(v)); ctx.lineTo(w - padR, Y(v)); ctx.stroke();
      ctx.fillStyle = COL.dim;
      ctx.textAlign = 'right';
      ctx.fillText(v, padL - 6, Y(v));
    });

    // risk thresholds (watch / warning / critical)
    ctx.setLineDash([3, 4]);
    [[35, COL.watch], [55, COL.warn], [75, COL.crit]].forEach(([v, c]) => {
      ctx.strokeStyle = c; ctx.globalAlpha = 0.45;
      ctx.beginPath(); ctx.moveTo(padL, Y(v)); ctx.lineTo(w - padR, Y(v)); ctx.stroke();
    });
    ctx.setLineDash([]);
    ctx.globalAlpha = 1;

    const n = S.series.length;
    if (n < 2) return;
    const lastT = S.series[n - 1].t;

    // markers for things the operator did
    S.events.filter((e) => e.kind === 'action').forEach((e) => {
      const x = padL + iw - (lastT - e.t) * (iw / (HISTORY - 1));
      if (x < padL) return;
      const c = e.action === 'collision' ? COL.crit : COL.ok;
      ctx.strokeStyle = c; ctx.globalAlpha = 0.6;
      ctx.beginPath(); ctx.moveTo(x, padT); ctx.lineTo(x, padT + ih); ctx.stroke();
      ctx.globalAlpha = 1;
      ctx.fillStyle = c; ctx.textAlign = 'left';
      ctx.fillText(e.action === 'collision' ? 'C ' + e.pair[0] : 'S ' + e.pair[0], x + 3, padT + 6);
    });

    const line = (key, scale, color, width) => {
      ctx.strokeStyle = color; ctx.lineWidth = width;
      ctx.beginPath();
      S.series.forEach((p, i) => {
        const x = X(i, n), y = Y(p[key] * scale);
        i ? ctx.lineTo(x, y) : ctx.moveTo(x, y);
      });
      ctx.stroke();
    };
    line('risk', 100, COL.crit, 1.5);
    line('mean', 1, COL.accent, 1.75);
  }

  /* ------------------------------------------------------------ status / metrics */

  function renderStatus(st) {
    $('stages').innerHTML = '<div class="sep"></div>' + st.stages.map((s) =>
      `<div><span>${s.stage}</span><span class="${s.source}" title="${(s.note || '').replace(/"/g, '&quot;')}">${s.module}.py ${s.source}</span></div>`
    ).join('');
  }

  async function refreshSide() {
    try {
      const [st, mt] = await Promise.all([fetch('/status').then((r) => r.json()), fetch('/metrics').then((r) => r.json())]);
      renderStatus(st);
      const m = mt.metrics;
      $('metrics').innerHTML = m
        ? Object.entries(m).map(([k, v]) => `<div><span>${k.replace(/_/g, ' ')}</span><span>${typeof v === 'number' ? +v.toFixed(3) : v}</span></div>`).join('')
        : '<div><span>evaluate.get_metrics() not connected</span></div>';
    } catch (_) { /* server restarting, try again next round */ }
  }

  /* ------------------------------------------------------------ actions */

  function flash(text) {
    $('msg').textContent = text;
    clearTimeout(flash.t);
    flash.t = setTimeout(() => { $('msg').textContent = ''; }, 3000);
  }

  async function post(url, body) {
    try {
      const r = await fetch(url, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: body ? JSON.stringify(body) : undefined,
      });
      if (!r.ok) flash(`${r.status} ${(await r.json()).detail || ''}`);
    } catch (e) { flash('request failed'); }
  }

  $('target').onchange = (e) => select(e.target.value);
  $('btnCollide').onclick = () => post('/simulate/collision', { universe_id: S.sel });
  $('btnStab').onclick = () => post(`/stabilize/${S.sel}`);
  $('btnReset').onclick = () => post('/reset');

  window.addEventListener('keydown', (e) => {
    if (e.target.tagName === 'SELECT' || e.metaKey || e.ctrlKey) return;
    if (e.key === 'c' && !$('btnCollide').disabled) $('btnCollide').click();
    if (e.key === 's' && !$('btnStab').disabled) $('btnStab').click();
  });

  new ResizeObserver(() => { drawTimeline(); if (S.sel) drawSpark(S.hist[S.sel] || []); })
    .observe(document.body);

  connect();
  refreshSide();
  setInterval(refreshSide, 5000);
})();
