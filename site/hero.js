// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Interactive hero. Every dot is one rollout from AutoFA's published example reports.
// It opens on the benchmark score, drawn from those rollouts. The score then breaks apart: failures
// turn red, gather by diagnosed failure mode, and open to show the evidence.
// data/*.json is built from eval_data/example_reports by build_hero_data.py.
(function () {
  var $ = function (id) { return document.getElementById(id); };
  var hero = $('top'), cv = $('field'), gap = $('gap'), tree = $('tree'), diag = $('diag'), cap = $('caption'), tip = $('tip');
  if (!hero || !cv || !cv.getContext || !window.fetch) return;
  var ctx = cv.getContext('2d'), play = $('play');
  var runBtns = [].slice.call(document.querySelectorAll('[data-run]')), stepBtns = [].slice.call(document.querySelectorAll('[data-step]'));
  // feature: failures the tour opens, as "task:repeat".
  var RUNS = [
    { id: 'super', name: 'Nemotron 3.5 Super VL', feature: ['40:1', '62:0', '67:0'] },
    { id: 'glm', name: 'GLM-5.3-Flash', feature: ['234:2', '242:2', '339:2'] },
    { id: 'inkling', name: 'Inkling-Small', feature: ['62:0', '364:0', '381:2'] }
  ];
  // Plain-language names for AutoFA's taxonomy modes. The official name stays visible in the panel.
  var PLAIN = {
    'RSN-INF': 'Drew the wrong conclusion', 'OWN-SAT': 'Cut corners, called it done', 'RSN-SOB': 'Right rule, wrong scope',
    'RSN-OTH': 'Other reasoning error', 'RSN-UAI': 'Made an unsupported assumption', 'OWN-IF': 'Didn’t follow instructions',
    'RSN-CMS': 'Solved for the wrong thing', 'OWN-DKD': 'Lacked domain knowledge', 'RSN-STM': 'Got the geometry wrong',
    'CTX-ST': 'Lost track, went in circles', 'GRD-EQV': 'Rejected a valid answer', 'GRD-REF': 'Answer key was wrong',
    no_supported_failure: 'Not enough evidence to say'
  };
  // One-line summaries of the failures the tour opens, written from the diagnosis below them.
  var STORY = {
    'super 40:1': 'It ran out of time, left a placeholder, and submitted it.',
    'super 62:0': 'The problem lists 1 2 3 as a valid answer. The grader rejected it.',
    'super 67:0': 'Asked for Python. Answered in C++.',
    'glm 234:2': 'It kept rechecking a solved step until its output budget ran out.',
    'glm 242:2': 'It assumed Python can add a number to a list. It can’t.',
    'glm 339:2': 'The problem asks for positive numbers. The answer key uses zero.',
    'inkling 62:0': 'The problem lists 1 3 2 as a valid answer. The grader rejected it.',
    'inkling 364:0': 'It worked out the approach was too slow, then submitted it anyway.',
    'inkling 381:2': 'It used a variable it never defined.'
  };
  var FAULT = {
    model: { c: [139, 226, 52], t: 'Model fault' }, grader: { c: [255, 184, 77], t: 'Grader fault' },
    unattributed: { c: [150, 168, 190], t: 'Needs human review' }
  };
  var RED = [255, 100, 82], PASS = [150, 172, 128], FAIL = [92, 100, 110], HOLD = [4.2, 3.6, 3.2], READ = 9, IDLE = 30000;
  var still = matchMedia('(prefers-reduced-motion: reduce)').matches;
  var W = 0, H = 0, top = 0, bot = 0, box = null, wide = true, dpr = 1;
  var run = 0, data = null, dots = [], hubs = [], notes = [], sel = -1, mode = null, hot = -1, feat = 0;
  var stage = still ? 3 : 0, since = 0, E = 0, G = 0, F = 0, ring = null, born = 0, auto = !still, frozen = still;
  var clock = 0, touched = 0, last = 0, raf = 0, visible = true, mx = -1e4, my = -1e4, px = 0, py = 0, seed = 1;

  function rnd() { seed = (seed * 16807) % 2147483647; return seed / 2147483647; }
  function clamp(v, a, b) { return v < a ? a : v > b ? b : v; }
  function ease(v) { v = clamp(v, 0, 1); return v * v * (3 - 2 * v); }
  function rgba(c, a) { return 'rgba(' + c[0] + ',' + c[1] + ',' + c[2] + ',' + clamp(a, 0, 1).toFixed(3) + ')'; }
  function mix(a, b, k) { return [0, 1, 2].map(function (i) { return Math.round(a[i] + (b[i] - a[i]) * k); }); }
  function el(tag, cls, text) { var e = document.createElement(tag); if (cls) e.className = cls; if (text != null) e.textContent = text; return e; }
  function pct() { return (100 * (data.scored - data.failed) / data.scored).toFixed(1) + '%'; }
  function plain(code) { return PLAIN[code] || data.modes[code].name; }
  function colour(code) { return FAULT[data.modes[code].fault].c; }

  // ---- data -----------------------------------------------------------------
  function load(i) {
    var r = RUNS[i];
    if (!r.p) r.p = fetch('data/' + r.id + '.json').then(function (x) { if (!x.ok) throw new Error(x.status); return x.json(); }).then(function (d) {
      d.codes = Object.keys(d.modes).sort(function (a, b) {
        var o = ['model', 'grader', 'unattributed'];
        return o.indexOf(d.modes[a].fault) - o.indexOf(d.modes[b].fault) || d.modes[b].count - d.modes[a].count;
      });
      return (r.d = d);
    });
    return r.p;
  }
  function open(i, done) {
    load(i).then(function (d) {
      run = i; data = d; sel = -1; mode = null; feat = 0; G = still ? 1 : 0; F = still ? 1 : 0; E = still || stage ? 1 : 0; born = 0; since = 0;
      runBtns.forEach(function (b, k) { b.setAttribute('aria-pressed', k === i); });
      seed = 11 + i; dots = [];
      for (var k = 0; k < d.scored; k++) dots.push({ u: rnd(), v: rnd(), z: rnd(), a: (rnd() - .5) * 1.5 + (rnd() < .5 ? 0 : 3.14), l: 6 + rnd() * rnd() * 46, ph: rnd() * 6.283, w: rnd(), x: 0, y: 0, tx: 0, ty: 0, f: k < d.failed ? d.failures[k] : null });
      buildTree(); layout(); setStage(stage); if (done) done(); kick();
      RUNS.forEach(function (_, k) { load(k).then(caption, function () {}); });
    }, function () { cap.textContent = 'The example results could not be loaded. You can read them in the published reports linked below.'; });
  }

  // ---- layout ---------------------------------------------------------------
  function measure() {
    var h = hero.getBoundingClientRect(), g = gap.getBoundingClientRect();
    W = h.width; H = h.height; dpr = Math.min(devicePixelRatio || 1, W > 1400 ? 1.5 : 2);
    cv.width = W * dpr; cv.height = H * dpr;
    box = { x: g.left - h.left, y: g.top - h.top, w: g.width, h: g.height };
    top = box.y; bot = box.y + box.h; wide = W >= 1000;
    if (data) layout(); kick();
  }
  function layout() {
    if (!box) return;
    var s = clamp(Math.sqrt(.3 * box.w * box.h / (Math.PI * data.failed)), 3.4, 11), at = { model: [.32, .46], grader: [.82, .2], unattributed: [.82, .78] };
    hubs = data.codes.map(function (c, i) {
      var m = data.modes[c], p = at[m.fault], a = i * 2.4;
      return { code: c, m: m, r: Math.max(s * Math.sqrt(m.count), 7), x: (p[0] + Math.cos(a) * .3) * box.w, y: (p[1] + Math.sin(a) * .25) * box.h, ax: p[0] * box.w, ay: p[1] * box.h, n: 0 };
    });
    for (var it = 0; it < 400; it++) {
      hubs.forEach(function (h) { if (it < 300) { h.x += (h.ax - h.x) * .006; h.y += (h.ay - h.y) * .006; } });
      for (var i = 0; i < hubs.length; i++) for (var j = i + 1; j < hubs.length; j++) {
        var A = hubs[i], B = hubs[j], dx = B.x - A.x || .1, dy = (B.y - A.y) || .1, d = Math.sqrt(dx * dx + dy * dy), up = dy > 0 ? A : B, need = A.r + B.r + 16 + (up.r >= 24 ? 44 * Math.abs(dy) / d : 0) + (A.r >= 24 && B.r >= 24 ? 26 * Math.abs(dx) / d : 0);
        if (d < need) { var k = (need - d) / d * .5; A.x -= dx * k; A.y -= dy * k; B.x += dx * k; B.y += dy * k; }
      }
      hubs.forEach(function (h) { h.x = clamp(h.x, h.r + 6, box.w - h.r - 6); h.y = clamp(h.y, h.r + 6, box.h - h.r - 34); });
    }
    // The score: every run on a ring, passes first, so the gap left over is the failures.
    var R = Math.min(box.h / 2 - 6, W / 2 - 24, 230), rowsN = 9, cols = Math.ceil(data.scored / rowsN);
    ring = { x: W / 2, y: box.y + box.h / 2, r: R };
    dots.forEach(function (d, k) {
      var n = d.f ? data.scored - data.failed + k : k - data.failed, a = -Math.PI / 2 + 6.2832 * ((n / rowsN | 0) + .5) / cols, r = R * (.7 + .3 * (n % rowsN) / (rowsN - 1));
      d.rx = ring.x + Math.cos(a) * r; d.ry = ring.y + Math.sin(a) * r;
    });
    var by = {}; hubs.forEach(function (h) { h.x += box.x; h.y += box.y; by[h.code] = h; });
    dots.forEach(function (d) {
      if (!d.f) return;
      var h = by[d.f.mode], n = h.n++, r = h.m.count < 2 ? 0 : h.r * Math.sqrt((n + .5) / h.m.count), a = n * 2.39996;
      d.h = h; d.tx = Math.cos(a) * r; d.ty = Math.sin(a) * r;
    });
    notes = pickNotes();
  }

  // The error a run's log reports, taken from the outcome evidence.
  function symptom(f) {
    var c = f.chain[f.chain.length - 1], text = (c ? c[2] + ' ' : '') + f.seen;
    var v = '((?:-?\\d[\\d.]*\\d|-?\\d)(?: -?\\d+){0,3}|Yes|No)', m = text.match(new RegExp('output_line_idx=\\d+: ' + v + ' != ' + v + '(?![\\w.]*\\w)'));
    if (m) return 'Wrong answer: ' + m[1] + ' != ' + m[2];
    m = text.match(/\b(NameError|IndexError|TypeError|KeyError|ValueError|RecursionError|UnboundLocalError|ZeroDivisionError)\b/);
    if (m) return m[1];
    return /TimeoutException|Time Limit Exceeded/.test(text) ? 'Time limit exceeded' : /invalid syntax/.test(text) ? 'SyntaxError: invalid syntax' : '';
  }
  function pickNotes() {
    var out = [], seen = {}, wrong = 0, max = wide ? 13 : 5;
    dots.some(function (d) {
      if (!d.f) return true;
      var t = symptom(d.f), x = d.u * (W + 60) - 30, y = top - 8 + d.v * (bot - top + 10);
      if (!t || seen[t] >= (/^W/.test(t) ? 1 : 2) || (/^W/.test(t) && wrong >= max * .6) || x < 20 || x > W - 225 || y < top + 22 || y > bot - 14) return false;
      if (out.some(function (n) { return Math.abs(n.y - y) < 34 && Math.abs(n.x - x) < 250; })) return false;
      seen[t] = (seen[t] || 0) + 1; if (/^W/.test(t)) wrong++; out.push({ d: d, t: t, x: x, y: y }); return out.length >= max;
    });
    return out;
  }

  // ---- panels ---------------------------------------------------------------
  function buildTree() {
    tree.textContent = '';
    var root = el('div', 'root', pct() + ' passed'); root.appendChild(el('span', '', data.failed + ' failures, by cause')); tree.appendChild(root);
    var fault = null;
    data.codes.forEach(function (c) {
      var m = data.modes[c];
      if (m.fault !== fault) {
        fault = m.fault; var n = data.codes.reduce(function (s, k) { return s + (data.modes[k].fault === fault ? data.modes[k].count : 0); }, 0);
        var g = el('div', 'group', FAULT[fault].t + ' '); g.appendChild(el('span', '', n)); g.style.setProperty('--c', FAULT[fault].c.join(',')); tree.appendChild(g);
      }
      var b = el('button', 'row'); b.type = 'button'; b.dataset.mode = c; b.style.setProperty('--c', FAULT[m.fault].c.join(','));
      b.title = m.name; b.appendChild(el('span', 'nm', plain(c))); b.appendChild(el('span', 'ct', m.count));
      b.addEventListener('click', function () { take(); choose(first(c)); });
      tree.appendChild(b);
    });
  }
  function first(code) {
    var f = RUNS[run].feature.map(find).filter(function (i) { return i >= 0 && data.failures[i].mode === code; });
    return f.length ? f[0] : data.failures.findIndex(function (x) { return x.mode === code; });
  }
  function find(key) { return data.failures.findIndex(function (x) { return x.task + ':' + x.repeat === key; }); }
  function peers() { return data.failures.map(function (_, i) { return i; }).filter(function (i) { return data.failures[i].mode === mode; }); }

  function choose(i) {
    if (i < 0) return;
    sel = i; mode = data.failures[i].mode; if (stage !== 3) setStage(3);
    var f = data.failures[i], m = data.modes[mode], list = peers(), at = list.indexOf(i);
    diag.style.setProperty('--c', colour(mode).join(',')); diag.textContent = '';
    var head = el('div', 'dh'); head.appendChild(el('b', '', plain(mode)));
    head.appendChild(el('small', '', 'AutoFA label: ' + m.name)); diag.appendChild(head);
    var body = el('div', 'db'); body.tabIndex = 0; body.setAttribute('aria-label', 'Diagnosis evidence');
    function part(label, text, cls) { var p = el('div', 'part ' + (cls || '')); p.appendChild(el('small', '', label)); p.appendChild(el('p', '', text)); body.appendChild(p); return p; }
    function event(c, here) {
      var p = part(here ? 'Where it went wrong, ' + c[0] : c[0] === 'outcome/source evidence' ? 'Result' : c[0].replace('event model_call:', 'model call ').replace(/^e/, 'E'), c[1], 'ev' + (here ? ' here' : ''));
      // Some judge records only hold internal citation ids, which mean nothing here.
      var text = c[2].replace(/\s*\((?:cite-\d+(?:,| and)?\s*)+\)/g, '');
      if (text && !/^(?:cite-\d+[\s;,.]*(?:and\s)?)+/.test(text)) p.appendChild(el('code', '', text));
    }
    var story = STORY[RUNS[run].id + ' ' + f.task + ':' + f.repeat], key = f.at == null ? -1 : f.chain.findIndex(function (c) { return c[0] === 'event ' + f.at; });
    if (story) body.appendChild(el('p', 'story', story)); else part('Root cause', f.cause, 'cause');
    if (key >= 0) event(f.chain[key], true);
    if (story) part('Root cause', f.cause);
    part('What happened', f.seen);
    f.chain.forEach(function (c, k) { if (k !== key) event(c, false); });
    body.appendChild(el('small', 'src', 'LiveCodeBench problem ' + f.task + ', attempt ' + (f.repeat + 1)));
    var jump = el('button', 'jump', 'Open in the dashboard'); jump.type = 'button';
    jump.addEventListener('click', function () { take(); document.dispatchEvent(new CustomEvent('autofa:open', { detail: { run: RUNS[run].id, task: f.task, repeat: f.repeat } })); });
    body.appendChild(jump); diag.appendChild(body);
    var nav = el('div', 'dn');
    [['Previous', -1], ['Next', 1]].forEach(function (x, k) {
      var b = el('button', '', x[0]); b.type = 'button'; b.disabled = list.length < 2;
      b.addEventListener('click', function () { take(); choose(list[(at + x[1] + list.length) % list.length]); var n = diag.querySelectorAll('.dn button')[k]; if (n) n.focus({ preventScroll: true }); });
      nav.appendChild(b); if (!k) nav.appendChild(el('span', '', at + 1 + ' of ' + list.length));
    });
    diag.appendChild(nav);
    [].forEach.call(tree.querySelectorAll('.row'), function (b) { b.setAttribute('aria-pressed', b.dataset.mode === mode); });
    caption(); kick();
  }

  function caption() {
    if (!data) return;
    var m = mode && stage === 3 && data.modes[mode]; cap.textContent = '';
    function b(t) { cap.appendChild(el('b', '', t)); } function s(t) { cap.appendChild(document.createTextNode(t)); }
    if (stage === 0) { b(RUNS[run].name + ' passed ' + pct() + ' of its rollouts in this LiveCodeBench run.');  }
    else if (stage === 1) { b('Open up the score and there are ' + data.failed + ' failures.'); s(' Logs show the symptoms, like these. They don’t show the cause.'); }
    else if (stage === 2 || !m) {
      var g = data.codes.reduce(function (n, k) { return n + (data.modes[k].fault === 'grader' ? data.modes[k].count : 0); }, 0);
      b('AutoFA traces each failed rollout back to the earliest failure it never recovers from.'); s(g ? ' Here it traced ' + g + ' of ' + data.failed + ' failures to the grader, not the model.' : ' It also shows who was at fault.');
    }
    else {
      b(m.count + ' of ' + data.failed + ' failures. '); s(mode === 'no_supported_failure' ? 'The evidence didn’t support any known cause, so AutoFA recommends human review instead of guessing.' : m.definition);
      var o = RUNS.filter(function (r, i) { return i !== run && r.d && r.d.modes[mode]; }).map(function (r) { return r.name + ' (' + r.d.modes[mode].count + ')'; });
      if (o.length && mode !== 'no_supported_failure') s(' Also found in ' + o.join(' and ') + '.');
    }
  }

  function setStage(s) {
    stage = s; since = 0; hero.dataset.stage = s;
    stepBtns.forEach(function (b, i) { b.setAttribute('aria-pressed', i === s); });
    if (s < 3) { sel = -1; mode = null; [].forEach.call(tree.querySelectorAll('.row'), function (b) { b.setAttribute('aria-pressed', false); }); }
    else if (sel < 0) { sel = 0; choose(find(RUNS[run].feature[feat])); }
    if (still) { G = s > 1 ? 1 : 0; F = E = s > 0 ? 1 : 0; }
    caption(); kick();
  }
  // The visitor took over: hold the tour, then pick it up again once they go quiet (see frame).
  function take() { auto = false; touched = performance.now(); play.textContent = 'Play tour'; }

  function resume() { auto = true; frozen = false; since = 0; play.textContent = 'Pause'; }

  // ---- drawing --------------------------------------------------------------
  function wrap(text) {
    var out = [''], n = 0;
    text.split(' ').forEach(function (w) { if ((out[n] + ' ' + w).length > 20 && out[n]) out[++n] = w; else out[n] += (out[n] ? ' ' : '') + w; });
    return out;
  }
  function leader(x1, y1, x2, y2, c) {
    ctx.setLineDash([2, 4]); ctx.strokeStyle = rgba(c, .75); ctx.lineWidth = 1; ctx.beginPath(); ctx.moveTo(x1, y1);
    ctx.bezierCurveTo(x1 + (x2 - x1) * .5, y1, x1 + (x2 - x1) * .5, y2, x2, y2); ctx.stroke(); ctx.setLineDash([]);
  }
  function draw() {
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0); ctx.clearRect(0, 0, W, H); if (!data) return;
    var fh = bot - top, show = ease(born / .9), T = clock, lanes = [[], [], []], i, d;
    hubs.forEach(function (h) { h.sx = h.x + px * 10; h.sy = h.y + py * 7; });
    for (i = 0; i < dots.length; i++) {
      d = dots[i];
      var dep = .25 + d.z * .75, g = d.f ? ease(G * 1.6 - d.w * .6) : 0;
      var x = d.u * (W + 60) - 30 + Math.sin(T * .16 + d.ph) * 16 * dep + px * 46 * dep, y = top - 8 + d.v * (fh + 10) + Math.cos(T * .19 + d.ph * 2) * 11 * dep + py * 26 * dep;
      if (g > 0) { var sw = Math.sin(g * Math.PI) * 40 * (d.w - .5); x += (d.h.sx + d.tx - x) * g + sw; y += (d.h.sy + d.ty - y) * g - sw * .6; }
      var e = ease(E * 1.5 - d.w * .5);
      if (e < 1) { var kick = Math.sin(e * Math.PI) * 60 * d.z; x = d.rx + (x - d.rx) * e + (d.rx - ring.x) / ring.r * kick; y = d.ry + (y - d.ry) * e + (d.ry - ring.y) / ring.r * kick; }
      d.x = x; d.y = y; d.g = g; d.dep = dep;
      if (!d.f) lanes[Math.min(2, d.z * 3 | 0)].push(d);
    }
    // Passing runs, batched by depth.
    var ec = ease(E), whole = 1 - ec;
    lanes.forEach(function (list, k) {
      var a = ([.34, .55, .8][k] * ec + .95 * whole) * show * (1 - .3 * F) * (1 - .62 * G);
      ctx.beginPath(); list.forEach(function (d) { ctx.moveTo(d.x, d.y); ctx.lineTo(d.x + Math.cos(d.a) * d.l, d.y + Math.sin(d.a) * d.l * .7); });
      ctx.strokeStyle = rgba(PASS, a * .42 * ec); ctx.lineWidth = .7; ctx.stroke();
      ctx.beginPath(); list.forEach(function (d) { var r = (.6 + d.z * d.z * 1.5) * ec + 2 * whole; ctx.moveTo(d.x + r, d.y); ctx.arc(d.x, d.y, r, 0, 6.283); });
      ctx.fillStyle = rgba(mix(mix(PASS, [225, 255, 185], .5), [126, 205, 30], whole), a); ctx.fill();
    });
    // Keep the cause list readable by clearing the field behind it.
    if (wide && G > 0) {
      var clr = ctx.createLinearGradient(box.x - 20, 0, box.x + 70, 0); clr.addColorStop(0, 'rgba(0,0,0,' + (.9 * G) + ')'); clr.addColorStop(1, 'rgba(0,0,0,0)');
      ctx.globalCompositeOperation = 'destination-out'; ctx.fillStyle = clr; ctx.fillRect(0, top - 20, box.x + 70, fh + 40); ctx.globalCompositeOperation = 'source-over';
    }
    var settled = ease((G - .55) / .45);
    hubs.forEach(function (h) {
      var c = FAULT[h.m.fault].c, on = mode === h.code, dim = mode && !on; if (settled <= 0) return;
      var R = h.r + 26, q = ctx.createRadialGradient(h.sx, h.sy, 0, h.sx, h.sy, R);
      q.addColorStop(0, rgba(c, (on ? .26 : dim ? .05 : .12) * settled)); q.addColorStop(1, rgba(c, 0)); ctx.fillStyle = q; ctx.fillRect(h.sx - R, h.sy - R, R * 2, R * 2);
    });
    for (i = 0; i < data.failed; i++) {
      d = dots[i]; var on = mode === d.f.mode, c = mix(mix(FAIL, RED, F), colour(d.f.mode), d.g), a = (.4 + .6 * d.dep) * show;
      a += (.95 - a) * Math.max(F * .6, d.g); if (mode && d.g > .5) a *= on ? 1 : .5;
      var ex = d.g > .02 ? d.x + (d.h.sx - d.x) * d.g * .8 + Math.cos(d.a) * d.l * (1 - d.g) : d.x + Math.cos(d.a) * d.l, ey = d.g > .02 ? d.y + (d.h.sy - d.y) * d.g * .8 + Math.sin(d.a) * d.l * .7 * (1 - d.g) : d.y + Math.sin(d.a) * d.l * .7;
      ctx.strokeStyle = rgba(c, a * (on ? .34 : .2) * ec); ctx.lineWidth = .7; ctx.beginPath(); ctx.moveTo(d.x, d.y); ctx.lineTo(ex, ey); ctx.stroke();
      ctx.fillStyle = rgba(c, a); ctx.beginPath(); ctx.arc(d.x, d.y, 1.2 + whole * .8 + F * .5 + d.g * .6, 0, 6.283); ctx.fill();
      if (F > .05 && F < .98) { ctx.strokeStyle = rgba(RED, (1 - F) * .8); ctx.beginPath(); ctx.arc(d.x, d.y, 2 + F * 14, 0, 6.283); ctx.stroke(); }
    }
    // The score itself. It grows and fades as the ring breaks apart.
    var sa = show * (1 - ease(E * 2.6));
    if (sa > 0) {
      ctx.save(); ctx.translate(ring.x, ring.y); var z = 1 + E * .9; ctx.scale(z, z); ctx.textAlign = 'center';
      var u = ring.r / 200;
      ctx.fillStyle = 'rgba(255,255,255,' + sa + ')'; ctx.font = '400 ' + Math.round(80 * u) + 'px "Source Serif 4","Iowan Old Style","Palatino Linotype",Georgia,serif';
      ctx.fillText(pct(), 0, 14 * u);
      ctx.fillStyle = 'rgba(176,186,196,' + sa + ')'; ctx.font = Math.max(12, Math.round(16 * u)) + 'px "DM Sans",system-ui,-apple-system,"Segoe UI",sans-serif'; ctx.fillText('of ' + data.scored.toLocaleString('en-US') + ' rollouts passed', 0, 46 * u);
      ctx.fillStyle = rgba([255, 140, 122], sa * ease((born - .9) / .7)); ctx.fillText(data.failed + ' failed. Why?', 0, 74 * u);
      ctx.restore();
    }
    // What the log says about a failed run, before AutoFA explains it.
    var na = ease((F - .5) * 2) * ease((E - .6) / .4) * (1 - ease(G * 4));
    if (na > 0) {
      ctx.textAlign = 'left'; ctx.font = '12px "SF Mono",Menlo,Consolas,monospace';
      notes.forEach(function (n, k) {
        var a = na * ease(F * 2 - 1 - k * .02), w = ctx.measureText(n.t).width + 16, x = clamp(n.d.x + 10, 6, W - w - 6), y = n.d.y - 11;
        ctx.fillStyle = 'rgba(16,8,8,' + (.92 * a) + ')'; ctx.strokeStyle = rgba(RED, .45 * a); ctx.lineWidth = 1;
        ctx.beginPath(); if (ctx.roundRect) ctx.roundRect(x, y, w, 22, 6); else ctx.rect(x, y, w, 22); ctx.fill(); ctx.stroke();
        ctx.fillStyle = 'rgba(255,190,180,' + a + ')'; ctx.fillText(n.t, x + 8, y + 15);
      });
    }
    ctx.textAlign = 'center'; ctx.font = '11px "SF Mono",Menlo,Consolas,monospace';
    hubs.forEach(function (h) {
      var on = mode === h.code; if (settled <= .4 || (h.r < 24 && !on)) return;
      var c = FAULT[h.m.fault].c, lines = wide || on ? wrap(plain(h.code)) : ['']; lines[lines.length - 1] += (lines[0] ? ' · ' : '') + h.m.count;
      var lx = clamp(h.sx, 76, W - 76); if (!lines[0].match(/\D/)) lx = h.sx;
      lines.forEach(function (t, k) {
        var y = h.sy + h.r + 17 + k * 14; ctx.lineWidth = 4; ctx.lineJoin = 'round'; ctx.strokeStyle = 'rgba(5,6,7,.85)'; ctx.strokeText(t, lx, y);
        ctx.fillStyle = rgba(on ? mix(c, [255, 255, 255], .45) : c, (mode && !on ? .55 : .95) * settled); ctx.fillText(t, lx, y);
      });
    });
    var hr = hero.getBoundingClientRect(), s = sel >= 0 && dots[sel];
    if (s && s.g > .9) {
      var sc = colour(mode), pulse = 7 + Math.sin(T * 3) * 1.5;
      if (wide) {
        var row = tree.querySelector('[aria-pressed=true]'), pr = diag.getBoundingClientRect();
        if (row) { var rr = row.getBoundingClientRect(), tr = tree.getBoundingClientRect(); leader(tr.right - hr.left + 2, clamp(rr.top + rr.height / 2, tr.top, tr.bottom) - hr.top, s.h.sx - s.h.r - 8, s.h.sy, sc); }
        leader(s.x + 8, s.y, pr.left - hr.left - 2, pr.top - hr.top + 26, sc);
      }
      ctx.fillStyle = '#fff'; ctx.beginPath(); ctx.arc(s.x, s.y, 3, 0, 6.283); ctx.fill();
      ctx.strokeStyle = rgba(sc, 1); ctx.lineWidth = 1.4; ctx.beginPath(); ctx.arc(s.x, s.y, pulse, 0, 6.283); ctx.stroke();
    }
    // Pointer: name the run underneath.
    var over = onScore(); hot = over || stage === 0 ? -1 : near(mx, my); var hd = hot >= 0 && dots[hot];
    tip.classList.toggle('show', !!hd); cv.style.cursor = over || (hd && hd.f) ? 'pointer' : '';
    if (hd) {
      ctx.strokeStyle = 'rgba(255,255,255,.9)'; ctx.lineWidth = 1.2; ctx.beginPath(); ctx.arc(hd.x, hd.y, 6, 0, 6.283); ctx.stroke();
      tip.textContent = hd.f ? stage < 2 ? 'Failed. Click to see why' : plain(hd.f.mode) : 'Passed';
      tip.style.setProperty('--c', (hd.f ? colour(hd.f.mode) : PASS).join(','));
      tip.style.transform = 'translate(' + clamp(hd.x + 12, 6, Math.max(6, W - tip.offsetWidth - 6)) + 'px,' + (hd.y + 12) + 'px)';
    }
  }
  function onScore() { return stage === 0 && ring && mx > -1 && Math.hypot(mx - ring.x, my - ring.y) < ring.r + 8; }
  function near(x, y) {
    var best = -1, bd = 1e9; if (x < 0) return -1;
    dots.forEach(function (d, i) { var dx = d.x - x, dy = d.y - y, q = dx * dx + dy * dy, lim = d.f ? 196 : 49, w = d.f ? q * .3 : q; if (q < lim && w < bd) { bd = w; best = i; } });
    return best;
  }

  function frame(now) {
    raf = 0; var dt = clamp((now - last) / 1000, 0, .25); last = now;
    if (data) {
      if (!frozen) clock += dt;
      born += dt; since += dt; if (still) born = 9;
      E = clamp(E + (stage > 0 ? dt / 1.7 : -dt / 1.3), 0, 1);
      F = clamp(F + (stage > 0 ? dt / 1.1 : -dt / .7), 0, 1); G = clamp(G + (stage > 1 ? dt / 1.7 : -dt / 1), 0, 1);
      var tx = mx > 0 && !frozen ? mx / W - .5 : 0, ty = mx > 0 && !frozen ? (my - top) / (bot - top) - .5 : 0; px += (tx - px) * .05; py += (ty - py) * .05;
      if (!auto && !frozen && now - touched > IDLE && !hero.querySelector(':focus-visible')) resume();
      if (auto) {
        if (stage < 3) { if (since > HOLD[stage]) setStage(stage + 1); }
        else if (since > READ && !diag.matches(':hover')) {
          since = 0; feat++;
          if (feat < RUNS[run].feature.length) choose(find(RUNS[run].feature[feat])); else { stage = 0; auto = true; var n = (run + 1) % RUNS.length; since = -99; open(n); }
        }
      }
    }
    draw(); if (visible && !document.hidden) raf = requestAnimationFrame(frame);
  }
  function kick() { if (!raf && visible) { last = performance.now(); raf = requestAnimationFrame(frame); } }

  // ---- input ----------------------------------------------------------------
  function where(e) {
    var r = hero.getBoundingClientRect(), over = e.target.closest && e.target.closest('#tree,#diag,#hero-foot,a,button');
    if (over) { mx = my = -1e4; } else { mx = e.clientX - r.left; my = e.clientY - r.top; }
  }
  hero.addEventListener('pointermove', function (e) { touched = performance.now(); where(e); });
  hero.addEventListener('keydown', function () { touched = performance.now(); });
  diag.addEventListener('scroll', function () { touched = performance.now(); }, true);
  hero.addEventListener('pointerleave', function () { mx = my = -1e4; });
  hero.addEventListener('click', function (e) { where(e); if (onScore()) { resume(); setStage(1); return; } if (stage === 0) return; var i = near(mx, my); if (i >= 0 && dots[i].f) { take(); choose(i); } });
  runBtns.forEach(function (b, i) { b.addEventListener('click', function () {
    // Before the drill-down, show the new model's score and play from there. Otherwise stay on the evidence.
    if (stage < 2 && !still) { stage = 0; resume(); open(i); } else { take(); stage = 3; open(i, function () { setStage(3); }); }
  }); });
  stepBtns.forEach(function (b, i) { b.addEventListener('click', function () { take(); setStage(i); }); });
  play.addEventListener('click', function () { if (auto) { take(); frozen = true; } else resume(); kick(); });
  document.addEventListener('visibilitychange', kick);
  new IntersectionObserver(function (es) { visible = es[0].isIntersecting; kick(); }).observe(hero);
  if (window.ResizeObserver) { var ro = new ResizeObserver(measure); ro.observe(hero); ro.observe(gap); } else addEventListener('resize', measure);
  play.textContent = auto ? 'Pause' : 'Play tour'; measure(); open(0);
})();
