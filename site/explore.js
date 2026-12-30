// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Interactive section below the hero: the live dashboard.
// It shows AutoFA's published example reports.
(function () {
  var $ = function (id) { return document.getElementById(id); };
  function press(list, on) { list.forEach(function (b, i) { b.setAttribute('aria-pressed', i === on); }); }
  var still = matchMedia('(prefers-reduced-motion: reduce)').matches;

  // ---- live dashboard ---------------------------------------------------------
  // The report is built for a full window. Embedded, it gets one toolbar (outside the frame) and a
  // list with the diagnosis beside it. Only the presentation changes; the report renders its own data.
  var frame = $('dash'), shell = $('dash-shell'), box = $('browser'), RUN = ['super', 'glm', 'inkling'], run = -1, ready = null;
  var dashRuns = [].slice.call(document.querySelectorAll('[data-dash]')), views = [].slice.call(document.querySelectorAll('[data-view]'));
  var EMBED = [
    ':root{--page:#07090b;--card:#0e1114;--card2:#12161a;--card3:#1b2026;--hover:#161b20;--line1:#20262c;--line:#343c45;--t3:#98a2ad;--green:#8be234}',
    'html{scrollbar-width:thin;scrollbar-color:#2a2f36 transparent}body{font-size:15px}.chrome,.tabs,.pick-hide{display:none!important}.main{max-width:none;padding:22px 26px}:focus-visible{outline:2px solid #8be234;outline-offset:-2px}',
    '#overview-filters{display:none}.chart h2,.section-title{font-size:18px}.caption{font-size:13.5px}.legend{gap:9px 18px}.legend span{font-size:13px}.stack{height:38px}.group h3,.outcome h3{font-size:15px}.outcome-line{font-size:14px}.outcome-line b{font-size:18px}.bar-label{font-size:14px}.bar-value{font-size:12.5px}.bar-row{margin:11px 0;grid-template-columns:minmax(150px,1.4fr) 1fr 92px}.meta,.sub{font-size:12.5px}.chart,.card{padding:20px 22px}.eyebrow{font:600 13px var(--font);letter-spacing:0;text-transform:none}',
    '#case-filters{position:sticky;top:0;z-index:5;display:grid;grid-template-columns:1fr 1fr;gap:10px;margin:0;padding:14px 16px;border:0;border-bottom:1px solid var(--line1);border-radius:0;background:var(--page)}.filters label{font-size:13px;font-weight:500;text-transform:none}.filters select,.filters input{height:38px;font-size:14px;color:var(--t1)}',
    '#cases .toolbar{padding:10px 16px 6px}#cases .toolbar .inline{display:none}#cases .toolbar p{margin:0}#cases .table-wrap{border:0;border-radius:0;overflow:visible}#cases thead{display:none}#cases table,#cases tbody{display:block}body[data-view=cases] .main{padding:0}',
    'tr.click{display:block;padding:12px 16px 13px;border-left:3px solid transparent;border-bottom:1px solid var(--line1)}tr.click td{display:block;border:0;padding:0;background:none!important}tr.click td:nth-child(n+4),tr.click td:nth-child(2) br,tr.click td:nth-child(2) .term-link{display:none}tr.click td:nth-child(2){font-weight:600;line-height:1.35}tr.click td:nth-child(1){font-size:12.5px;color:var(--t3);margin-bottom:2px}tr.click td:nth-child(3){font-size:14px;line-height:1.45;color:var(--t3);margin-top:3px;display:-webkit-box;-webkit-line-clamp:2;-webkit-box-orient:vertical;overflow:hidden}.none{padding:26px 16px;color:var(--t3)}.none .btn{display:block;margin-top:12px}tr.click:hover{background:var(--hover)}tr.click.sel{background:var(--card3);border-left-color:var(--c,#8be234)}.dot{display:inline-block;width:8px;height:8px;border-radius:50%;background:var(--c);margin-right:7px}#case-pager{margin:14px 16px;align-items:center}',
    '.inspector{top:0;max-height:none;border:0;background:var(--card)}.ins-head{padding:14px 24px;z-index:2}.ins-title{font:600 17px var(--font)}.ins-body{display:flex;flex-direction:column}.ins-side{border:0;padding:18px 24px 4px;order:-1}.ins-main{padding:14px 24px 30px}.block{border:0;background:none;padding:3px 0 6px;font-size:15.5px;line-height:1.55;color:var(--t1)}.ins-side p{margin:12px 0 4px}body[data-pane=case] .ins-side p:nth-of-type(n+3){display:none}body[data-pane=case] .ins-side p:nth-of-type(1){font-size:17px}body[data-pane=case] .ins-side p b{font-size:13px;font-weight:600;color:var(--t3)}.stat>span{font-size:12.5px;text-transform:none;color:var(--t3)}.chain li{margin-bottom:12px;line-height:1.5}.chain .sub{display:block;margin-top:3px;line-height:1.55;color:#cfe9b0}',
    '@media(min-width:860px){#cases{width:400px;border-right:1px solid var(--line1);min-height:100vh}body[data-view=cases] .inspector{left:400px;display:block}body[data-view=cases][data-pane=case] #ins-close{display:none}body:not([data-view=cases]) .inspector{left:auto;width:min(520px,60%);border-left:1px solid var(--line);box-shadow:-20px 0 60px #000}}',
    '@media(max-width:859px){.outcome{min-width:0}.outcome h3{overflow-wrap:anywhere}.main{padding:14px}.chart,.card{padding:16px}.ins-side{padding:16px 16px 0}.ins-main{padding:12px 16px 26px}.ins-head{padding:12px 16px}.bar-row{grid-template-columns:1fr 1fr 84px}}'
  ].join('\n');
  var TONE = { model: '#8be234', grader: '#ffb84d' };
  function dress(w) {
    var d = w.document, body = d.body, list = d.getElementById('case-rows'), close = d.getElementById('ins-close'), sel = null, by = {};
    var st = d.createElement('style'); st.textContent = EMBED; d.head.appendChild(st);
    JSON.parse(d.getElementById('report-data').textContent).rollouts.forEach(function (r) { by[r.report_key] = r; });
    function name(r) { return 'Problem ' + r.task_id + ', attempt ' + (r.repeat + 1); }
    function roomy() { return w.innerWidth >= 860; }
    function view() { return d.querySelector('.section.active').id; }
    function mark() { [].forEach.call(list.children, function (tr) { var on = tr.dataset.id === sel; tr.classList.toggle('sel', on); if (tr.dataset.id) tr.setAttribute('aria-pressed', on); }); }
    // Filters with a single choice are only noise here. The full report still has all of them.
    [].forEach.call(d.querySelectorAll('#case-filters label'), function (l) { var k = l.querySelector('[data-k]').dataset.k; if (k !== 'mode' && k !== 'search') l.classList.add('pick-hide'); });
    d.querySelector('#case-filters [data-clear]').classList.add('pick-hide');
    var find = d.querySelector('#case-filters [data-k=search]'); find.placeholder = 'Problem number'; find.parentNode.firstChild.textContent = 'Search';
    var inspect = w.inspect, term = w.inspectTerm;
    w.inspect = function (id, i) { inspect(id, i); sel = id; body.dataset.pane = 'case'; close.textContent = 'Back to list'; d.getElementById('ins-title').textContent = name(by[id]); d.getElementById('inspector').scrollTop = 0; mark(); };
    w.inspectTerm = function (code) { term(code); body.dataset.pane = 'term'; close.textContent = view() === 'cases' ? 'Back to diagnosis' : 'Close'; d.getElementById('inspector').scrollTop = 0; };
    close.addEventListener('click', function () { if (view() === 'cases' && sel && (roomy() || body.dataset.pane === 'term')) w.inspect(sel); });
    function rows() {
      [].forEach.call(list.children, function (tr) {
        var r = by[tr.dataset.id]; if (!r) return;
        var j = r.judgments[r.representative || 0]; tr.style.setProperty('--c', TONE[r.fault_side] || '#96a8be');
        tr.cells[0].textContent = name(r); tr.cells[2].textContent = j.observed_system_failure || ''; tr.cells[1].insertBefore(d.createElement('span'), tr.cells[1].firstChild).className = 'dot';
        tr.tabIndex = 0; tr.setAttribute('role', 'button');
      });
      if (!list.children.length) {
        var none = d.createElement('div'); none.className = 'none'; none.textContent = 'No failures match. ';
        var all = d.createElement('button'); all.className = 'btn'; all.textContent = 'Show all failures'; all.setAttribute('data-clear', ''); none.appendChild(all); list.appendChild(none); return;
      }
      if (view() === 'cases' && roomy()) { var first = list.querySelector('tr[data-id]'); if (first && ![].some.call(list.children, function (t) { return t.dataset.id === sel; })) w.inspect(first.dataset.id); }
      mark();
    }
    new w.MutationObserver(rows).observe(list, { childList: true });
    list.addEventListener('keydown', function (e) {
      var tr = e.target; if (tr.tagName !== 'TR') return;
      if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); w.inspect(tr.dataset.id); }
      var next = e.key === 'ArrowDown' ? tr.nextElementSibling : e.key === 'ArrowUp' ? tr.previousElementSibling : null;
      if (next) { e.preventDefault(); next.focus({ preventScroll: true }); show(next); if (roomy()) w.inspect(next.dataset.id); }
    });
    // scrollIntoView would also move the page around the frame.
    function show(tr) { var b = tr.getBoundingClientRect(), t = d.getElementById('case-filters').offsetHeight + 8; if (b.top < t) w.scrollBy(0, b.top - t); else if (b.bottom > w.innerHeight) w.scrollBy(0, b.bottom - w.innerHeight + 8); }
    function sync() {
      var v = view(); body.dataset.view = v; views.forEach(function (b) { b.setAttribute('aria-pressed', b.dataset.view === v); });
      if (v === 'cases' && roomy()) { if (sel && body.dataset.pane !== 'none') w.inspect(sel); else rows0(); } else if (v !== 'cases') d.getElementById('inspector').classList.remove('open');
    }
    function rows0() { var first = list.querySelector('tr[data-id]'); if (first) w.inspect(first.dataset.id); }
    var tab = w.showTab; w.showTab = function (n) { tab(n); sync(); };
    w.addEventListener('resize', function () { if (view() === 'cases' && roomy() && !d.querySelector('.inspector.open')) rows0(); });
    w.reveal = function (id) {
      var r = by[id], n = 0; tap(w, 'clear'); tap(w, 'mode', r.selected_code);
      while (!list.querySelector('tr[data-id=' + JSON.stringify(id) + ']') && n++ < 9) tap(w, 'page', '1');
      setTimeout(function () { w.inspect(id); var tr = [].filter.call(list.children, function (t) { return t.dataset.id === id; })[0]; if (tr) show(tr); }, 60);
    };
    w.pick = function (task, repeat) { return Object.keys(by).filter(function (k) { return String(by[k].task_id) === String(task) && by[k].repeat === repeat; })[0]; };
    rows(); sync();
  }
  function load(i) {
    if (i === run) return ready;
    var keep = views.filter(function (b) { return b.getAttribute('aria-pressed') === 'true'; })[0];
    run = i; press(dashRuns, i); $('dash-full').href = 'dashboard/' + RUN[i] + '.html'; frame.style.opacity = 0;
    return (ready = new Promise(function (ok) {
      frame.onload = function () { var w = frame.contentWindow; if (run !== i || !w.showTab) return; dress(w); w.showTab(keep ? keep.dataset.view : 'overview'); frame.style.opacity = 1; ok(w); };
      frame.src = 'dashboard/' + RUN[i] + '.html';
    }));
  }
  // The report handles clicks by data attribute, so drive it the same way a visitor would.
  function tap(w, key, value) { var b = w.document.createElement('button'); b.hidden = true; b.setAttribute('data-' + key, value || ''); w.document.body.appendChild(b); b.click(); b.remove(); }
  function openCase(id, task, repeat) {
    var i = RUN.indexOf(id); if (i < 0 || !frame) return;
    box.scrollIntoView({ behavior: still ? 'auto' : 'smooth' });
    load(i).then(function (w) { var k = w.pick(task, repeat); if (k) w.reveal(k); });
  }
  if (frame) {
    dashRuns.forEach(function (b, i) { b.addEventListener('click', function () { load(i); }); });
    views.forEach(function (b) { b.addEventListener('click', function () { load(Math.max(run, 0)).then(function (w) {
      if (b.dataset.view === 'overview') tap(w, 'clear'); // Its filters are hidden here, so never leave one on.
      w.showTab(b.dataset.view);
    }); }); });
    document.addEventListener('autofa:open', function (e) { openCase(e.detail.run, e.detail.task, e.detail.repeat); });
    // Scrolling the page past the report shouldn't get stuck inside it, so the report only takes over
    // once the pointer moves or taps on it, and lets go when the pointer leaves.
    var gate = $('dash-go'), wheel = 0, live = function (on) { shell.classList.toggle('live', on); };
    addEventListener('scroll', function () { wheel = performance.now(); }, { passive: true });
    gate.addEventListener('pointermove', function (e) { if (e.pointerType === 'mouse' && performance.now() - wheel > 200) live(true); });
    gate.addEventListener('click', function () { live(true); frame.focus(); });
    shell.addEventListener('pointerleave', function (e) { if (e.pointerType === 'mouse') live(false); });
    new IntersectionObserver(function (es) { if (es[0].isIntersecting && run < 0) load(0); }, { rootMargin: '700px' }).observe(shell);
    new IntersectionObserver(function (es) { if (!es[0].isIntersecting) live(false); }).observe(shell);
    var big = $('dash-big'); big.hidden = !box.requestFullscreen;
    big.addEventListener('click', function () { if (document.fullscreenElement) document.exitFullscreen(); else box.requestFullscreen(); });
    document.addEventListener('fullscreenchange', function () { big.textContent = document.fullscreenElement ? 'Exit full screen' : 'Full screen'; });
  }
})();
