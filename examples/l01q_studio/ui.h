#pragma once
#include <string_view>

namespace l01q_studio {

inline constexpr std::string_view kIndexHtml = R"L01Q_STUDIO_HTML(<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>L01Q Studio — Live Kernel Explorer & C++ Generator</title>
<style>
  :root {
    --bg: #0d1117; --panel: #131922; --panel2: #18202c; --border: #263142;
    --text: #e6edf3; --muted: #8b9bb0; --accent: #38bdf8; --green: #34d399;
    --red: #f87171; --amber: #fbbf24; --purple: #c084fc;
  }
  * { box-sizing: border-box; }
  html, body { margin:0; height:100%; background:var(--bg); color:var(--text); font:13px/1.45 -apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif; overflow:hidden; }
  .app { display:grid; grid-template-rows:44px 1fr; height:100vh; }
  header { display:flex; align-items:center; gap:12px; padding:0 14px; background:var(--panel); border-bottom:1px solid var(--border); }
  .logo { font-weight:700; letter-spacing:.03em; color:var(--accent); font-size:15px; }
  .badge { font-size:11px; padding:2px 8px; border-radius:999px; background:#1e293b; color:var(--muted); border:1px solid var(--border); }
  .badge.ok { color:var(--green); border-color:#134e4a; background:#062c24; }
  .badge.err { color:var(--red); border-color:#7f1d1d; background:#2b0d0d; }
  .spacer { flex:1; }
  button { background:var(--panel2); color:var(--text); border:1px solid var(--border); border-radius:6px; padding:5px 10px; font-size:12px; cursor:pointer; }
  button:hover { border-color:var(--accent); color:#fff; }
  button.primary { background:#0284c7; border-color:#0ea5e9; color:#fff; font-weight:600; }
  button.primary:hover { background:#0369a1; }
  button:disabled { opacity:.4; cursor:not-allowed; }

  .main { display:grid; grid-template-columns:260px 1fr 1fr; min-height:0; }
  .sidebar { background:var(--panel); border-right:1px solid var(--border); display:flex; flex-direction:column; min-height:0; }
  .search { padding:8px; border-bottom:1px solid var(--border); }
  .search input { width:100%; background:var(--bg); border:1px solid var(--border); color:var(--text); border-radius:6px; padding:6px 8px; font-size:12px; outline:none; }
  .search input:focus { border-color:var(--accent); }
  .tree { overflow:auto; flex:1; padding:6px 0; }
  .sec-title { font-size:10px; text-transform:uppercase; letter-spacing:.08em; color:var(--muted); padding:10px 12px 4px; font-weight:700; }
  details.grp { margin:2px 0; }
  details.grp summary { list-style:none; cursor:pointer; padding:5px 10px; font-size:12px; font-weight:600; color:#cbd5e1; display:flex; align-items:center; gap:6px; user-select:none; }
  details.grp summary::-webkit-details-marker { display:none; }
  details.grp summary:hover { background:#18212f; color:#fff; }
  details.grp summary .chev { font-size:9px; color:var(--muted); width:10px; transition:transform .12s; }
  details.grp[open] summary .chev { transform:rotate(90deg); }
  details.grp summary .cnt { margin-left:auto; font-size:10px; color:var(--muted); background:#1e293b; padding:1px 6px; border-radius:999px; font-weight:500; }
  .item { padding:4px 12px 4px 26px; cursor:pointer; white-space:nowrap; overflow:hidden; text-overflow:ellipsis; font-size:12px; color:#c9d1d9; border-left:2px solid transparent; }
  .item:hover { background:#1c2533; }
  .item.active { background:#172538; color:var(--accent); border-left-color:var(--accent); font-weight:600; }

  .pane { display:flex; flex-direction:column; min-height:0; border-right:1px solid var(--border); }
  .pane:last-child { border-right:none; }
  .pane-bar { display:flex; align-items:center; gap:8px; padding:6px 10px; background:var(--panel); border-bottom:1px solid var(--border); min-height:36px; }
  .filepath { font-family:ui-monospace,SFMono-Regular,Menlo,monospace; font-size:12px; color:var(--muted); overflow:hidden; text-overflow:ellipsis; white-space:nowrap; }
  .editor-wrap { display:flex; flex:1; min-height:0; background:var(--bg); position:relative; }
  .gutter { width:44px; padding:10px 6px; text-align:right; font:13px/1.5 ui-monospace,SFMono-Regular,Menlo,monospace; color:#4b5563; background:#0b0f14; border-right:1px solid var(--border); user-select:none; overflow:hidden; }
  textarea.code { flex:1; border:none; outline:none; resize:none; padding:10px 12px; background:transparent; color:var(--text); font:13px/1.5 ui-monospace,SFMono-Regular,Menlo,monospace; tab-size:4; white-space:pre; overflow:auto; }
  .err-banner { padding:7px 12px; background:#2b0d0d; border-top:1px solid #7f1d1d; color:#fca5a5; font-family:ui-monospace,monospace; font-size:12px; display:none; }

  .tabs { display:flex; gap:4px; }
  .tab { padding:4px 10px; border-radius:5px; cursor:pointer; font-size:12px; color:var(--muted); border:1px solid transparent; }
  .tab.active { background:#172538; color:var(--accent); border-color:#1e3a5f; font-weight:600; }
  .tab-body { flex:1; min-height:0; overflow:auto; padding:12px; background:var(--bg); display:none; }
  .tab-body.active { display:block; }
  #tab-eval.active { display:flex; flex-direction:column; }
  pre.out { margin:0; font:12.5px/1.5 ui-monospace,SFMono-Regular,Menlo,monospace; white-space:pre; color:#dbeafe; }

  .kw { color:#f472b6; } .ty { color:#38bdf8; } .num { color:#fbbf24; } .cmt { color:#64748b; }
  .cards { display:grid; grid-template-columns:repeat(auto-fill,minmax(135px,1fr)); gap:10px; margin-bottom:14px; }
  .card { background:var(--panel); border:1px solid var(--border); border-radius:8px; padding:12px; }
  .card .k { font-size:11px; color:var(--muted); text-transform:uppercase; }
  .card .v { font-size:22px; font-weight:700; margin-top:4px; color:var(--text); }
  .card .v.ok { color:var(--green); } .card .v.warn { color:var(--amber); }

  .eval-grid { display:grid; grid-template-columns:repeat(auto-fill,minmax(150px,1fr)); gap:8px; margin-bottom:12px; }
  .param-box { background:var(--panel); border:1px solid var(--border); border-radius:6px; padding:8px; }
  .param-box label { display:block; font-size:11px; color:var(--muted); margin-bottom:4px; font-family:ui-monospace,monospace; }
  .param-box input { width:100%; background:var(--bg); border:1px solid var(--border); color:var(--text); border-radius:4px; padding:4px 6px; font-family:ui-monospace,monospace; font-size:12px; }
  .res-box { background:var(--panel); border:1px solid var(--border); border-radius:8px; padding:10px 12px; margin-bottom:12px; font-family:ui-monospace,monospace; }
  canvas.plot { width:100%; height:180px; background:#090d12; border:1px solid var(--border); border-radius:8px; display:block; margin-bottom:10px; }
  .row { display:flex; align-items:center; gap:8px; flex-wrap:wrap; margin-bottom:10px; }
  select, input.small { background:var(--panel); border:1px solid var(--border); color:var(--text); border-radius:5px; padding:4px 6px; font-size:12px; }
</style>
</head>
<body>
<div class="app">
  <header>
    <span class="logo">L01Q Studio</span>
    <span id="modeBadge" class="badge">LOCAL</span>
    <span id="statusBadge" class="badge">Ready</span>
    <div class="spacer"></div>
    <button id="btnNew">+ New .l01q</button>
    <button id="btnSave" class="primary">Save (Ctrl+S)</button>
    <button id="btnRefresh">Refresh Tree</button>
  </header>

  <div class="main">
    <aside class="sidebar">
      <div class="search"><input id="filter" placeholder="Filter kernels & .l01q files..."></div>
      <div id="tree" class="tree"></div>
    </aside>

    <section class="pane">
      <div class="pane-bar">
        <span id="curPath" class="filepath">scratch.l01q</span>
        <div class="spacer"></div>
        <span id="roTag" class="badge" style="display:none">READ-ONLY</span>
      </div>
      <div class="editor-wrap">
        <div id="gutter" class="gutter">1</div>
        <textarea id="editor" class="code" spellcheck="false"></textarea>
      </div>
      <div id="errBanner" class="err-banner"></div>
    </section>

    <section class="pane">
      <div class="pane-bar">
        <div class="tabs">
          <div class="tab active" data-tab="cpp">Generated C++</div>
          <div class="tab" data-tab="ir">L01Q IR</div>
          <div class="tab" data-tab="audit">Audit</div>
          <div class="tab" data-tab="eval">Eval &amp; Plot</div>
        </div>
        <div class="spacer"></div>
        <button id="btnCopyCpp">Copy C++</button>
      </div>

      <div id="tab-cpp" class="tab-body active"><pre id="cppOut" class="out"></pre></div>
      <div id="tab-ir" class="tab-body"><pre id="irOut" class="out"></pre></div>
      <div id="tab-audit" class="tab-body">
        <div id="auditCards" class="cards"></div>
        <div id="sigBox" class="res-box"></div>
      </div>
      <div id="tab-eval" class="tab-body">
        <div id="paramInputs" class="eval-grid"></div>
        <div id="evalResult" class="res-box">Edit parameters to evaluate live.</div>
        <div class="row">
          <label style="color:var(--muted);font-size:12px">Plot sweep:</label>
          <select id="plotParam"></select>
          <input id="plotMin" class="small" style="width:68px" value="0.0">
          <span style="color:var(--muted)">to</span>
          <input id="plotMax" class="small" style="width:68px" value="1.0">
          <label style="margin-left:auto;font-size:12px;color:var(--muted)"><input id="wantTrace" type="checkbox"> IR Trace</label>
        </div>
        <canvas id="plotCanvas" class="plot" width="640" height="180" style="flex-shrink:0"></canvas>
        <pre id="traceOut" class="out" style="display:none;flex:1;min-height:140px;overflow:auto;border:1px solid var(--border);padding:8px;border-radius:6px"></pre>
      </div>
    </section>
  </div>
</div>

<script>
const $ = id => document.getElementById(id);
let treeData = { files: [], inline: [], public_mode: false };
let currentPath = '';
let isReadOnly = false;
let lastCompiled = null;
let rawCpp = '';
let compileTimer = null;

function escHtml(s) {
  return s.replace(/[&<>]/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;'}[c]));
}

function highlightCpp(code) {
  let h = escHtml(code);
  h = h.replace(/(\/\/[^\n]*)/g, '<span class="cmt">$1</span>');
  h = h.replace(/\b(inline|constexpr|static|return|const|auto|if|else|for|while|struct|namespace)\b/g, '<span class="kw">$1</span>');
  h = h.replace(/\b(double|float|uint64_t|int64_t|bool|void|std)\b/g, '<span class="ty">$1</span>');
  return h;
}

function updateGutter() {
  const lines = $('editor').value.split('\n').length;
  let s = '';
  for (let i = 1; i <= lines; i++) s += i + '\n';
  $('gutter').textContent = s;
  $('gutter').scrollTop = $('editor').scrollTop;
}

$('editor').addEventListener('scroll', () => { $('gutter').scrollTop = $('editor').scrollTop; });
$('editor').addEventListener('input', () => { updateGutter(); scheduleCompile(); });
$('editor').addEventListener('keydown', e => {
  if (e.key === 'Tab') {
    e.preventDefault();
    const el = $('editor'), s = el.selectionStart, end = el.selectionEnd;
    el.value = el.value.substring(0, s) + '    ' + el.value.substring(end);
    el.selectionStart = el.selectionEnd = s + 4;
    updateGutter(); scheduleCompile();
  } else if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 's') {
    e.preventDefault(); saveCurrent();
  }
});

document.querySelectorAll('.tab').forEach(t => {
  t.onclick = () => {
    document.querySelectorAll('.tab,.tab-body').forEach(x => x.classList.remove('active'));
    t.classList.add('active');
    $('tab-' + t.dataset.tab).classList.add('active');
    if (t.dataset.tab === 'eval') runEval();
  };
});

$('btnCopyCpp').onclick = () => {
  navigator.clipboard.writeText(rawCpp);
  $('btnCopyCpp').textContent = 'Copied!';
  setTimeout(() => $('btnCopyCpp').textContent = 'Copy C++', 900);
};
$('btnRefresh').onclick = loadTree;
$('btnSave').onclick = saveCurrent;
$('btnNew').onclick = () => {
  const name = prompt('New .l01q relative path (e.g. examples/l01q_repl/kernels/my_kernel.l01q):', 'examples/l01q_repl/kernels/my_kernel.l01q');
  if (!name) return;
  currentPath = name; isReadOnly = treeData.public_mode;
  $('curPath').textContent = currentPath;
  $('roTag').style.display = isReadOnly ? '' : 'none';
  $('btnSave').disabled = isReadOnly;
  $('editor').value = '// New L01Q kernel\nfn wave(x: f64, freq: f64) -> (f64, f64) {\n    let s = fast_sin(x * freq);\n    let c = fast_cos(x * freq);\n    return (s, c);\n}\n';
  updateGutter(); compileNow();
};
$('filter').addEventListener('input', renderTree);

async function loadTree() {
  const r = await fetch('/api/tree');
  treeData = await r.json();
  $('modeBadge').textContent = treeData.public_mode ? 'PUBLIC SANDBOX' : 'LOCAL R/W';
  $('btnNew').disabled = treeData.public_mode;
  renderTree();
  if (!currentPath && treeData.files.length) openFile(treeData.files[0]);
}

function groupLabel(path) {
  const p = path.replace(/^examples\//, '');
  if (p === '00_l0_language_tour.l01q' || p.startsWith('l01q_repl/')) return 'Start Here & Basics';
  if (p.startsWith('audio_viz/')) return 'Audio Visualizer';
  if (p.startsWith('fractal_viz/fractals/')) return 'Fractal Formulas';
  if (p.startsWith('fractal_viz/palettes/')) return 'Fractal Palettes';
  const dir = p.includes('/') ? p.slice(0, p.lastIndexOf('/')) : 'Root';
  return dir;
}

function renderTree() {
  const q = $('filter').value.trim().toLowerCase();
  const prevOpen = new Set([...$('tree').querySelectorAll('details.grp[open]')].map(d => d.dataset.grp));
  const hasPrev = $('tree').children.length > 0;
  let html = '';

  const files = treeData.files.filter(f => !q || f.toLowerCase().includes(q));
  const fileGroups = new Map();
  for (const f of files) {
    const g = groupLabel(f);
    if (!fileGroups.has(g)) fileGroups.set(g, []);
    fileGroups.get(g).push(f);
  }
  const order = ['Start Here & Basics', 'Audio Visualizer', 'Fractal Formulas', 'Fractal Palettes'];
  const sortedFileGroups = [...fileGroups.keys()].sort((a, b) => {
    const ia = order.indexOf(a), ib = order.indexOf(b);
    if (ia !== -1 || ib !== -1) return (ia === -1 ? 99 : ia) - (ib === -1 ? 99 : ib);
    return a.localeCompare(b);
  });

  html += `<div class="sec-title">.l01q Examples (${files.length})</div>`;
  for (const g of sortedFileGroups) {
    const list = fileGroups.get(g);
    const key = 'f:' + g;
    const isOpen = !!q || list.includes(currentPath) || (hasPrev ? prevOpen.has(key) : g === 'Start Here & Basics');
    html += `<details class="grp" data-grp="${escHtml(key)}"${isOpen ? ' open' : ''}>` +
            `<summary><span class="chev">&#9654;</span><span>${escHtml(g)}</span><span class="cnt">${list.length}</span></summary>`;
    for (const f of list) {
      const act = f === currentPath ? ' active' : '';
      const shortName = f.split('/').pop();
      html += `<div class="item${act}" data-path="${escHtml(f)}" title="${escHtml(f)}">${escHtml(shortName)}</div>`;
    }
    html += `</details>`;
  }

  const inl = treeData.inline.filter(k => !q || k.label.toLowerCase().includes(q) || k.file.toLowerCase().includes(q));
  const inlGroups = new Map();
  for (const k of inl) {
    const parts = k.file.replace(/^examples\//, '').split('/');
    const g = parts.length > 1 ? parts[parts.length - 2] : parts[0];
    if (!inlGroups.has(g)) inlGroups.set(g, []);
    inlGroups.get(g).push(k);
  }
  html += `<div class="sec-title">Repo consteval Kernels (${inl.length})</div>`;
  for (const g of [...inlGroups.keys()].sort()) {
    const list = inlGroups.get(g);
    const key = 'i:' + g;
    const isOpen = !!q || list.some(k => k.id === currentPath) || (hasPrev && prevOpen.has(key));
    html += `<details class="grp" data-grp="${escHtml(key)}"${isOpen ? ' open' : ''}>` +
            `<summary><span class="chev">&#9654;</span><span>${escHtml(g)}</span><span class="cnt">${list.length}</span></summary>`;
    for (const k of list) {
      const act = k.id === currentPath ? ' active' : '';
      const shortName = k.label.split('  (')[0];
      html += `<div class="item${act}" data-path="${escHtml(k.id)}" title="${escHtml(k.file)}">${escHtml(shortName)}</div>`;
    }
    html += `</details>`;
  }
  $('tree').innerHTML = html;
  $('tree').querySelectorAll('.item').forEach(el => { el.onclick = () => openFile(el.dataset.path); });
}

async function openFile(path) {
  const r = await fetch('/api/file?path=' + encodeURIComponent(path));
  const d = await r.json();
  if (!d.ok) { alert(d.error || 'Failed to open'); return; }
  currentPath = d.path;
  isReadOnly = !!d.readonly;
  $('curPath').textContent = currentPath;
  $('roTag').style.display = isReadOnly ? '' : 'none';
  $('btnSave').disabled = isReadOnly;
  $('editor').value = d.source;
  updateGutter();
  renderTree();
  compileNow();
}

async function saveCurrent() {
  if (isReadOnly || !currentPath || currentPath.startsWith('inline:')) return;
  const r = await fetch('/api/save', {
    method: 'POST', headers: {'Content-Type':'application/json'},
    body: JSON.stringify({ path: currentPath, source: $('editor').value })
  });
  const d = await r.json();
  if (d.ok) {
    $('statusBadge').textContent = 'Saved!';
    $('statusBadge').className = 'badge ok';
    loadTree();
  } else {
    alert(d.error || 'Save failed');
  }
}

function scheduleCompile() {
  clearTimeout(compileTimer);
  compileTimer = setTimeout(compileNow, 120);
}

async function compileNow() {
  const src = $('editor').value;
  const r = await fetch('/api/compile', {
    method: 'POST', headers: {'Content-Type':'application/json'},
    body: JSON.stringify({ source: src })
  });
  const d = await r.json();
  if (!d.ok) {
    $('statusBadge').textContent = `ERR L${d.line}:${d.col}`;
    $('statusBadge').className = 'badge err';
    $('errBanner').style.display = 'block';
    $('errBanner').textContent = `Line ${d.line}, Col ${d.col}: ${d.error}`;
    return;
  }
  lastCompiled = d;
  rawCpp = d.cpp;
  $('errBanner').style.display = 'none';
  $('statusBadge').textContent = `OK · ${d.audit.instrs} insts · ${d.audit.regs} regs · ${d.audit.branches} br`;
  $('statusBadge').className = 'badge ok';
  $('cppOut').innerHTML = highlightCpp(d.cpp);
  $('irOut').textContent = d.ir;

  $('auditCards').innerHTML = `
    <div class="card"><div class="k">Instructions</div><div class="v">${d.audit.instrs}</div></div>
    <div class="card"><div class="k">Registers</div><div class="v">${d.audit.regs}</div></div>
    <div class="card"><div class="k">Branches</div><div class="v ${d.audit.branches===0?'ok':'warn'}">${d.audit.branches}</div></div>
    <div class="card"><div class="k">HW IDivs</div><div class="v ${d.audit.idivs===0?'ok':'warn'}">${d.audit.idivs}</div></div>
    <div class="card"><div class="k">Return Arity</div><div class="v">${d.ret_count} × ${d.ret_type}</div></div>
    <div class="card"><div class="k">AVX2 SIMD</div><div class="v ${d.audit.simd_ok?'ok':'warn'}">${d.audit.simd_ok?'READY':'BRANCHED'}</div></div>
  `;
  const ps = d.params.map(p => `${p.name}: ${p.type}`).join(', ');
  $('sigBox').textContent = `fn ${d.fn_name}(${ps}) -> ${d.ret_count>1 ? '('+Array(d.ret_count).fill(d.ret_type).join(', ')+')' : d.ret_type}`;

  rebuildParamInputs(d.params);
  if ($('tab-eval').classList.contains('active')) runEval();
}

function rebuildParamInputs(params) {
  const prevVals = {};
  $('paramInputs').querySelectorAll('input').forEach(inp => { prevVals[inp.dataset.name] = inp.value; });
  const prevPlot = $('plotParam').value;
  let html = '', opts = '<option value="-1">(none)</option>';
  params.forEach((p, idx) => {
    const isRec = (p.type === 'in_rec' || p.type === 'out_rec');
    const val = prevVals[p.name] ?? (p.type === 'f64' ? '0.5' : '1');
    html += `<div class="param-box"><label>${escHtml(p.name)} : ${p.type}</label>` +
            `<input data-idx="${idx}" data-name="${escHtml(p.name)}" value="${escHtml(val)}" ${isRec?'disabled':''}></div>`;
    if (!isRec) opts += `<option value="${idx}">${escHtml(p.name)}</option>`;
  });
  $('paramInputs').innerHTML = html;
  $('plotParam').innerHTML = opts;
  if (prevPlot && [...$('plotParam').options].some(o => o.value === prevPlot)) $('plotParam').value = prevPlot;
  else if ($('plotParam').options.length > 1) $('plotParam').selectedIndex = 1;
  $('paramInputs').querySelectorAll('input').forEach(inp => inp.addEventListener('input', runEval));
}

$('plotParam').onchange = runEval;
$('plotMin').oninput = runEval;
$('plotMax').oninput = runEval;
$('wantTrace').onchange = runEval;

async function runEval() {
  if (!lastCompiled) return;
  const args = [];
  $('paramInputs').querySelectorAll('input').forEach(inp => args.push(parseFloat(inp.value) || 0));
  const r = await fetch('/api/eval', {
    method: 'POST', headers: {'Content-Type':'application/json'},
    body: JSON.stringify({
      source: $('editor').value,
      args,
      trace: $('wantTrace').checked,
      plot_param: parseInt($('plotParam').value, 10),
      plot_min: parseFloat($('plotMin').value) || 0,
      plot_max: parseFloat($('plotMax').value) || 1
    })
  });
  const d = await r.json();
  if (!d.ok) { $('evalResult').textContent = 'Eval error: ' + d.error; return; }
  const formatted = d.values.map(v => typeof v === 'number' ? Number(v.toPrecision(8)) : v).join(', ');
  $('evalResult').textContent = `=> (${formatted})${d.aborted ? '  [STEP LIMIT]' : ''}`;
  if (d.trace !== undefined) {
    $('traceOut').style.display = 'block';
    $('traceOut').textContent = d.trace;
  } else {
    $('traceOut').style.display = 'none';
  }
  drawPlot(d.plot || []);
}

function drawPlot(pts) {
  const c = $('plotCanvas'), ctx = c.getContext('2d');
  ctx.clearRect(0, 0, c.width, c.height);
  if (!pts.length) return;
  let mn = Math.min(...pts), mx = Math.max(...pts);
  if (Math.abs(mx - mn) < 1e-9) { mn -= 1; mx += 1; }
  const pad = 16;
  ctx.strokeStyle = '#1f2937'; ctx.lineWidth = 1;
  ctx.beginPath(); ctx.moveTo(0, c.height/2); ctx.lineTo(c.width, c.height/2); ctx.stroke();

  ctx.strokeStyle = '#38bdf8'; ctx.lineWidth = 2.2;
  ctx.beginPath();
  pts.forEach((y, i) => {
    const x = pad + (c.width - 2*pad) * (i / (pts.length - 1));
    const py = c.height - pad - (c.height - 2*pad) * ((y - mn) / (mx - mn));
    if (i === 0) ctx.moveTo(x, py); else ctx.lineTo(x, py);
  });
  ctx.stroke();

  ctx.fillStyle = '#94a3b8'; ctx.font = '11px ui-monospace,monospace';
  ctx.fillText('max ' + mx.toPrecision(5), 8, 13);
  ctx.fillText('min ' + mn.toPrecision(5), 8, c.height - 5);
}

loadTree();
</script>
</body>
</html>
)L01Q_STUDIO_HTML";

} // namespace l01q_studio
