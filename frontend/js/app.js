// FreqScout review app. No framework, no build step: one module, hash routing,
// data loaded once from data/*.json (made by build_data.py).

const $ = (sel, root = document) => root.querySelector(sel);
const STEP = 25;
const WEIGHTS = { neural: 0.2, cv: 0.7, prior: 0.1, vlm: 0 }; // Exp 10 fusion, VLM zeroed in Exp 9

const state = {
  cases: [],
  byId: new Map(),
  results: null,
  filter: load('fs-filter', 'all'),
  view: load('fs-view', 'full'),
  caseId: null,
  slice: 0,
};

function load(k, d) { try { return localStorage.getItem(k) || d; } catch { return d; } }
function save(k, v) { try { localStorage.setItem(k, v); } catch { /* private mode */ } }

// ---------- tiny DOM helper ----------
const SVGNS = 'http://www.w3.org/2000/svg';
const SVG_TAGS = new Set(['svg', 'path', 'circle', 'rect', 'line', 'g', 'text', 'title']);
function h(tag, attrs, ...kids) {
  const el = SVG_TAGS.has(tag) ? document.createElementNS(SVGNS, tag) : document.createElement(tag);
  if (attrs) for (const [k, v] of Object.entries(attrs)) {
    if (v == null || v === false) continue;
    if (k === 'class') el.setAttribute('class', v);
    else if (k === 'style' && typeof v === 'object') Object.assign(el.style, v);
    else if (k.startsWith('on')) el.addEventListener(k.slice(2), v);
    else if (k === 'text') el.textContent = v;
    else el.setAttribute(k, v === true ? '' : v);
  }
  for (const kid of kids.flat(Infinity)) if (kid != null && kid !== false) el.append(kid.nodeType ? kid : String(kid));
  return el;
}

// ---------- formatting ----------
const fmtHz = (hz) => (hz === 0 ? '0' : (hz > 0 ? '+' : '−') + Math.abs(hz));
const pct = (x, d = 1) => (x == null ? '–' : (x * 100).toFixed(d));
const num = (x, d = 2) => (x == null ? '–' : Number(x).toFixed(d));
const cap = (s) => (s ? s.charAt(0).toUpperCase() + s.slice(1) : '');
const VERDICT_WORD = { optimal: 'Optimal', acceptable: 'Acceptable', suboptimal: 'Suboptimal', reject: 'Reject' };
const OUTCOME = {
  exact: { word: 'Exact', glyph: 'optimal' },
  within: { word: '±25 Hz', glyph: 'acceptable' },
  miss: { word: 'Miss', glyph: 'reject' },
};

// ---------- design-system components (vanilla ports of window.FreqScout) ----------
function glyph(verdict, size = 10) {
  let shape;
  if (verdict === 'optimal') shape = h('path', { d: 'M5 0.6 9.4 5 5 9.4 0.6 5Z' });
  else if (verdict === 'acceptable') shape = h('circle', { cx: 5, cy: 5, r: 4 });
  else if (verdict === 'suboptimal') shape = h('path', { d: 'M5 0.8 9.5 9H0.5Z' });
  else shape = h('path', { d: 'M1.5 1.5 8.5 8.5M8.5 1.5 1.5 8.5', fill: 'none', stroke: 'currentColor', 'stroke-width': 2.2, 'stroke-linecap': 'square' });
  return h('svg', { class: 'fs-glyph', width: size, height: size, viewBox: '0 0 10 10', 'aria-hidden': 'true', fill: 'currentColor' }, shape);
}
function verdictTag(v, text) {
  return h('span', { class: `fs-tag fs-tag--${v}` }, glyph(v), h('span', null, text || VERDICT_WORD[v]));
}
function readout({ label, value, unit, note, lg, tone }) {
  return h('div', { class: `fs-readout${lg ? ' fs-readout--lg' : ''}${tone ? ' fs-tone--' + tone : ''}` },
    h('div', { class: 'fs-readout__label' }, label),
    h('div', { class: 'fs-readout__value' }, h('span', null, value), unit ? h('span', { class: 'fs-readout__unit' }, unit) : null),
    note ? h('div', { class: 'fs-readout__note' }, note) : null);
}
function confidence(value, level, note) {
  const lv = level === 'medium' ? 'moderate' : level || (value < 0.4 ? 'low' : value < 0.7 ? 'moderate' : 'high');
  const n = lv === 'low' ? 1 : lv === 'moderate' ? 2 : 3;
  return h('div', { class: `fs-conf fs-conf--${lv}` },
    h('div', { class: 'fs-readout__label' }, 'Confidence'),
    h('div', { class: 'fs-conf__row' },
      h('span', { class: 'fs-conf__segs', 'aria-hidden': 'true' }, [0, 1, 2].map((i) => h('i', { class: i < n ? 'on' : '' }))),
      h('span', { class: 'fs-conf__word' }, cap(lv)),
      h('span', { class: 'fs-conf__num' }, num(value))),
    note ? h('div', { class: 'fs-readout__note' }, cap(note)) : null);
}
function outcomeLabel(o) {
  if (!o) return null;
  return h('span', { class: `outcome outcome--${o}` }, glyph(OUTCOME[o].glyph), OUTCOME[o].word);
}

// ---------- tooltip ----------
const tip = () => $('#tip');
function showTip(e, html) {
  const t = tip();
  t.replaceChildren(...html);
  t.hidden = false;
  const r = (e.currentTarget || e.target).getBoundingClientRect();
  const x = e.clientX ?? r.left + r.width / 2;
  const y = e.clientY ?? r.top;
  const w = t.offsetWidth, hgt = t.offsetHeight;
  t.style.left = Math.max(8, Math.min(window.innerWidth - w - 8, x + 12)) + 'px';
  t.style.top = Math.max(8, y - hgt - 12) + 'px';
}
const hideTip = () => { tip().hidden = true; };

// ---------- rail ----------
function filteredCases() {
  const f = state.filter;
  return state.cases.filter((c) => f === 'all' || (f === 'miss' && c.outcome === 'miss') || (f === 'low' && c.rec.label === 'low'));
}
function renderRail() {
  const rail = $('#rail');
  const list = filteredCases();
  const counts = {
    all: state.cases.length,
    miss: state.cases.filter((c) => c.outcome === 'miss').length,
    low: state.cases.filter((c) => c.rec.label === 'low').length,
  };
  const seg = h('div', { class: 'seg', role: 'group', 'aria-label': 'Filter cases' },
    [['all', 'All'], ['miss', 'Misses'], ['low', 'Low']].map(([k, w]) =>
      h('button', { type: 'button', 'aria-pressed': String(state.filter === k), title: k === 'low' ? 'Low confidence' : null, onclick: () => { state.filter = k; save('fs-filter', k); renderRail(); } }, `${w} ${counts[k]}`)));
  const select = h('label', { class: 'rail__select' },
    h('span', { class: 'fs-sr' }, 'Case'),
    h('select', { onchange: (e) => { location.hash = '#/case/' + e.target.value; } },
      list.map((c) => h('option', { value: c.id, selected: c.id === state.caseId }, `${c.id} · ${fmtHz(c.rec.hz)} Hz${c.outcome ? ' · ' + OUTCOME[c.outcome].word : ''}`))));
  const ul = list.length
    ? h('ul', { class: 'rail__list' }, list.map((c) => h('li', null,
      h('a', { href: '#/case/' + c.id, 'aria-current': c.id === state.caseId ? 'page' : null },
        h('span', { class: 'rail__id' }, c.id.replace('Patient-', '')),
        h('span', { class: 'rail__hz' }, fmtHz(c.rec.hz)),
        c.outcome ? h('span', { class: `outcome outcome--${c.outcome}`, title: OUTCOME[c.outcome].word }, glyph(OUTCOME[c.outcome].glyph), h('span', { class: 'fs-sr' }, OUTCOME[c.outcome].word)) : h('span')))))
    : h('p', { class: 'rail__empty' }, 'No cases match this filter.');
  rail.replaceChildren(h('div', { class: 'rail__inner' }, h('div', { class: 'rail__head' }, seg, select), ul));
}

// ---------- case view ----------
function sweep(c) {
  const pass = new Set(c.passband.acceptable);
  const cols = c.slices.map((s, i) => {
    const sel = state.slice === i;
    const body = [
      h('span', { class: 'fs-sweep__marks' },
        c.passband.peak === i ? h('span', { class: 'fs-sweep__peak' }, 'peak') : null,
        c.gt && c.gt.slice === i ? h('span', { class: 'fs-sweep__truth' }) : null),
      h('span', { class: 'fs-sweep__track' }, h('span', { class: 'fs-sweep__bar', style: { height: Math.max(2, (s.score || 0) * 100) + '%' } })),
      h('span', { class: `fs-sweep__verdict fs-c--${s.verdict}` }, glyph(s.verdict, 9)),
      h('span', { class: 'fs-sweep__tick' }, fmtHz(s.hz)),
    ];
    const label = `Slice ${i}, ${fmtHz(s.hz)} Hz, score ${num(s.score)}, ${s.verdict}${i === c.rec.i ? ', agent pick' : ''}${c.gt && c.gt.slice === i ? ', radiographer choice' : ''}`;
    return h('button', {
      type: 'button', class: `fs-sweep__col${pass.has(i) ? ' is-pass' : ''}${sel ? ' is-selected' : ''}${i % 2 ? ' is-odd' : ''}`,
      'aria-pressed': String(sel), 'aria-label': label, 'data-i': i,
      onclick: () => selectSlice(i),
      onmousemove: (e) => showTip(e, [h('b', null, `${fmtHz(s.hz)} Hz`), ` · slice ${i}`, h('br'), `Score ${num(s.score)} · ${VERDICT_WORD[s.verdict]}`, h('br'), `Banded fraction ${pct(s.bfm)}%`]),
      onmouseleave: hideTip,
    }, body);
  });
  return h('figure', { class: 'fs-sweep' },
    h('figcaption', { class: 'fs-sweep__cap' },
      h('span', { class: 'fs-sweep__title' }, 'Composite score by frequency offset'),
      h('span', { class: 'fs-sweep__key' },
        h('span', null, h('i', { class: 'fs-key-pass' }), 'Acceptable set'),
        c.gt ? h('span', null, h('i', { class: 'fs-key-truth' }), 'Radiographer') : null)),
    h('div', { class: 'fs-sweep__plot', role: 'group', 'aria-label': 'Frequency offsets' }, cols));
}

function sprite(c) {
  const src = state.view === 'myo' ? c.images.myo || c.images.full : c.images.full;
  return src ? `url("${src}")` : 'none';
}
const spritePos = (i) => `${(i / 12) * 100}% 0`;

function viewer(c) {
  const s = c.slices[state.slice];
  const b = s.band;
  const flags = [];
  if (b.present) flags.push(`Band: ${b.severity || 'present'}${b.location && b.location !== 'none' ? ', ' + b.location : ''}`);
  if (b.myo) flags.push('Crosses myocardium');
  if (b.pool) flags.push('Crosses LV pool');
  if (s.vlm) flags.push(`VLM: ${s.vlm}`);
  const isPick = state.slice === c.rec.i;
  return h('div', { class: 'viewer' },
    h('div', null,
      h('div', {
        class: 'viewer__img', role: 'img',
        'aria-label': `Short-axis bSSFP scout, slice ${state.slice}, ${fmtHz(s.hz)} Hz${state.view === 'myo' ? ', myocardium zoom' : ''}, with LV segmentation contour`,
        style: { backgroundImage: sprite(c), backgroundPosition: spritePos(state.slice) },
      },
        h('span', { class: 'ov ov--tl' }, `#${state.slice}`),
        h('span', { class: 'ov ov--tr' }, state.view === 'myo' ? 'MYO ZOOM' : 'SAX'),
        h('span', { class: 'ov ov--br' }, `${fmtHz(s.hz)} Hz`)),
      h('div', { class: 'viewer__ctl' },
        h('button', { type: 'button', class: 'fs-btn fs-btn--secondary fs-btn--sm', 'aria-label': 'Previous offset', disabled: state.slice === 0, onclick: () => selectSlice(state.slice - 1) }, '←'),
        h('button', { type: 'button', class: 'fs-btn fs-btn--secondary fs-btn--sm', 'aria-label': 'Next offset', disabled: state.slice === 12, onclick: () => selectSlice(state.slice + 1) }, '→'),
        h('kbd', null, '← →'),
        h('span', { class: 'spacer' }),
        h('div', { class: 'seg', role: 'group', 'aria-label': 'Image view' },
          [['full', 'Full'], ['myo', 'Myocardium']].map(([k, w]) => h('button', {
            type: 'button', 'aria-pressed': String(state.view === k),
            onclick: () => { state.view = k; save('fs-view', k); renderCaseParts(); },
          }, w))))),
    h('div', { class: 'viewer__data' },
      h('div', { class: 'flags' }, verdictTag(s.verdict), isPick ? h('span', { class: 'flag' }, 'Agent pick') : null, c.gt && c.gt.slice === state.slice ? h('span', { class: 'flag' }, 'Radiographer choice') : null),
      h('div', { class: 'viewer__grid' },
        readout({ label: 'Offset', value: fmtHz(s.hz), unit: 'Hz', lg: true, tone: isPick ? 'scout' : null, note: `Slice ${state.slice} of 0–12` }),
        readout({ label: 'Composite', value: num(s.score), lg: true, note: 'Exp 10 fused score' }),
        readout({ label: 'Banded fraction', value: pct(s.bfm), unit: '%', tone: s.bfm > 0.25 ? 'reject' : null, note: 'Inside LV myocardium, threshold 25%' }),
        readout({ label: 'Homogeneity', value: num(s.homogeneity), note: '1 − CoV, myocardium' }),
        readout({ label: 'CNR', value: num(s.cnr, 1), note: 'Blood pool vs. myocardium' }),
        readout({ label: 'Banding burden', value: pct(s.burden, 0), unit: '%', note: `Neural score ${num(s.neural, 3)}` })),
      flags.length ? h('div', { class: 'flags' }, flags.map((f) => h('span', { class: 'flag' }, f))) : null,
      s.reason ? h('p', { class: 'reason' }, s.reason) : null));
}

function thumbs(c) {
  return h('div', { class: 'thumbs', role: 'group', 'aria-label': 'All 13 offsets' },
    c.slices.map((s, i) => h('button', {
      type: 'button', class: 'thumb', 'aria-pressed': String(state.slice === i),
      'aria-label': `Slice ${i}, ${fmtHz(s.hz)} Hz, ${s.verdict}`,
      style: { backgroundImage: sprite(c), backgroundPosition: spritePos(i), color: `var(--${s.verdict})` },
      onclick: () => selectSlice(i),
    }, glyph(s.verdict, 9))));
}

function evidence(c) {
  const e = c.evidence;
  const rows = [
    { name: 'Myocardial CV', detail: 'Lowest banded fraction in LV mask', i: e.cv, w: WEIGHTS.cv },
    { name: 'Neural ranker', detail: 'DINOv2-L stack transformer', i: e.neural, w: WEIGHTS.neural },
    { name: 'Centre prior', detail: 'Gaussian, σ = 100 Hz', i: 6, w: WEIGHTS.prior },
    { name: 'VLM', detail: 'Qwen2-VL, advisory only', i: e.vlm, w: WEIGHTS.vlm, muted: true },
  ].filter((r) => r.i != null);
  return h('div', { class: 'fs-evidence' },
    h('table', { class: 'fs-table' },
      h('thead', null, h('tr', null, h('th', { scope: 'col' }, 'Source'), h('th', { scope: 'col', class: 'num' }, 'Top pick'), h('th', { scope: 'col' }, 'vs. final'))),
      h('tbody', null, rows.map((r) => {
        const agrees = r.i === c.rec.i;
        return h('tr', { class: r.muted ? 'is-muted' : '' },
          h('th', { scope: 'row' }, r.name, h('span', { class: 'fs-sub' }, `${r.detail} · weight ${num(r.w)}`)),
          h('td', { class: 'num' }, `${fmtHz(c.slices[r.i].hz)} Hz`, h('span', { class: 'fs-sub' }, `slice ${r.i}`)),
          h('td', null, h('span', { class: `fs-agree ${agrees ? 'yes' : 'no'}` }, agrees ? 'Agrees' : 'Differs')));
      }))),
    e.disagreements.length ? h('ul', { class: 'fs-evidence__notes' }, e.disagreements.map((d) => h('li', null, d))) : null);
}

function report(c) {
  return c.report.map((sec) => h('section', { class: 'fs-report' },
    h('header', { class: 'fs-report__head' },
      h('span', { class: 'fs-report__num' }, String(sec.n).padStart(2, '0')),
      h('h3', { class: 'fs-report__title' }, sec.title)),
    h('div', { class: 'fs-report__body' }, (() => {
      const out = []; let ul = null;
      for (const line of sec.lines) {
        if (line.startsWith('• ')) { if (!ul) { ul = h('ul'); out.push(ul); } ul.append(h('li', null, line.slice(2))); }
        else { ul = null; out.push(h('p', null, line)); }
      }
      return out;
    })())));
}

function renderCase() {
  const c = state.byId.get(state.caseId);
  const main = $('#main');
  if (!c) { main.replaceChildren(h('p', { class: 'loading' }, 'Case not found.')); return; }
  const gtNote = c.gt
    ? readout({ label: 'Radiographer', value: fmtHz(c.gt.hz), unit: 'Hz', note: `Slice ${c.gt.slice} · error ${c.errorHz} Hz` })
    : readout({ label: 'Radiographer', value: '–', note: 'No ground truth' });
  main.replaceChildren(h('article', { class: 'case' },
    h('header', { class: 'case__head' },
      h('div', { class: 'case__title' },
        h('h1', null, c.id),
        outcomeLabel(c.outcome),
        h('span', { class: 'case__meta' }, `13-slice SAX bSSFP scout · Exp 11 agent · evidence ${c.evidence.agreement}`)),
      h('div', { class: 'decision' },
        h('div', { class: 'decision__pick' },
          h('span', { class: 'eyebrow' }, 'Agent recommends'),
          h('span', { class: 'big' }, 'Select ', h('span', null, `${fmtHz(c.rec.hz)} Hz`)),
          h('span', { class: 'note' }, `Slice ${c.rec.i} · ${c.rec.reason ? c.rec.reason.split(':')[0] : ''}`)),
        confidence(c.rec.confidence, c.rec.label, c.rec.basis),
        gtNote)),
    h('div', { class: 'case__primary' },
      h('section', { class: 'panel sweep-panel', 'aria-label': 'Offset sweep', id: 'p-sweep' }),
      h('section', { class: 'panel viewer-panel', 'aria-labelledby': 'h-viewer' },
        h('div', { class: 'panel__head' }, h('h2', { id: 'h-viewer' }, 'Slice inspector'), h('span', { class: 'note' }, 'Contour: LVSA U-Net myocardium mask')),
        h('div', { id: 'p-viewer' }), h('div', { id: 'p-thumbs' }))),
    h('div', { class: 'case__side' },
      h('section', { class: 'panel', 'aria-labelledby': 'h-ev' },
        h('div', { class: 'panel__head' }, h('h2', { id: 'h-ev' }, 'Evidence'), h('span', { class: 'note' }, `Final pick #${c.rec.i}`)),
        evidence(c)),
      h('section', { class: 'panel', 'aria-labelledby': 'h-rep' },
        h('div', { class: 'report-head' }, h('h2', { id: 'h-rep', class: 'panel__head', style: { margin: 0 } }, 'Clinical report'),
          h('button', { type: 'button', class: 'fs-btn fs-btn--quiet fs-btn--sm no-print', onclick: () => window.print() }, 'Print')),
        report(c)),
      c.repairs.length ? h('section', { class: 'panel no-print' },
        h('details', { class: 'audit' },
          h('summary', null, `Narrative audit: ${c.repairs.length} repaired claim${c.repairs.length > 1 ? 's' : ''}`),
          h('ul', null, c.repairs.map((r) => h('li', null, r))))) : null)));
  renderCaseParts();
}

function renderCaseParts() {
  const c = state.byId.get(state.caseId);
  if (!c) return;
  $('#p-sweep')?.replaceChildren(sweep(c));
  $('#p-viewer')?.replaceChildren(viewer(c));
  $('#p-thumbs')?.replaceChildren(thumbs(c));
}

function selectSlice(i) {
  if (i < 0 || i > 12 || i === state.slice) return;
  const hadFocus = document.activeElement?.closest('.fs-sweep__plot, .thumbs');
  state.slice = i;
  hideTip();
  renderCaseParts();
  if (hadFocus) {
    const sel = hadFocus.classList.contains('thumbs') ? `.thumbs .thumb:nth-child(${i + 1})` : `.fs-sweep__col[data-i="${i}"]`;
    $(sel)?.focus();
  }
}

// ---------- results view ----------
function errorPlot(cases, width) {
  const rows = [...cases].filter((c) => c.gtHz != null)
    .map((c) => ({ ...c, signed: c.predHz - c.gtHz }))
    .sort((a, b) => a.signed - b.signed || a.id.localeCompare(b.id));
  const W = Math.max(300, Math.min(880, width || 720)), rowH = 22, top = 24, left = W < 480 ? 52 : 96, right = 16;
  const H = top + rows.length * rowH + 8;
  const x = (hz) => left + ((hz + 150) / 300) * (W - left - right);
  const ticks = [-150, -100, -50, 0, 50, 100, 150];
  const svg = h('svg', { class: 'errplot', width: W, height: H, viewBox: `0 0 ${W} ${H}`, role: 'img', 'aria-label': 'Signed error of the agent pick versus the radiographer choice, per case. Table below.' },
    h('rect', { class: 'tol', x: x(-STEP), y: top - 6, width: x(STEP) - x(-STEP), height: H - top }),
    ticks.map((t) => h('g', null,
      h('line', { class: t === 0 ? 'zero' : 'grid', x1: x(t), x2: x(t), y1: top - 6, y2: H - 2 }),
      h('text', { x: x(t), y: 12, 'text-anchor': 'middle' }, fmtHz(t)))),
    rows.map((r, k) => {
      const cy = top + k * rowH + rowH / 2;
      const dot = h('g', { class: `dot-${r.outcome}`, transform: `translate(${x(r.signed) - 6} ${cy - 6}) scale(1.2)` }, glyph(OUTCOME[r.outcome].glyph).firstChild.cloneNode(true));
      dot.setAttribute('fill', 'currentColor');
      const g = h('g', {
        class: 'row', tabindex: '0', role: 'link', 'aria-label': `${r.id}: agent ${fmtHz(r.predHz)} Hz, radiographer ${fmtHz(r.gtHz)} Hz, error ${fmtHz(r.signed)} Hz`,
        onclick: () => { location.hash = '#/case/' + r.id; },
        onkeydown: (e) => { if (e.key === 'Enter') location.hash = '#/case/' + r.id; },
        onmousemove: (e) => showTip(e, [h('strong', null, r.id), h('br'), 'Agent ', h('b', null, fmtHz(r.predHz) + ' Hz'), ' · radiographer ', h('b', null, fmtHz(r.gtHz) + ' Hz'), h('br'), `Error ${fmtHz(r.signed)} Hz · confidence ${num(r.confidence)}`]),
        onmouseleave: hideTip,
      },
        h('rect', { class: 'hit', x: 0, y: cy - rowH / 2, width: W, height: rowH }),
        h('text', { class: 'lbl', x: left - 12, y: cy + 4, 'text-anchor': 'end' }, r.id.replace('Patient-', '')),
        r.signed !== 0 ? h('line', { class: 'stem', x1: x(0), x2: x(r.signed), y1: cy, y2: cy }) : null,
        dot);
      return g;
    }));
  return svg;
}

function renderResults() {
  const R = state.results;
  const s = R.exp11.summary;
  const rows = R.experiments;
  const main = $('#main');
  const table = h('div', { class: 'fs-results' },
    h('table', { class: 'fs-table fs-table--results' },
      h('caption', null, 'Leave-one-out, n = 26 unless stated'),
      h('thead', null, h('tr', null, ['Exp', 'Method', 'Top-1', '±25 Hz', 'MAE'].map((t, i) => h('th', { scope: 'col', class: i > 1 ? 'num' : null }, t)))),
      h('tbody', null, rows.map((r) => h('tr', { class: r.best ? 'is-best' : '' },
        h('td', { 'data-k': 'Exp', class: 'fs-results__id' }, r.id),
        h('th', { scope: 'row', 'data-k': 'Method' }, r.name, r.best ? h('span', { class: 'fs-best' }, 'Lowest MAE') : null, r.detail ? h('span', { class: 'fs-sub' }, r.detail) : null),
        h('td', { class: 'num', 'data-k': 'Top-1' }, r.top1 ?? '–'),
        h('td', { class: 'num', 'data-k': '±25 Hz' }, r.clinical ?? '–'),
        h('td', { class: 'num', 'data-k': 'MAE' }, r.mae ?? '–'))))));

  const perCase = h('div', { class: 'tablewrap' },
    h('table', { class: 'fs-table' },
      h('thead', null, h('tr', null, ['Case', 'Agent', 'Radiographer', 'Error', 'Confidence', 'Outcome'].map((t, i) => h('th', { scope: 'col', class: i && i < 5 ? 'num' : null }, t)))),
      h('tbody', null, R.exp11.cases.map((c) => h('tr', null,
        h('th', { scope: 'row' }, h('a', { href: '#/case/' + c.id }, c.id)),
        h('td', { class: 'num' }, fmtHz(c.predHz) + ' Hz'),
        h('td', { class: 'num' }, c.gtHz == null ? '–' : fmtHz(c.gtHz) + ' Hz'),
        h('td', { class: 'num' }, c.errorHz == null ? '–' : c.errorHz + ' Hz'),
        h('td', { class: 'num' }, num(c.confidence)),
        h('td', null, outcomeLabel(c.outcome)))))));

  main.replaceChildren(h('article', { class: 'results' },
    h('header', { class: 'results__head' },
      h('span', { class: 'eyebrow' }, 'Evaluation'),
      h('h1', null, 'How each method picks the offset'),
      h('p', null, 'Top-1 is the radiographer’s exact offset. ±25 Hz counts a pick one scout step away as clinically acceptable. MAE is the mean distance from the radiographer’s choice.')),
    h('section', { class: 'panel', 'aria-label': 'Experiment comparison' }, table,
      h('p', { class: 'note', style: { marginTop: '12px' } }, 'Exp 1–11 as reported in EXPERIMENTS_SUMMARY_TABLE.md. Exp 17 and 18 computed from their per-case LOOCV files. Exp 1 used 5-fold CV and is not comparable. Exp 18 has n = 25.')),
    h('section', { class: 'panel', 'aria-labelledby': 'h-pc' },
      h('div', { class: 'panel__head' }, h('h2', { id: 'h-pc' }, 'Exp 11 saved outputs, per case')),
      h('div', { class: 'kpis' },
        readout({ label: 'Top-1', value: s.top1.toFixed(1), unit: '%', lg: true }),
        readout({ label: '±25 Hz', value: s.within.toFixed(1), unit: '%', lg: true }),
        readout({ label: 'MAE', value: s.mae.toFixed(1), unit: 'Hz', lg: true }),
        readout({ label: 'Cases', value: String(s.n), lg: true })),
      Math.abs(s.top1 - 42.3) > 0.5
        ? h('p', { class: 'warn' }, h('strong', null, 'Differs from the reported Exp 11 row. '), `The outputs in agent_outputs_exp11 score ${s.top1}% Top-1 and ${s.mae} Hz MAE against ground_truth.csv, not 42.3% and 22.1 Hz. They may come from an earlier run.`)
        : null,
      h('div', { class: 'legend', style: { margin: '16px 0 8px' } },
        h('span', { class: 'outcome--exact' }, glyph('optimal'), h('span', { style: { color: 'var(--ink-muted)' } }, 'Exact')),
        h('span', { class: 'outcome--within' }, glyph('acceptable'), h('span', { style: { color: 'var(--ink-muted)' } }, 'Within ±25 Hz (shaded)')),
        h('span', { class: 'outcome--miss' }, glyph('reject'), h('span', { style: { color: 'var(--ink-muted)' } }, 'Miss')),
        h('span', null, 'Signed error = agent − radiographer, Hz')),
      h('div', { id: 'errplot' }),
      h('details', null, h('summary', { class: 'note', style: { cursor: 'pointer', marginTop: '12px' } }, 'Show as table'), perCase))));
  drawErrorPlot();
}
function drawErrorPlot() {
  const box = $('#errplot');
  if (box) box.replaceChildren(errorPlot(state.results.exp11.cases, box.clientWidth));
}
let resizeT = 0, lastW = window.innerWidth;
window.addEventListener('resize', () => {
  if (window.innerWidth === lastW) return;
  lastW = window.innerWidth;
  clearTimeout(resizeT);
  resizeT = setTimeout(drawErrorPlot, 120);
}, { passive: true });

// ---------- routing ----------
function route() {
  hideTip();
  const m = location.hash.match(/^#\/(results|case)(?:\/([\w-]+))?/);
  const view = m && m[1] === 'results' ? 'results' : 'case';
  document.querySelectorAll('[data-nav]').forEach((a) => a.setAttribute('aria-current', a.dataset.nav === view ? 'page' : 'false'));
  const shell = $('.shell');
  if (view === 'results') {
    shell.classList.add('no-rail');
    document.title = 'Results · FreqScout';
    renderResults();
  } else {
    shell.classList.remove('no-rail');
    const id = (m && m[2]) || state.caseId || state.cases[0].id;
    if (id !== state.caseId) { state.caseId = id; state.slice = state.byId.get(id)?.rec.i ?? 0; }
    document.title = `${id} · FreqScout`;
    renderRail();
    renderCase();
    preloadNeighbours(id);
  }
  if (route.done) { window.scrollTo(0, 0); $('#main').focus({ preventScroll: true }); }
  route.done = true;
}

// Warm the cache for the next case's image so stepping through cases is instant.
function preloadNeighbours(id) {
  const list = filteredCases();
  const k = list.findIndex((c) => c.id === id);
  const next = list[k + 1];
  if (next && next.images.full) { const img = new Image(); img.decoding = 'async'; img.src = next.images.full; }
}

// ---------- theme & keys ----------
function syncThemeButton() {
  const t = document.documentElement.dataset.theme;
  $('#theme').textContent = t === 'report' ? 'Reading room theme' : 'Report theme';
}
$('#theme').addEventListener('click', () => {
  const html = document.documentElement;
  html.dataset.theme = html.dataset.theme === 'report' ? 'reading' : 'report';
  save('fs-theme', html.dataset.theme);
  syncThemeButton();
});
document.addEventListener('keydown', (e) => {
  if (e.altKey || e.ctrlKey || e.metaKey || /^(INPUT|SELECT|TEXTAREA)$/.test(e.target.tagName)) return;
  if (!state.caseId || $('.shell').classList.contains('no-rail')) return;
  if (e.key === 'ArrowLeft') { selectSlice(state.slice - 1); e.preventDefault(); }
  else if (e.key === 'ArrowRight') { selectSlice(state.slice + 1); e.preventDefault(); }
});
window.addEventListener('scroll', hideTip, { passive: true });

// ---------- boot ----------
(async function boot() {
  syncThemeButton();
  try {
    const [cases, results] = await Promise.all([
      fetch('data/cases.json').then((r) => r.json()),
      fetch('data/results.json').then((r) => r.json()),
    ]);
    state.cases = cases;
    state.byId = new Map(cases.map((c) => [c.id, c]));
    state.results = results;
  } catch (err) {
    $('#main').replaceChildren(h('p', { class: 'loading' }, 'Could not load data/. Serve this folder over HTTP (see README) after running build_data.py.'));
    return;
  }
  window.addEventListener('hashchange', route);
  route();
})();
