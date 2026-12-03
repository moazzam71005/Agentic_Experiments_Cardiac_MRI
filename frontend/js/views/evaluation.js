// /evaluation: research evaluation (spec 5.9). Real data only; definitions beside every metric;
// computed and reported figures labelled as such.
import { h, mount, announce } from '../lib/dom.js';
import { hz, pct } from '../lib/format.js';
import { getEvaluation } from '../store.js';
import { defined, statusTag } from '../components/ui.js';
import { loadingBlock, errorBlock } from './common.js';

const OUTCOME = { exact: ['supported', 'Exact'], within: ['uncertain', 'Within ±25 Hz'], miss: ['contradictory', 'Miss'] };

export async function render(ctx) {
  const { main, setTop, query, setQuery } = ctx;
  setTop({ crumbs: [{ label: 'Evaluation' }] });
  mount(main, loadingBlock());
  let ev;
  try { ev = await getEvaluation(); } catch (e) { mount(main, errorBlock('Evaluation data could not be loaded.', e, () => render(ctx))); return; }
  if (!ctx.isCurrent()) return;
  const d = ev.definitions;
  const s = {
    outcome: query.get('outcome') || 'all',
    review: query.get('review') === 'exclude' ? 'exclude' : 'include',
    sort: query.get('sort') || 'errorHz', dir: query.get('dir') === 'asc' ? 1 : -1,
  };
  const summaryBox = h('div');
  const chartBox = h('div');
  const tableBox = h('div');

  const filterSel = (label, key, opts) => h('label', { class: 'small', style: { display: 'inline-flex', gap: '6px', alignItems: 'center' } }, label,
    h('select', { onchange: (e) => { s[key] = e.target.value; setQuery({ [key]: e.target.value === opts[0][0] ? null : e.target.value }); draw(); } },
      opts.map(([v, t]) => h('option', { value: v, selected: s[key] === v }, t))));

  mount(main, h('div', { class: 'page' },
    h('div', { class: 'page__head' }, h('div', null, h('h1', null, 'Evaluation'),
      h('p', null, `Real cohort only: ${ev.dataset.n} studies, ${ev.dataset.cohort}. Synthetic and imported studies are never counted. Run: ${ev.run.label} (${ev.run.id}).`))),
    h('div', { class: 'toolbar' },
      filterSel('Studies', 'review', [['include', 'All real studies (n = 26)'], ['exclude', 'Exclude mapping-review study (n = 25)']]),
      filterSel('Outcome', 'outcome', [['all', 'All outcomes'], ['exact', 'Exact'], ['within', 'Within ±25 Hz'], ['miss', 'Miss']])),
    summaryBox,
    h('section', { class: 'panel', 'aria-labelledby': 'err-h' },
      h('div', { class: 'panel__head' }, h('h2', { id: 'err-h' }, 'Recommended vs. reference, per study'), h('span', { class: 'small muted' }, 'Shaded band: ±25 Hz')),
      h('div', { class: 'panel__body' }, chartBox)),
    tableBox,
    h('section', { 'aria-labelledby': 'exp-h', style: { display: 'grid', gap: '8px' } },
      h('h2', { id: 'exp-h', style: { fontSize: '16px' } }, 'Experiment history'),
      h('p', { class: 'small muted' }, 'Rows marked “reported” are copied from the experiment summary table and were not recomputed here. Protocols differ, so rows are not directly comparable.'),
      h('div', { class: 'tablewrap' }, h('table', { class: 't' },
        h('thead', null, h('tr', null, h('th', null, 'Experiment'), h('th', { class: 'hide-sm' }, 'Protocol'), h('th', { class: 'num' }, 'n'), h('th', { class: 'num' }, 'Top-1'), h('th', { class: 'num' }, '±25 Hz'), h('th', { class: 'num' }, 'MAE'), h('th', null, 'Figures'))),
        h('tbody', null, ev.experiments.map((x) => h('tr', null,
          h('th', { scope: 'row' }, x.id, h('span', { class: 'sub' }, x.name)),
          h('td', { class: 'hide-sm' }, x.protocol), h('td', { class: 'num' }, x.n), h('td', { class: 'num' }, pct(x.top1)), h('td', { class: 'num' }, pct(x.within25)),
          h('td', { class: 'num' }, x.maeHz == null ? '—' : `${x.maeHz.toFixed(1)} Hz`),
          h('td', null, h('span', { title: x.source }, x.computed ? statusTag('ok', 'Computed') : statusTag('info', 'Reported'))))))))),
    h('section', { 'aria-labelledby': 'def-h', class: 'panel' },
      h('div', { class: 'panel__head' }, h('h2', { id: 'def-h' }, 'Definitions')),
      h('dl', { class: 'kv panel__body' }, Object.entries({ 'Reference': d.groundTruth, 'Top-1': d.top1, 'Top-3': d.top3, '±25 Hz': d.tolerance, 'MAE': d.mae, 'Second observer': d.manualColumn, 'Solved': d.solved })
        .map(([k, v]) => [h('dt', null, k), h('dd', null, v)])))));

  function cases() {
    return ev.exp11.cases.filter((c) => (s.review === 'include' || c.mappingStatus === 'ok') && (s.outcome === 'all' || c.outcome === s.outcome));
  }

  const cal = ev.exp11.adreSummary.confidence_calibration;
  function draw() {
    const sum = s.review === 'include' ? ev.exp11.summary : ev.exp11.summaryExcludingReview;
    mount(summaryBox, h('div', { class: 'metrics' },
      m(pct(sum.top1), defined('Top-1', d.top1)), m(pct(sum.top3), defined('Top-3', d.top3)),
      m(pct(sum.within25), defined('Within ±25 Hz', d.tolerance)), m(`${sum.maeHz.toFixed(1)} Hz`, defined('MAE', d.mae)),
      m(String(sum.n), 'Studies')),
      h('p', { class: 'small muted', style: { marginTop: '8px' } }, `Computed from saved per-study outputs. The margin score is not a probability: its mean is ${cal.correct.toFixed(3)} on correct picks and ${cal.wrong.toFixed(3)} on wrong ones, so it does not separate them.`));
    drawChart();
    drawTable();
  }
  const m = (v, label) => h('div', { class: 'metric' }, h('span', { class: 'metric__d' }, label), h('span', { class: 'metric__v' }, v));

  // Dot plot: one row per study, reference and recommendation on a shared Hz axis.
  function drawChart() {
    const list = cases().slice().sort((a, b) => b.errorHz - a.errorHz || a.id.localeCompare(b.id));
    if (!list.length) { mount(chartBox, h('p', { class: 'muted small' }, 'No studies match the filters.')); return; }
    const W = 720, rowH = 22, padL = 104, padR = 16, padT = 26, H = padT + list.length * rowH + 8;
    const lo = -150, hi = 150;
    const x = (v) => padL + ((v - lo) / (hi - lo)) * (W - padL - padR);
    const ticks = [-150, -100, -50, 0, 50, 100, 150];
    const svg = h('svg', { class: 'chart', viewBox: `0 0 ${W} ${H}`, role: 'img', 'aria-label': `Per-study recommended and reference offsets for ${list.length} studies. A table with the same data follows.` },
      ticks.map((t) => [h('line', { class: 'grid', x1: x(t), x2: x(t), y1: padT - 6, y2: H - 4 }), h('text', { x: x(t), y: 14, 'text-anchor': 'middle' }, hz(t, { unit: false }))]),
      list.map((c, i) => {
        const y = padT + i * rowH + rowH / 2;
        const [, label] = OUTCOME[c.outcome];
        const col = { exact: 'm-exact', within: 'm-within', miss: 'm-miss' }[c.outcome];
        const g = h('g', { class: 'row', tabindex: '0', role: 'link', 'aria-label': `${c.id}: recommended ${hz(c.predHz)}, reference ${hz(c.refHz)}, ${label}`,
          onclick: () => ctx.go(`/studies/${c.id}/analyze`), onkeydown: (e) => { if (e.key === 'Enter') ctx.go(`/studies/${c.id}/analyze`); } },
        h('rect', { class: 'hit', x: 0, y: y - rowH / 2, width: W, height: rowH }),
        h('rect', { class: 'tol', x: x(c.refHz - 25), y: y - 7, width: x(c.refHz + 25) - x(c.refHz - 25), height: 14 }),
        h('text', { class: 'lbl', x: padL - 10, y: y + 4, 'text-anchor': 'end' }, c.id.replace('Patient-', '')),
        h('line', { class: 'stem', x1: x(c.refHz), x2: x(c.predHz), y1: y, y2: y }),
        h('line', { x1: x(c.refHz), x2: x(c.refHz), y1: y - 7, y2: y + 7, stroke: 'currentColor', 'stroke-width': 2, style: { color: 'var(--text)' } }),
        h('circle', { class: col, cx: x(c.predHz), cy: y, r: 5, fill: 'currentColor' }),
        c.mappingStatus !== 'ok' ? h('text', { x: W - padR, y: y + 4, 'text-anchor': 'end' }, 'mapping?') : null);
        return g;
      }));
    mount(chartBox, svg, h('div', { class: 'small muted', style: { display: 'flex', gap: '16px', flexWrap: 'wrap', marginTop: '8px' } },
      h('span', null, '| Reference'), h('span', { style: { color: 'var(--selected)' } }, '● Exact'), h('span', { style: { color: 'var(--action)' } }, '● Within ±25 Hz'), h('span', { style: { color: 'var(--error)' } }, '● Miss'),
      h('span', null, 'Rows open the study.')));
  }

  function drawTable() {
    const COLS = [['id', 'Study'], ['predHz', 'Recommended', 1], ['refHz', 'Reference', 1], ['errorHz', 'Error', 1], ['refRank', 'Reference rank', 1], ['outcome', 'Outcome'], ['marginScore', 'Margin score', 1]];
    const list = cases().slice().sort((a, b) => {
      const p = a[s.sort], q = b[s.sort];
      return (typeof p === 'number' ? p - q : String(p).localeCompare(String(q), undefined, { numeric: true })) * s.dir || a.id.localeCompare(b.id);
    });
    mount(tableBox, h('div', { class: 'tablewrap' }, h('table', { class: 't' },
      h('caption', null, `Per-study results (${list.length})`),
      h('thead', null, h('tr', null, COLS.map(([k, label, n]) => h('th', { scope: 'col', class: `${n ? 'num' : ''} ${k === 'marginScore' || k === 'refRank' ? 'hide-sm' : ''}`, 'aria-sort': s.sort === k ? (s.dir === 1 ? 'ascending' : 'descending') : null },
        h('button', { type: 'button', onclick: () => { s.dir = s.sort === k ? -s.dir : (n ? -1 : 1); s.sort = k; setQuery({ sort: k, dir: s.dir === 1 ? 'asc' : null }); drawTable(); announce(`Sorted by ${label}`); } },
          label, s.sort === k ? h('span', { 'aria-hidden': 'true' }, s.dir === 1 ? '↑' : '↓') : null))))),
      h('tbody', null, list.map((c) => h('tr', null,
        h('th', { scope: 'row' }, h('a', { class: 'rowlink', href: `#/studies/${c.id}/analyze` }, c.id), c.mappingStatus !== 'ok' ? h('span', { class: 'sub', style: { color: 'var(--warning)' } }, 'Mapping needs review') : null, c.stepHz !== 25 ? h('span', { class: 'sub' }, `${c.stepHz} Hz protocol`) : null),
        h('td', { class: 'num' }, hz(c.predHz)), h('td', { class: 'num' }, hz(c.refHz)),
        h('td', { class: 'num' }, `${c.errorHz} Hz`), h('td', { class: 'num hide-sm' }, `${c.refRank} of ${c.nOffsets}`),
        h('td', null, statusTag(c.outcome === 'exact' ? 'ok' : c.outcome === 'within' ? 'warning' : 'failed', OUTCOME[c.outcome][1])),
        h('td', { class: 'num hide-sm' }, `${c.marginScore.toFixed(3)} ${c.marginLabel}`)))))));
  }

  draw();
}
