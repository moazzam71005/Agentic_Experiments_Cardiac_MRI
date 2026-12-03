// /studies: study library. Search, filter, sortable columns; rows open the workstation.
import { h, mount, announce } from '../lib/dom.js';
import { icon } from '../lib/icons.js';
import { hz, when, bytes } from '../lib/format.js';
import { listStudies } from '../store.js';
import { statusTag, originTag, defined, empty } from '../components/ui.js';
import { loadingBlock, errorBlock } from './common.js';

const COLS = [
  ['anonymizedLabel', 'Study'], ['source', 'Origin'], ['offsetCount', 'Offsets', true], ['stepHz', 'Step', true],
  ['metadataStatus', 'Metadata'], ['analysisState', 'Analysis'], ['recommendedHz', 'Recommended', true], ['marginLabel', 'Margin'], ['updatedAt', 'Updated'],
];

export async function render(ctx) {
  const { main, setTop, query, setQuery } = ctx;
  setTop({ crumbs: [{ label: 'Studies' }], actions: [h('a', { class: 'btn btn--primary btn--sm', href: '#/studies/import' }, icon('upload', { size: 16 }), 'Import study')] });
  mount(main, loadingBlock('Loading studies…'));
  let lib;
  try { lib = await listStudies(); } catch (e) { mount(main, errorBlock('The study library could not be loaded.', e, () => render(ctx))); return; }
  if (!ctx.isCurrent()) return;

  const s = { q: query.get('q') || '', origin: query.get('origin') || 'all', status: query.get('status') || 'all', sort: query.get('sort') || 'anonymizedLabel', dir: query.get('dir') === 'desc' ? -1 : 1 };
  const body = h('div');
  const count = h('span', { class: 'small muted', role: 'status' });

  const search = h('input', { type: 'search', placeholder: 'Search by study label', 'aria-label': 'Search studies', value: s.q,
    oninput: (e) => { s.q = e.target.value; setQuery({ q: s.q }); draw(); } });
  const sel = (label, key, opts) => h('label', { style: { display: 'inline-flex', gap: '6px', alignItems: 'center' }, class: 'small' }, label,
    h('select', { onchange: (e) => { s[key] = e.target.value; setQuery({ [key]: s[key] === 'all' ? null : s[key] }); draw(); } },
      opts.map(([v, t]) => h('option', { value: v, selected: s[key] === v }, t))));

  mount(main, h('div', { class: 'page' },
    h('div', { class: 'page__head' }, h('div', null, h('h1', null, 'Studies'),
      h('p', null, 'Real cohort studies, studies imported in this browser session, and the synthetic demo. Imports stay in memory and disappear when the tab closes.'))),
    h('div', { class: 'toolbar' },
      h('div', { class: 'searchbox' }, icon('search', { size: 16 }), search),
      sel('Origin', 'origin', [['all', 'All'], ['real', 'Real'], ['session', 'Imported'], ['synthetic', 'Synthetic']]),
      sel('Metadata', 'status', [['all', 'All'], ['ok', 'OK'], ['needs-review', 'Needs review'], ['warning', 'Warnings']]),
      h('span', { class: 'grow' }), count),
    body));

  function rows() {
    const q = s.q.trim().toLowerCase();
    return lib.studies
      .filter((r) => (!q || r.anonymizedLabel.toLowerCase().includes(q) || r.id.toLowerCase().includes(q))
        && (s.origin === 'all' || r.source === s.origin) && (s.status === 'all' || r.metadataStatus === s.status))
      .sort((a, b) => {
        const x = a[s.sort], y = b[s.sort];
        if (x == null && y == null) return 0;
        if (x == null) return 1; if (y == null) return -1; // unknown always last
        return (typeof x === 'number' ? x - y : String(x).localeCompare(String(y), undefined, { numeric: true })) * s.dir;
      });
  }

  function draw() {
    const list = rows();
    count.textContent = `${list.length} of ${lib.studies.length} studies`;
    if (!list.length) {
      mount(body, empty('No studies match', 'Clear the search or filters to see all studies.', h('button', { class: 'btn', type: 'button', onclick: () => { s.q = ''; s.origin = 'all'; s.status = 'all'; search.value = ''; setQuery({ q: null, origin: null, status: null }); render(ctx); } }, 'Clear filters')));
      return;
    }
    mount(body, h('div', { class: 'tablewrap' }, h('table', { class: 't' },
      h('caption', { class: 'sr' }, 'Studies. Column headers sort the table.'),
      h('thead', null, h('tr', null, COLS.map(([k, label, numeric]) => h('th', {
        scope: 'col', class: `${numeric ? 'num' : ''} ${['marginLabel', 'updatedAt', 'stepHz', 'source'].includes(k) ? 'hide-sm' : ''}`,
        'aria-sort': s.sort === k ? (s.dir === 1 ? 'ascending' : 'descending') : null,
      }, h('button', { type: 'button', onclick: () => { s.dir = s.sort === k ? -s.dir : 1; s.sort = k; setQuery({ sort: k, dir: s.dir === -1 ? 'desc' : null }); draw(); announce(`Sorted by ${label}, ${s.dir === 1 ? 'ascending' : 'descending'}`); } },
        k === 'marginLabel' ? defined('Margin', 'Exp 11 margin score band (low / medium / high). Uncalibrated heuristic; not a probability of being correct.') : label,
        s.sort === k ? h('span', { 'aria-hidden': 'true' }, s.dir === 1 ? '↑' : '↓') : null))))),
      h('tbody', null, list.map((r) => h('tr', { class: 'is-click', onclick: (e) => { if (!e.target.closest('a')) ctx.go(`/studies/${r.id}/analyze`); } },
        h('th', { scope: 'row' }, h('a', { class: 'rowlink', href: `#/studies/${r.id}/analyze` }, r.anonymizedLabel),
          h('span', { class: 'sub mono' }, r.runId ? r.runId.split('/')[0] : 'no run')),
        h('td', { class: 'hide-sm' }, originTag(r.source)),
        h('td', { class: 'num' }, r.offsetCount),
        h('td', { class: 'num hide-sm' }, r.stepHz ? `${r.stepHz} Hz` : '—'),
        h('td', null, statusTag(r.metadataStatus, r.metadataStatus === 'ok' ? 'OK' : null)),
        h('td', null, statusTag(r.analysisState, r.analysisState === 'complete' ? 'Complete' : null)),
        h('td', { class: 'num' }, r.recommendedHz == null && r.recommendedOffsetId ? h('span', { title: 'Offset mapping needs review' }, 'unknown') : hz(r.recommendedHz)),
        h('td', { class: 'hide-sm' }, r.marginLabel || '—'),
        h('td', { class: 'hide-sm' }, r.updatedAt ? when(r.updatedAt) : '—')))))),
    h('p', { class: 'small muted', style: { marginTop: '8px' } }, `Total image data in the library: ${bytes(lib.studies.reduce((a, r) => a + (r.bytes || 0), 0))}.`));
  }
  draw();
}
