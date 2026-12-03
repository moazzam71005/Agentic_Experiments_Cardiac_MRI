// /overview: what needs attention, recent runs, and the honest headline numbers.
import { h, mount } from '../lib/dom.js';
import { icon } from '../lib/icons.js';
import { hz, pct, when } from '../lib/format.js';
import { listStudies, getEvaluation } from '../store.js';
import { statusTag, originTag, defined, notice } from '../components/ui.js';
import { loadingBlock, errorBlock, DISCLAIMER } from './common.js';

export async function render(ctx) {
  const { main, setTop } = ctx;
  setTop({ crumbs: [{ label: 'Overview' }], actions: [h('a', { class: 'btn btn--sm', href: '#/studies/import' }, icon('upload', { size: 16 }), 'Import study')] });
  mount(main, loadingBlock());
  let lib, ev;
  try { [lib, ev] = await Promise.all([listStudies(), getEvaluation()]); }
  catch (e) { mount(main, errorBlock('Overview data could not be loaded.', e, () => render(ctx))); return; }
  if (!ctx.isCurrent()) return;

  const real = lib.studies.filter((s) => s.source === 'real');
  const attention = lib.studies.filter((s) => s.metadataStatus !== 'ok' || s.analysisState === 'partial' || s.analysisState === 'failed');
  const sum = ev.exp11.summary;
  const def = ev.definitions;
  const recent = [...real].sort((a, b) => String(b.updatedAt).localeCompare(String(a.updatedAt))).slice(0, 6);

  mount(main, h('div', { class: 'page' },
    h('div', { class: 'page__head' },
      h('div', null, h('h1', null, 'Overview'),
        h('p', null, `Frequency-scout review for ${real.length} short-axis studies from the ${ev.dataset.cohort}. Each study is one bSSFP image per RF offset; the agent ranks offsets and the viewer shows the evidence behind its pick.`)),
      h('div', { class: 'page__actions' }, h('a', { class: 'btn btn--primary', href: '#/studies' }, 'Open study library'))),

    h('section', { 'aria-labelledby': 'num-h' },
      h('h2', { class: 'label', id: 'num-h', style: { marginBottom: '8px' } }, `Exp 11 against the reference · n = ${sum.n} · computed from saved outputs`),
      h('div', { class: 'metrics' },
        metric(pct(sum.top1), defined('Top-1 agreement', def.top1)),
        metric(pct(sum.top3), defined('Reference in top 3', def.top3)),
        metric(pct(sum.within25), defined('Within ±25 Hz', def.tolerance)),
        metric(`${sum.maeHz.toFixed(1)} Hz`, defined('Mean absolute error', def.mae))),
      h('p', { class: 'small muted', style: { marginTop: '8px' } },
        'The experiment summary table reports 42.3% top-1 for Exp 11; recomputing from the saved per-study outputs gives the figure above. ',
        h('a', { href: '#/evaluation' }, 'See evaluation for sources and definitions.'))),

    h('div', { style: { display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(min(100%, 420px), 1fr))', gap: '24px', alignItems: 'start' } },
      h('section', { class: 'panel', 'aria-labelledby': 'att-h' },
        h('div', { class: 'panel__head' }, h('h2', { id: 'att-h' }, 'Needs attention'), h('span', { class: 'small muted' }, `${attention.length}`)),
        attention.length ? h('ul', { style: { listStyle: 'none', margin: 0, padding: 0 } }, attention.map((s, i) => h('li', { style: { borderTop: i ? '1px solid var(--border)' : '0' } },
          h('a', { href: `#/studies/${s.id}/analyze`, style: { display: 'grid', gridTemplateColumns: '1fr auto', gap: '4px 12px', padding: '12px 16px', color: 'inherit', textDecoration: 'none' } },
            h('strong', null, s.anonymizedLabel), statusTag(s.metadataStatus === 'ok' ? s.analysisState : s.metadataStatus),
            h('span', { class: 'small muted', style: { gridColumn: '1 / -1' } }, s.metadataStatus === 'needs-review' ? 'InstanceNumber 1 is missing, so the Hz mapping is ambiguous. Review before trusting Hz labels.' : s.source === 'synthetic' ? 'Synthetic demo with a deliberate failure: one offset image is missing.' : `${s.warningCount} import warning${s.warningCount === 1 ? '' : 's'}.`))))) : h('p', { class: 'panel__body muted' }, 'Nothing needs review.')),

      h('section', { class: 'panel', 'aria-labelledby': 'rec-h' },
        h('div', { class: 'panel__head' }, h('h2', { id: 'rec-h' }, 'Latest analysis runs'), h('a', { class: 'small', href: '#/studies' }, 'All studies')),
        h('div', { class: 'tablewrap', style: { border: 0, borderRadius: 0 } }, h('table', { class: 't' },
          h('thead', null, h('tr', null, h('th', null, 'Study'), h('th', { class: 'num' }, 'Recommended'), h('th', { class: 'hide-sm' }, 'Completed'))),
          h('tbody', null, recent.map((s) => h('tr', null,
            h('th', { scope: 'row' }, h('a', { class: 'rowlink', href: `#/studies/${s.id}/analyze` }, s.anonymizedLabel)),
            h('td', { class: 'num' }, hz(s.recommendedHz)),
            h('td', { class: 'hide-sm' }, when(s.updatedAt))))))))),

    notice('info', 'Run context', h('span', null, `Analysis run ${lib.meta.runId}. Segmentation used an intensity fallback because the U-Net checkpoint was missing; banding metrics depend on that mask. `, DISCLAIMER))));
}

function metric(value, label) {
  return h('div', { class: 'metric' }, h('span', { class: 'metric__d' }, label), h('span', { class: 'metric__v' }, value));
}
