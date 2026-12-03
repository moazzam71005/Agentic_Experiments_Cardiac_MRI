// /demo: deterministic synthetic walkthrough (spec 5.8). Labelled synthetic, excluded from
// evaluation, with a deliberate failure (one offset image missing).
import { h, mount } from '../lib/dom.js';
import { DEMO_ID } from '../demo.js';
import { notice } from '../components/ui.js';

export async function render(ctx) {
  ctx.setTop({ crumbs: [{ label: 'Demo' }] });
  const step = (n, title, body, href, label) => h('li', { class: 'panel', style: { display: 'grid', gridTemplateColumns: '32px 1fr auto', gap: '4px 12px', padding: '16px', alignItems: 'start' } },
    h('span', { class: 'mono muted' }, String(n).padStart(2, '0')),
    h('div', null, h('strong', null, title), h('p', { class: 'small muted', style: { marginTop: '4px' } }, body)),
    h('a', { class: 'btn btn--sm', href }, label));
  mount(ctx.main, h('div', { class: 'page', style: { maxWidth: '880px' } },
    h('div', { class: 'page__head' }, h('div', null, h('h1', null, 'Demo study'),
      h('p', null, 'A generated short-axis phantom swept across 11 offsets. Every value is synthetic and deterministic, so the walkthrough behaves the same each time.'))),
    notice('warning', 'Synthetic data', 'Labelled synthetic on every screen and excluded from evaluation. The +100 Hz image is deliberately missing to show how failures appear.'),
    h('ol', { style: { listStyle: 'none', margin: 0, padding: 0, display: 'grid', gap: '8px' } },
      step(1, 'Review the recommendation', 'The workstation opens on the top-ranked offset. The right panel shows rank, score definition and findings.', `#/studies/${DEMO_ID}/analyze`, 'Open viewer'),
      step(2, 'See the failure state', 'Select +100 Hz in the filmstrip: the viewer clears and says the image is missing rather than showing the previous scan.', `#/studies/${DEMO_ID}/analyze?offset=o9`, 'Show +100 Hz'),
      step(3, 'Compare two offsets', 'Compare the recommendation with its runner-up, with linked zoom and pan.', `#/studies/${DEMO_ID}/analyze?offset=o5&compare=o6`, 'Compare'),
      step(4, 'Inspect evidence', 'Claims, evidence items and the tool trace, including unavailable items.', `#/studies/${DEMO_ID}/evidence`, 'Evidence'),
      step(5, 'Preview the report', 'A printable document with the disclaimer and run ID.', `#/reports/${DEMO_ID}`, 'Report'))));
}
