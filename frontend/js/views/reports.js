// /reports and /reports/:id: document preview (spec 5.7). Computed evidence and generated
// text are visibly different; every page carries run ID, timestamp and the disclaimer.
import { h, mount, announce } from '../lib/dom.js';
import { icon } from '../lib/icons.js';
import { hz, num, when } from '../lib/format.js';
import { listStudies, getStudy, withMapping, getCaptures, removeCapture } from '../store.js';
import { loadDicom, renderFrame } from '../lib/dicom.js';
import { rankOf } from '../contracts.js';
import { EVIDENCE_LABEL, originTag, notice, empty } from '../components/ui.js';
import { narrativeTitle, loadingBlock, errorBlock, DISCLAIMER } from './common.js';

export async function render(ctx) {
  return ctx.params.id ? doc(ctx) : list(ctx);
}

async function list(ctx) {
  const { main, setTop } = ctx;
  setTop({ crumbs: [{ label: 'Reports' }] });
  mount(main, loadingBlock());
  let lib;
  try { lib = await listStudies(); } catch (e) { mount(main, errorBlock('Reports could not be listed.', e)); return; }
  if (!ctx.isCurrent()) return;
  const rows = lib.studies.filter((s) => s.runId);
  mount(main, h('div', { class: 'page' },
    h('div', { class: 'page__head' }, h('div', null, h('h1', null, 'Reports'),
      h('p', null, 'A report is a printable record of one analysis run: study, recommendation, computed evidence, frames you captured, and the generated narrative kept separate.'))),
    rows.length ? h('div', { class: 'tablewrap' }, h('table', { class: 't' },
      h('thead', null, h('tr', null, h('th', null, 'Study'), h('th', null, 'Origin'), h('th', { class: 'num' }, 'Recommended'), h('th', { class: 'num' }, 'Captured frames'), h('th', { class: 'hide-sm' }, 'Run'))),
      h('tbody', null, rows.map((r) => h('tr', { class: 'is-click', onclick: (e) => { if (!e.target.closest('a')) ctx.go(`/reports/${r.id}`); } },
        h('th', { scope: 'row' }, h('a', { class: 'rowlink', href: `#/reports/${r.id}` }, r.anonymizedLabel)),
        h('td', null, originTag(r.source)),
        h('td', { class: 'num' }, hz(r.recommendedHz)),
        h('td', { class: 'num' }, getCaptures(r.id).length),
        h('td', { class: 'hide-sm mono small' }, r.runId))))))
      : empty('No analysis runs yet', 'Reports appear once a study has an analysis run.')));
}

async function doc(ctx) {
  const { main, params, setTop } = ctx;
  mount(main, loadingBlock('Preparing report…'));
  let study;
  try { study = withMapping(await getStudy(params.id)); } catch (e) { setTop({ crumbs: [{ label: 'Reports', href: '#/reports' }, { label: params.id }] }); mount(main, errorBlock('This report could not be prepared.', e)); return; }
  if (!ctx.isCurrent()) return;
  const run = study.run;
  const generatedAt = new Date().toISOString();
  setTop({
    crumbs: [{ label: 'Reports', href: '#/reports' }, { label: study.anonymizedLabel }],
    meta: [originTag(study.source)],
    actions: [
      h('a', { class: 'btn btn--sm', href: `#/studies/${study.id}/analyze` }, 'Open viewer'),
      h('button', { class: 'btn btn--sm', type: 'button', onclick: () => exportJson(study, generatedAt) }, icon('download', { size: 16 }), 'JSON'),
      h('button', { class: 'btn btn--primary btn--sm', type: 'button', onclick: () => window.print() }, icon('print', { size: 16 }), 'Print / PDF'),
    ],
  });
  if (!run) { mount(main, h('div', { class: 'page' }, notice('info', 'No analysis run', 'A report needs an analysis run.'))); return; }

  const byId = new Map(study.offsets.map((o) => [o.offsetId, o]));
  const rec = run.recommendation;
  const recOff = byId.get(rec.offsetId);
  const rr = rankOf(study, rec.offsetId);
  const caps = getCaptures(study.id);
  const se = study.series[0] || {};
  const figs = h('div', { style: { display: 'grid', gap: '16px' } });

  const page = h('div', { class: 'page' },
    study.source !== 'real' ? notice('warning', study.source === 'synthetic' ? 'Synthetic study' : 'Session import', 'This report is not based on cohort data and is excluded from evaluation.') : null,
    h('article', { class: 'doc', 'aria-label': 'Report preview' },
      h('header', { style: { display: 'grid', gap: '6px' } },
        h('span', { style: { font: '600 12px var(--font)', letterSpacing: '0.04em', textTransform: 'uppercase', color: '#526276' } }, 'CardioTuneAI · Frequency scout review'),
        h('h1', null, study.anonymizedLabel),
        h('p', { style: { fontSize: '13px', color: '#526276' } }, `Run ${run.runId} · report generated ${when(generatedAt)}`)),

      h('section', null, h('h2', null, '1. Study and acquisition'),
        h('dl', { class: 'kv' },
          h('dt', null, 'Data origin'), h('dd', null, { real: 'Real cohort data (de-identified)', synthetic: 'Synthetic', session: 'Imported this session' }[study.source]),
          h('dt', null, 'Sequence'), h('dd', null, se.sequence || '—'),
          h('dt', null, 'Scanner'), h('dd', null, [se.manufacturer, se.model, se.fieldT ? `${se.fieldT} T` : null].filter(Boolean).join(' ') || '—'),
          h('dt', null, 'Offsets'), h('dd', null, `${study.offsets.length} images, ${hz(study.manifest?.minHz)} to ${hz(study.manifest?.maxHz)}, step ${study.manifest?.stepHz ?? '—'} Hz`),
          h('dt', null, 'Offset labels'), h('dd', null, study.manifest?.rule || '—'),
          study.importWarnings.length ? [h('dt', null, 'Warnings'), h('dd', null, study.importWarnings.map((w) => w.message).join(' '))] : null)),

      h('section', null, h('h2', null, '2. Recommendation (computed)'),
        h('dl', { class: 'kv' },
          h('dt', null, 'Recommended offset'), h('dd', null, h('strong', { class: 'mono' }, hz(recOff?.hz)), rr ? `, rank ${rr.rank} of ${run.ranking.length}` : ''),
          h('dt', null, 'Reason'), h('dd', null, rec.reason),
          rr ? [h('dt', null, 'Composite score'), h('dd', null, `${num(rr.rawScore, 3)}. ${rr.scoreDefinition}`)] : null,
          rec.marginScore != null ? [h('dt', null, 'Margin score'), h('dd', null, `${num(rec.marginScore, 3)} (${rec.marginLabel}). ${rec.marginDefinition}`)] : null,
          study.reference ? [h('dt', null, 'Reference'), h('dd', null, `${hz(byId.get(study.reference.offsetId)?.hz ?? study.reference.hz)} (radiographer selection; research comparison only)`)] : null,
          h('dt', null, 'Tool agreement'), h('dd', null, run.agreement || '—'))),

      h('section', null, h('h2', null, '3. Evidence summary (computed)'),
        h('table', { class: 't' }, h('thead', null, h('tr', null, h('th', null, 'Claim'), h('th', null, 'State'))),
          h('tbody', null, run.claims.map((c) => h('tr', null, h('td', null, c.text, c.note ? h('span', { class: 'sub' }, c.note) : null), h('td', null, EVIDENCE_LABEL[c.state])))))),

      h('section', null, h('h2', null, '4. Captured frames'),
        caps.length ? figs : h('p', { style: { fontSize: '13px', color: '#526276' } }, 'No frames captured. Use the camera button in the viewer to add the current view.')),

      h('section', null, h('h2', null, '5. Generated narrative'),
        h('div', { class: 'gen' },
          h('p', { style: { fontSize: '12px', fontWeight: 600, color: '#526276' } }, `GENERATED TEXT · ${run.modelVersions?.narrative || 'narrative module'}. Not evidence. Verify against sections 2 and 3.`),
          run.narrativeAudit?.length ? h('p', { style: { fontSize: '12px', color: '#8A5A00', marginTop: '6px' } }, `Audit found ${run.narrativeAudit.length} statement(s) that contradict the computed recommendation: ${run.narrativeAudit.join(' ')}`) : null,
          (run.narrative || []).length ? run.narrative.map((sec) => [h('h3', null, `${sec.n}. ${narrativeTitle(sec.title)}`), h('div', null, sec.lines.map((l) => h('p', null, l)))]) : h('p', null, 'No narrative generated.'))),

      h('section', null, h('h2', null, '6. Provenance'),
        h('dl', { class: 'kv' },
          Object.entries(run.modelVersions || {}).map(([k, v]) => [h('dt', null, k), h('dd', null, v)]),
          Object.entries(run.provenance || {}).map(([k, v]) => [h('dt', null, k), h('dd', { class: 'mono', style: { fontSize: '12px' } }, v ?? '—')]))),

      h('footer', null, h('strong', null, DISCLAIMER), h('span', null, `Run ${run.runId} · generated ${when(generatedAt)} · ${study.anonymizedLabel}`))));
  mount(main, page);
  drawFigures();

  async function drawFigures() {
    mount(figs, caps.map((c, i) => {
      const cv = h('canvas', { width: 400, height: 400, 'aria-label': `Captured frame at ${hz(c.hz)}` });
      const o = byId.get(c.offsetId);
      (async () => {
        try {
          const img = await loadDicom(o.file);
          const src = document.createElement('canvas'); src.width = img.cols; src.height = img.rows;
          src.getContext('2d').putImageData(renderFrame(img, { center: c.view.center, width: c.view.width, invert: c.view.invert }), 0, 0);
          const ctx2 = cv.getContext('2d');
          ctx2.fillStyle = '#000'; ctx2.fillRect(0, 0, 400, 400);
          const [rs, cs] = img.pixelSpacing || [1, 1];
          const pw = img.cols * cs, ph = img.rows * rs;
          const s = Math.min(400 / pw, 400 / ph) * c.view.zoom;
          ctx2.drawImage(src, 200 - (pw * s) / 2 + c.view.panX * (400 / 600), 200 - (ph * s) / 2 + c.view.panY * (400 / 600), pw * s, ph * s);
        } catch { cv.replaceWith(h('p', null, 'Image unavailable.')); }
      })();
      return h('div', { class: 'fig' }, cv, h('div', { style: { display: 'grid', gap: '4px', fontSize: '13px' } },
        h('strong', { class: 'mono' }, `Figure ${i + 1}: ${hz(c.hz)}`),
        h('span', null, `Instance ${o?.instanceNumber ?? '—'} · W ${Math.round(c.view.width)} L ${Math.round(c.view.center)} · zoom ${Math.round(c.view.zoom * 100)}%${c.view.invert ? ' · inverted' : ''}`),
        h('span', { style: { color: '#526276' } }, `Captured ${when(c.capturedAt)}`),
        h('button', { class: 'btn btn--sm no-print', type: 'button', style: { justifySelf: 'start' }, onclick: () => { removeCapture(study.id, i); drawFigures(); announce('Figure removed'); } }, 'Remove')));
    }));
  }
}

function exportJson(study, generatedAt) {
  const r = study.run;
  const out = {
    disclaimer: DISCLAIMER, generatedAt, study: { id: study.id, label: study.anonymizedLabel, source: study.source },
    runId: r.runId, recommendation: { ...r.recommendation, hz: study.offsets.find((o) => o.offsetId === r.recommendation.offsetId)?.hz ?? null },
    ranking: r.ranking.map((e) => ({ ...e, hz: study.offsets.find((o) => o.offsetId === e.offsetId)?.hz ?? null })),
    claims: r.claims, captures: getCaptures(study.id), generatedNarrative: { text: r.narrative, audit: r.narrativeAudit, isGenerated: true },
  };
  const a = h('a', { href: URL.createObjectURL(new Blob([JSON.stringify(out, null, 2)], { type: 'application/json' })), download: `${study.id}-report.json` });
  document.body.append(a); a.click(); a.remove();
  setTimeout(() => URL.revokeObjectURL(a.href), 1000);
}
