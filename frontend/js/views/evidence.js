// /studies/:id/evidence: claims, evidence items and the observable tool trace (spec 5.6).
// The trace is a log of tool calls with timestamps and outputs, not model reasoning.
import { h, mount, announce } from '../lib/dom.js';
import { icon } from '../lib/icons.js';
import { hz, num, when, duration } from '../lib/format.js';
import { getStudy, withMapping } from '../store.js';
import { rankOf } from '../contracts.js';
import { Viewport } from '../components/viewport.js';
import { evidenceState, notice, iconButton, statusTag, EVIDENCE_LABEL } from '../components/ui.js';
import { narrativeTitle, loadingBlock, errorBlock, studyMeta, studyCrumbs } from './common.js';

const TOOL_LABEL = {
  banding: 'Banding analysis', quality: 'Image quality', neural: 'Neural ranker', segment: 'Segmentation', physics: 'Passband physics',
  vlm: 'Vision-language model', retrieve: 'Case retrieval', consistency: 'Consistency check', reasoning_loop: 'Agent loop',
  stage_b_narrative: 'Narrative generator', repair: 'Narrative repair', loader: 'Loader', synthetic_scorer: 'Synthetic scorer',
};

export async function render(ctx) {
  const { main, params, query, setTop, setQuery } = ctx;
  mount(main, loadingBlock('Loading evidence…'));
  let study;
  try { study = withMapping(await getStudy(params.id)); }
  catch (e) { setTop({ crumbs: [{ label: 'Studies', href: '#/studies' }, { label: params.id }] }); mount(main, errorBlock('Evidence could not be loaded.', e)); return; }
  if (!ctx.isCurrent()) return;
  const run = study.run;
  setTop({ ws: true, crumbs: studyCrumbs(study, 'Evidence'), meta: studyMeta(study),
    actions: [h('a', { class: 'btn btn--sm', href: `#/studies/${study.id}/analyze` }, icon('workspace', { size: 16 }), 'Back to viewer')] });

  if (!run) {
    mount(main, h('div', { class: 'ws ws-root' }, h('div', { class: 'page' }, notice('info', 'No analysis run', 'Evidence appears after an analysis run is attached to this study.'))));
    return;
  }

  const byId = new Map(study.offsets.map((o) => [o.offsetId, o]));
  const evById = new Map(run.evidence.map((e) => [e.evidenceId, e]));
  const recId = run.recommendation?.offsetId;
  const s = {
    claim: query.get('claim'),
    evidence: query.get('evidence'),
    offset: null,
    state: query.get('state') || 'all',
    tool: 'all',
  };
  const focusedClaim = run.claims.find((c) => c.claimId === s.claim);
  const startEv = evById.get(s.evidence) || (focusedClaim && evById.get(focusedClaim.evidenceIds[0]));
  s.offset = startEv?.offsetId || recId || study.offsets[0].offsetId;

  const vp = new Viewport({ label: 'Evidence image' });
  const caption = h('div', { class: 'prov' });
  const offsetSel = h('select', { 'aria-label': 'Offset shown', onchange: (e) => showOffset(e.target.value) },
    study.offsets.map((o) => h('option', { value: o.offsetId }, `${hz(o.hz)}${o.offsetId === recId ? ' (recommended)' : ''}`)));
  const left = h('section', { class: 'ev-left', 'aria-label': 'Image' },
    h('div', { class: 'vcell__head' }, h('span', { class: 'label' }, 'Image'), offsetSel, h('span', { class: 'grow' }),
      iconButton('reset', 'Reset view', { onClick: () => vp.reset() }),
      iconButton('overlay', 'Overlay', { disabled: true, title: 'No overlay: the run did not save a segmentation mask or an attention map.' })),
    h('div', { class: 'vcell', style: { flex: 1 } }, vp.el), caption);
  const claimsBox = h('section', { class: 'ev-section', 'aria-labelledby': 'claims-h' });
  const evBox = h('section', { class: 'ev-section', 'aria-labelledby': 'ev-h' });
  const traceBox = h('section', { class: 'ev-section', 'aria-labelledby': 'trace-h' });
  const narrBox = h('section', { class: 'ev-section', 'aria-labelledby': 'narr-h' });
  const right = h('div', { class: 'ev-right' }, claimsBox, evBox, traceBox, narrBox);
  mount(main, h('div', { class: 'ws' }, h('div', { class: 'ev-grid' }, left, right)));

  function showOffset(id) {
    s.offset = id;
    offsetSel.value = id;
    vp.setOffset(study, byId.get(id)).then(cap);
    cap();
    renderEvidence();
  }
  function cap() {
    const o = byId.get(s.offset);
    const r = rankOf(study, s.offset);
    const v = run.verdicts?.[s.offset];
    mount(caption,
      h('span', null, 'Offset ', h('b', null, hz(o.hz))),
      h('span', null, 'Rank ', h('b', null, r ? `${r.rank} of ${run.ranking.length}` : '—')),
      h('span', null, 'Instance ', h('b', null, o.instanceNumber ?? '—')),
      v?.verdict ? h('span', null, 'Verdict ', h('b', null, v.verdict)) : null,
      h('span', null, 'Image ', h('b', null, vp.state)));
  }

  // ------------------------------------------------------------ claims
  function renderClaims() {
    const counts = {};
    run.claims.forEach((c) => { counts[c.state] = (counts[c.state] || 0) + 1; });
    mount(claimsBox,
      h('h2', { id: 'claims-h' }, 'Claims', h('span', { class: 'small muted' }, `${run.claims.length} computed from run outputs`)),
      h('div', { class: 'seg', role: 'group', 'aria-label': 'Filter claims by state' },
        ['all', ...Object.keys(EVIDENCE_LABEL)].map((k) => h('button', {
          type: 'button', 'aria-pressed': String(s.state === k), disabled: k !== 'all' && !counts[k],
          onclick: () => { s.state = k; setQuery({ state: k === 'all' ? null : k }); renderClaims(); },
        }, k === 'all' ? 'All' : `${EVIDENCE_LABEL[k]} ${counts[k] || 0}`))),
      h('ul', { class: 'claims' }, run.claims.filter((c) => s.state === 'all' || c.state === s.state).map((c) => h('li', {
        class: `claim${c.claimId === s.claim ? ' is-focus' : ''}`, id: `c-${c.claimId}`, tabindex: '-1',
      },
        h('div', { class: 'claim__meta' }, evidenceState(c.state), h('span', null, TOOL_LABEL[c.tool] || c.tool)),
        h('p', { class: 'claim__text' }, c.text),
        c.note ? h('p', { class: 'small muted' }, c.note) : null,
        c.evidenceIds.length ? h('div', { class: 'claim__refs' }, [...new Set(c.evidenceIds)].map((id) => {
          const e = evById.get(id);
          return h('button', { type: 'button', class: 'chip', onclick: () => focusEvidence(id), 'aria-label': `Show evidence ${e?.label || id}${e?.offsetId ? ` at ${hz(byId.get(e.offsetId)?.hz)}` : ''}` },
            e?.offsetId ? `${hz(byId.get(e.offsetId)?.hz)} · ` : '', e ? shortLabel(e) : id);
        })) : h('p', { class: 'small muted' }, c.state === 'unavailable' ? 'No evidence item exists for this claim.' : 'No linked evidence item.')))));
  }
  const shortLabel = (e) => ({ banding: 'banded fraction', quality: e.label.split(',')[0].toLowerCase(), neural: 'ranker score', segment: 'segmentation' }[e.tool] || e.label);

  // ------------------------------------------------------------ evidence table
  function renderEvidence() {
    const tools = [...new Set(run.evidence.map((e) => e.tool))];
    const rows = run.evidence.filter((e) => (s.tool === 'all' || e.tool === s.tool) && (!e.offsetId || e.offsetId === s.offset));
    mount(evBox,
      h('h2', { id: 'ev-h' }, `Evidence at ${hz(byId.get(s.offset)?.hz)}`,
        h('select', { 'aria-label': 'Filter evidence by tool', style: { height: '30px' }, onchange: (e) => { s.tool = e.target.value; renderEvidence(); } },
          h('option', { value: 'all' }, 'All tools'), tools.map((t) => h('option', { value: t, selected: t === s.tool }, TOOL_LABEL[t] || t)))),
      h('p', { class: 'legend-note' }, 'Items for the offset shown in the image, plus study-level items. Choose another offset above the image to see its values.'),
      rows.length ? h('div', { class: 'tablewrap' }, h('table', { class: 't etable' },
        h('thead', null, h('tr', null, h('th', null, 'Item'), h('th', { class: 'num' }, 'Value'), h('th', null, 'State'))),
        h('tbody', null, rows.map((e) => h('tr', { id: `e-${cssId(e.evidenceId)}`, class: e.evidenceId === s.evidence ? 'is-focus' : '' },
          h('td', null, e.label, h('span', { class: 'sub' }, [TOOL_LABEL[e.tool] || e.tool, e.modelVersion].filter(Boolean).join(' · ')),
            e.qualityFlags?.length ? h('span', { class: 'sub', style: { color: 'var(--warning)' } }, e.qualityFlags.join('; ')) : null,
            e.detail ? h('span', { class: 'sub' }, e.detail) : null),
          h('td', { class: 'num' }, typeof e.value === 'number' ? `${num(e.value, e.unit === '%' ? 1 : 3)}${e.unit || ''}` : (e.value ?? '—')),
          h('td', null, evidenceState(e.state)))))))
        : h('p', { class: 'small muted' }, 'No evidence for this offset with the current filter.'));
  }
  const cssId = (id) => id.replace(/[^\w-]/g, '_');

  function focusEvidence(id) {
    const e = evById.get(id);
    s.evidence = id;
    setQuery({ evidence: id, claim: s.claim });
    if (e?.offsetId && e.offsetId !== s.offset) showOffset(e.offsetId); else renderEvidence();
    const row = document.getElementById(`e-${cssId(id)}`);
    row?.scrollIntoView({ block: 'center', behavior: 'smooth' });
    announce(`Evidence: ${e?.label || id}${e?.offsetId ? ` at ${hz(byId.get(e.offsetId)?.hz)}` : ''}`);
  }

  // ------------------------------------------------------------ trace
  function renderTrace() {
    mount(traceBox,
      h('h2', { id: 'trace-h' }, 'Tool trace', h('span', { class: 'small muted' }, `${run.trace.length} events`)),
      h('p', { class: 'legend-note' }, 'Observable log of tool calls recorded during the run: timestamps, status and output lines. This is not the model’s internal reasoning.'),
      h('ol', { class: 'trace' }, run.trace.map((t) => h('li', null,
        h('time', { datetime: t.startedAt }, (t.startedAt || '').slice(11, 19) || '—'),
        icon(t.status === 'complete' ? 'supported' : t.status === 'warning' ? 'warning' : t.status === 'failed' ? 'contradictory' : 'not-assessable', { size: 16, cls: `status--${t.status}` }),
        h('div', null,
          h('div', null, h('span', { class: 'tn' }, TOOL_LABEL[t.toolName] || t.toolName), ' ', h('span', { class: 'muted small' }, `${t.stage} · ${duration(t.startedAt, t.finishedAt)}`), ' ', statusTag(t.status === 'warning' ? 'warning' : t.status)),
          h('div', { class: 'small' }, t.actionSummary),
          t.evidenceIds?.length ? h('div', { class: 'claim__refs', style: { marginTop: '4px' } }, t.evidenceIds.map((id) => {
            const c = run.claims.find((x) => x.claimId === id);
            return c ? h('a', { class: 'chip', href: `#/studies/${study.id}/evidence?claim=${id}`, onclick: (ev) => { ev.preventDefault(); focusClaim(id); } }, c.text.length > 40 ? c.text.slice(0, 40) + '…' : c.text)
              : evById.has(id) ? h('button', { type: 'button', class: 'chip', onclick: () => focusEvidence(id) }, evById.get(id).label) : null;
          })) : null,
          t.log?.length ? h('details', null, h('summary', null, `Log lines (${t.log.length})`), h('pre', null, t.log.join('\n'))) : null)))),
      h('p', { class: 'legend-note' }, `Run ${run.runId} · started ${when(run.startedAt)} · completed ${when(run.completedAt)}`));
  }

  function focusClaim(id) {
    s.claim = id; s.state = 'all';
    setQuery({ claim: id, state: null });
    renderClaims();
    const el = document.getElementById(`c-${id}`);
    el?.scrollIntoView({ block: 'center', behavior: 'smooth' });
    el?.focus({ preventScroll: true });
  }

  // ------------------------------------------------------------ narrative (generated)
  function renderNarrative() {
    const n = run.narrative || [];
    mount(narrBox,
      h('h2', { id: 'narr-h' }, 'Generated narrative', h('span', { class: 'origin' }, 'Generated text')),
      n.length ? [
        h('p', { class: 'legend-note' }, `Produced by ${run.modelVersions?.narrative || 'the narrative module'}. Generated text is not evidence; claims above are computed from tool outputs.`),
        run.narrativeAudit?.length ? notice('warning', `Audit: ${run.narrativeAudit.length} statement${run.narrativeAudit.length > 1 ? 's' : ''} contradict the recommendation`, h('ul', { style: { margin: '4px 0 0', paddingLeft: '18px' } }, run.narrativeAudit.map((a) => h('li', null, a)))) : null,
        h('details', null, h('summary', { class: 'small' }, `Show narrative (${n.length} sections)`),
          n.map((sec) => h('div', { style: { marginTop: '8px' } }, h('strong', { class: 'small' }, `${sec.n}. ${narrativeTitle(sec.title)}`), h('pre', { style: { whiteSpace: 'pre-wrap', font: '400 12px/1.5 var(--mono)', margin: '4px 0 0', color: 'var(--muted)' } }, sec.lines.join('\n'))))),
      ] : h('p', { class: 'small muted' }, 'No narrative was generated for this run.'));
  }

  renderClaims(); renderEvidence(); renderTrace(); renderNarrative();
  showOffset(s.offset);
  if (focusedClaim) requestAnimationFrame(() => focusClaim(focusedClaim.claimId));
  else if (s.evidence) requestAnimationFrame(() => focusEvidence(s.evidence));

  return () => vp.destroy();
}
