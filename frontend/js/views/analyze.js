// /studies/:id/analyze: the MRI workstation (spec 5.3, 5.4, 5.5).
// Three independent state dimensions: selection (offset, comparison), view (zoom, pan, W/L),
// and frame/playback. Selection never changes playback state and vice versa.
import { h, $, mount, announce, isTyping } from '../lib/dom.js';
import { icon } from '../lib/icons.js';
import { hz, num, uid as shortUid, TRANSFER_SYNTAX, when } from '../lib/format.js';
import { getPref, setPref } from '../lib/prefs.js';
import { getStudy, withMapping, getMapping, setMapping, addCapture, getCaptures } from '../store.js';
import { rankOf } from '../contracts.js';
import { Viewport } from '../components/viewport.js';
import { Filmstrip } from '../components/filmstrip.js';
import { button, iconButton, defined, notice, evidenceState, verdictMark, statusTag, dialog, closeDialog, dialogOpen } from '../components/ui.js';
import { loadingBlock, errorBlock, studyMeta, studyCrumbs } from './common.js';

const SMALL = '(max-width: 767px)';
const DRAWER = '(max-width: 1439px)';

export async function render(ctx) {
  const { main, params, query, setTop, setQuery } = ctx;
  mount(main, loadingBlock('Loading study…'));
  let study;
  try { study = withMapping(await getStudy(params.id)); }
  catch (e) {
    setTop({ crumbs: [{ label: 'Studies', href: '#/studies' }, { label: params.id }], ws: true });
    mount(main, errorBlock('This study could not be opened.', e, () => ctx.go(`/studies/${params.id}/analyze`, { replace: true })));
    return;
  }
  if (!ctx.isCurrent()) return;

  const run = study.run;
  const byId = new Map(study.offsets.map((o) => [o.offsetId, o]));
  const recId = run?.recommendation?.offsetId ?? null;
  const ranking = run?.ranking || [];
  const small = window.matchMedia(SMALL);
  const drawerMq = window.matchMedia(DRAWER);

  // ------------------------------------------------------------ state
  const s = {
    selected: byId.has(query.get('offset')) ? query.get('offset') : (recId && byId.has(recId) ? recId : study.offsets[0]?.offsetId),
    compareWith: byId.has(query.get('compare')) ? query.get('compare') : null,
    sort: ['hz', 'rank', 'acquisition'].includes(query.get('sort')) ? query.get('sort') : getPref('filmSort'),
    link: getPref('linkZoom'),
    tool: 'pan',
    showLeft: true,
  };
  const live = {}; // pane widths while dragging
  if (s.sort === 'rank' && !ranking.length) s.sort = 'hz';
  if (s.compareWith === s.selected) s.compareWith = null;

  // Comparison linkage is only offered when it can be verified (spec 5.5).
  const reg = study.registration || {};
  const canLink = !!(reg.verified && reg.sameMatrix && reg.samePosition && reg.sameOrientation);
  const linkWhy = canLink ? '' : 'Linked zoom and pan are off: image matrix, position or orientation differ between offsets.';
  const diffWhy = 'Swipe and difference views are disabled: intensity normalisation between offsets has not been verified for this run.';

  // ------------------------------------------------------------ viewports
  const mkVp = (role) => new Viewport({
    label: role,
    onView: (v, src) => {
      if (!s.compareWith || !s.link || !canLink) return;
      const other = src === vpA ? vpB : vpA;
      other.setView({ zoom: v.zoom, panX: v.panX, panY: v.panY }, { silent: true });
    },
    onState: () => updateProv(),
  });
  const vpA = mkVp('Primary viewport');
  const vpB = mkVp('Comparison viewport');

  const film = new Filmstrip({
    onSelect: (id) => select(id, { announceIt: true }),
    onSort: (mode) => { s.sort = mode; setPref('filmSort', mode); setQuery({ sort: mode }); renderFilm(); announce(`Sorted by ${mode === 'hz' ? 'frequency' : mode === 'rank' ? 'model rank' : 'acquisition order'}`); },
  });

  // ------------------------------------------------------------ layout
  const left = h('aside', { class: 'ws-left', 'aria-label': 'Study and offsets' });
  const right = h('aside', { class: 'ws-right', id: 'rec-panel', 'aria-label': 'Recommendation and evidence' });
  const stage = h('div', { class: 'vstage' });
  const tools = h('div', { class: 'vtools', role: 'toolbar', 'aria-label': 'Viewer tools' });
  const prov = h('div', { class: 'prov', 'aria-label': 'Frame provenance' });
  const filmWrap = h('section', { class: 'ws-film', 'aria-label': 'Offset filmstrip' }, film.el);
  const center = h('section', { class: 'ws-center', 'aria-label': 'Image viewer' }, tools, stage, prov);
  const gl = gutter('l'), gr = gutter('r');
  const grid = h('div', { class: 'ws-grid' }, left, gl, center, gr, right, filmWrap);
  const banner = h('div', { class: 'ws-banner' });
  const root = h('div', { class: 'ws ws-root' }, banner, grid);
  applyPaneSizes();
  mount(main, root);
  document.body.classList.add('is-ws');

  // ------------------------------------------------------------ top bar
  function top() {
    const drawerBtn = button('Evidence', { iconName: 'panel', size: 'sm', attrs: { class: 'btn btn--sm drawer-toggle', 'aria-controls': 'rec-panel', 'aria-expanded': String(right.classList.contains('is-open')) }, onClick: toggleDrawer });
    setTop({
      ws: true,
      crumbs: studyCrumbs(study, 'Analyze'),
      meta: studyMeta(study),
      actions: [
        drawerBtn,
        button(s.compareWith ? 'Exit compare' : 'Compare', {
          iconName: 'compare', size: 'sm', pressed: !!s.compareWith, disabled: small.matches || study.offsets.length < 2, attrs: { class: 'btn btn--sm hide-sm' },
          title: small.matches ? 'Comparison needs a wider screen (768 px or more).' : null, onClick: toggleCompare,
        }),
        h('a', { class: 'btn btn--sm', href: `#/reports/${study.id}` }, icon('download', { size: 16 }), h('span', { class: 'hide-sm' }, 'Export')),
        iconButton('more', 'More actions', { onClick: moreMenu }),
      ],
    });
  }

  function moreMenu() {
    dialog('Study actions', h('div', { style: { display: 'grid', gap: '8px' } },
      h('a', { class: 'btn', href: `#/studies/${study.id}/evidence` }, icon('evidence'), 'Inspect evidence and trace'),
      h('a', { class: 'btn', href: `#/reports/${study.id}` }, icon('report'), 'Open report preview'),
      study.offsets.some((o) => o.hzCandidates) ? button('Review offset mapping', { iconName: 'warning', onClick: () => { closeDialog(); mappingDialog(); } }) : null,
      button('Copy run ID', { iconName: 'copy', disabled: !run, onClick: () => { navigator.clipboard?.writeText(run.runId); announce('Run ID copied'); closeDialog(); } }),
      button('Keyboard shortcuts', { iconName: 'keyboard', onClick: () => { closeDialog(); import('./settings.js').then((m) => m.showShortcuts()); } })));
  }

  // ------------------------------------------------------------ banners
  function renderBanner() {
    const items = [];
    if (study.source === 'synthetic') items.push(notice('warning', 'Synthetic demonstration data', 'Generated in the browser for a deterministic walkthrough. Excluded from evaluation.'));
    for (const w of study.importWarnings) {
      if (w.code === 'instance-gap') {
        const choice = getMapping(study.id);
        items.push(notice(choice ? 'warning' : 'blocking',
          choice ? `Offset mapping set by you for this session: ${choice === 'fileOrder' ? 'file order' : 'InstanceNumber'}` : 'Offset mapping needs review',
          choice ? 'Hz labels come from your choice (Hz source: manual). The stored analysis used file order.' : w.message,
          button(choice ? 'Change mapping' : 'Review mapping', { size: 'sm', onClick: mappingDialog })));
      } else items.push(notice(w.severity === 'blocking' ? 'blocking' : 'warning', w.code === 'missing-offsets' ? 'Missing offsets' : 'Import warning', w.message));
    }
    if (small.matches) items.push(notice('info', 'Read-only on small screens', 'Viewing and evidence are available. Comparison and pane resizing need a screen at least 768 px wide.'));
    mount(banner, items);
    banner.hidden = !items.length;
  }

  function mappingDialog() {
    const c = study.offsets.find((o) => o.hzCandidates)?.hzCandidates;
    const current = getMapping(study.id);
    let choice = current || '';
    const opt = (value, title, body) => h('label', { class: 'radio-card' },
      h('input', { type: 'radio', name: 'mapping', value, checked: current === value, onchange: () => { choice = value; } }),
      h('strong', null, title), h('span'), h('span', { class: 'small muted' }, body));
    dialog('Review offset mapping', [
      h('p', { class: 'small' }, 'InstanceNumber 1 is absent from this study. The two plausible mappings disagree by one step for every image. Choose one for this session; nothing is written to disk and evaluation is not affected.'),
      opt('fileOrder', `File order (first file = ${hz(c?.fileOrder)})`, 'What the stored pipeline run used. The recommendation and reference were computed under this mapping.'),
      opt('instanceNumber', `InstanceNumber (first file = ${hz(c?.instanceNumber)})`, 'Assumes InstanceNumber encodes the manifest position, so the missing image is −150 Hz.'),
    ], {
      actions: [
        current ? button('Clear choice', { onClick: () => apply(null) }) : null,
        button('Cancel', { onClick: () => closeDialog() }),
        button('Apply for this session', { variant: 'primary', onClick: () => choice && apply(choice) }),
      ].filter(Boolean),
    });
    async function apply(v) {
      setMapping(study.id, v);
      closeDialog();
      study = withMapping(await getStudy(params.id));
      study.offsets.forEach((o) => byId.set(o.offsetId, o));
      renderAll();
      announce(v ? 'Offset mapping applied for this session' : 'Offset mapping cleared');
    }
  }

  // ------------------------------------------------------------ left pane
  function renderLeft() {
    const se = study.series[0] || {};
    mount(left,
      h('div', { class: 'pane' },
        h('h2', null, 'Study'),
        h('dl', { class: 'kv' },
          h('dt', null, 'Label'), h('dd', null, study.anonymizedLabel),
          h('dt', null, 'Sequence'), h('dd', null, se.sequence || '—'),
          h('dt', null, 'Scanner'), h('dd', null, [se.manufacturer, se.model, se.fieldT ? `${se.fieldT} T` : null].filter(Boolean).join(' ') || '—'),
          h('dt', null, 'Offsets'), h('dd', { class: 'mono' }, `${study.offsets.length}${study.manifest?.expectedOffsets && study.manifest.expectedOffsets !== study.offsets.length ? ` of ${study.manifest.expectedOffsets}` : ''}`),
          h('dt', null, 'Step'), h('dd', { class: 'mono' }, study.manifest?.stepHz ? `${study.manifest.stepHz} Hz` : '—'),
          h('dt', null, 'Hz from'), h('dd', null, study.frequencyInDicom ? 'DICOM header' : defined('manifest', study.manifest?.rule || 'Offset Hz is not stored in DICOM; it is derived from the protocol manifest.')))),
      h('div', { class: 'pane' },
        h('h2', { id: 'olist-h' }, 'Offsets'),
        h('ul', { class: 'olist', 'aria-labelledby': 'olist-h' }, study.offsets.map((o) => {
          const r = rankOf(study, o.offsetId);
          return h('li', null, h('button', {
            type: 'button', 'aria-current': String(o.offsetId === s.selected),
            onclick: () => select(o.offsetId, { announceIt: true }),
            'aria-label': `${hz(o.hz)}${r ? `, rank ${r.rank}` : ''}${o.offsetId === recId ? ', recommended' : ''}${o.availability !== 'available' ? `, ${o.availability}` : ''}`,
          },
            h('span', { class: 'mono' }, o.hz == null ? `? (inst ${o.instanceNumber})` : hz(o.hz)),
            h('span', null, verdictMark(run?.verdicts?.[o.offsetId]?.verdict, { compact: true }), o.offsetId === recId ? h('span', { class: 'film__rec', style: { marginLeft: '6px' } }, 'Rec.') : null, o.availability !== 'available' ? h('span', { class: 'small', style: { color: 'var(--warning)', marginLeft: '6px' } }, 'Missing') : null),
            h('span', { class: 'rk' }, r ? `#${r.rank}` : '—')));
        }))));
  }

  // ------------------------------------------------------------ right pane
  function renderRight() {
    if (!run || !run.recommendation) {
      mount(right, h('div', { class: 'rec' }, h('span', { class: 'label' }, 'Recommendation'), h('p', null, 'No analysis run for this study.'),
        h('p', { class: 'small muted' }, 'Images can still be reviewed. Run the pipeline offline and re-import to see a recommendation.')));
      return;
    }
    const rec = run.recommendation;
    const recOff = byId.get(rec.offsetId);
    const rr = rankOf(study, rec.offsetId);
    const ref = study.reference;
    const refOff = ref ? study.offsets.find((o) => o.offsetId === ref.offsetId) : null;
    const claims = (run.claims || []).slice(0, 4);
    const top3 = ranking.slice(0, 3);
    const maxScore = Math.max(...ranking.map((r) => r.rawScore || 0), 1e-9);
    const runnerUp = ranking.find((r) => r.offsetId !== rec.offsetId);
    const dq = dataQuality();

    mount(right,
      h('section', { class: 'rec', 'aria-labelledby': 'rec-h' },
        h('div', { style: { display: 'flex', justifyContent: 'space-between', alignItems: 'center' } },
          h('h2', { class: 'label', id: 'rec-h' }, 'Recommended offset'),
          drawerMq.matches ? iconButton('close', 'Close panel', { onClick: toggleDrawer }) : null),
        h('div', { class: 'rec__hz' }, hz(recOff?.hz)),
        recOff?.hz == null ? h('p', { class: 'small', style: { color: 'var(--warning)' } }, 'Hz unknown until the offset mapping is reviewed.') : null,
        h('div', { class: 'rec__sub' }, rr ? `Rank ${rr.rank} of ${ranking.length}` : 'Not ranked', ' · ', h('span', { class: 'mono', title: run.runId }, shortUid(run.runId))),
        h('dl', { class: 'kv' },
          rr ? [h('dt', null, defined('Composite score', rr.scoreDefinition)), h('dd', { class: 'mono' }, num(rr.rawScore, 3))] : null,
          rec.marginScore != null ? [h('dt', null, defined('Margin score', rec.marginDefinition)), h('dd', null, h('span', { class: 'mono' }, num(rec.marginScore, 3)), ` (${rec.marginLabel}${rec.marginBasis ? `; ${rec.marginBasis}` : ''})`)] : null,
          h('dt', null, 'Verdict'), h('dd', null, verdictMark(run.verdicts?.[rec.offsetId]?.verdict)),
          ref ? [h('dt', null, defined('Reference', 'Radiographer-selected offset from the cohort manifest. Shown for research review; it is not used by the model.')),
            h('dd', null, h('span', { class: 'mono' }, hz(refOff?.hz ?? ref.hz)), refOff?.offsetId === rec.offsetId ? ' (matches)' : refOff ? ` (${Math.abs((refOff.hz ?? ref.hz) - (recOff?.hz ?? NaN)) || '?'} Hz apart)` : '')] : null),
        h('p', { class: 'small muted' }, rec.reason)),
      h('section', { class: 'rec', 'aria-labelledby': 'why-h' },
        h('h2', { class: 'label', id: 'why-h' }, 'Why this offset?'),
        h('ul', { class: 'why' }, claims.map((c) => h('li', null, icon(c.state, { size: 16, cls: `state--${c.state}` }),
          h('div', null, h('a', { href: `#/studies/${study.id}/evidence?claim=${c.claimId}` }, c.text), h('div', null, evidenceState(c.state)))))),
        h('p', { class: 'legend-note' }, 'Findings are computed from saved run outputs. Each links to its evidence.')),
      top3.length ? h('section', { class: 'rec', 'aria-labelledby': 'alt-h' },
        h('h2', { class: 'label', id: 'alt-h' }, 'Top alternatives'),
        h('ol', { class: 'alts' }, top3.map((r) => {
          const o = byId.get(r.offsetId);
          return h('li', { class: r.offsetId === rec.offsetId ? 'is-rec' : '' },
            h('span', { class: 'mono muted' }, `#${r.rank}`),
            h('button', { type: 'button', class: 'btn btn--ghost btn--sm mono', style: { justifyContent: 'flex-start', padding: '0 4px' }, onclick: () => select(r.offsetId, { announceIt: true }), 'aria-label': `Show ${hz(o?.hz)}` }, hz(o?.hz)),
            h('span', { class: 'bar', 'aria-hidden': 'true' }, h('i', { style: { width: `${(r.rawScore / maxScore) * 100}%` } })),
            h('span', { class: 'mono small' }, num(r.rawScore, 3)));
        })),
        h('p', { class: 'legend-note' }, 'Bars show composite score relative to the top score in this run.')) : null,
      h('section', { class: 'rec', 'aria-labelledby': 'dq-h' },
        h('h2', { class: 'label', id: 'dq-h' }, 'Data quality'),
        h('ul', { class: 'dq' }, dq.map(([kind, text]) => h('li', null, icon(kind, { size: 16, cls: `state--${kind}` }), h('span', null, text))))),
      h('section', { class: 'rec' },
        h('div', { class: 'rec__actions' },
          h('a', { class: 'btn btn--primary btn--sm', href: `#/studies/${study.id}/evidence` }, icon('evidence', { size: 16 }), 'Inspect evidence'),
          button('Compare runner-up', {
            size: 'sm', iconName: 'compare', disabled: !runnerUp || small.matches,
            title: small.matches ? 'Comparison needs a wider screen.' : null,
            onClick: () => { s.selected = rec.offsetId; s.compareWith = runnerUp.offsetId; renderAll(); announce(`Comparing ${hz(recOff?.hz)} with ${hz(byId.get(runnerUp.offsetId)?.hz)}`); },
          })),
        h('details', null, h('summary', { class: 'small' }, 'Run details'),
          h('dl', { class: 'kv', style: { marginTop: '8px' } },
            h('dt', null, 'Run ID'), h('dd', { class: 'mono' }, run.runId),
            h('dt', null, 'Completed'), h('dd', null, when(run.completedAt)),
            Object.entries(run.modelVersions || {}).map(([k, v]) => [h('dt', null, k), h('dd', null, v)]),
            (run.stageStatus || []).map((st) => [h('dt', null, st.stage), h('dd', null, statusTag(st.status === 'warning' ? 'warning' : st.status))])))));
  }

  function dataQuality() {
    const out = [];
    const missing = study.offsets.filter((o) => o.availability !== 'available').length;
    if (missing) out.push(['warning', `${missing} offset${missing > 1 ? 's' : ''} without an image.`]);
    if (study.offsets.some((o) => o.hz == null)) out.push(['warning', 'Offset Hz unknown: mapping needs review.']);
    const seg = run.evidence?.find((e) => e.evidenceId === 'seg');
    if (seg) out.push([seg.state === 'supported' ? 'supported' : 'uncertain', `Segmentation: ${seg.value}${seg.qualityFlags?.[0] ? `. ${seg.qualityFlags[0]}` : ''}`]);
    if (run.agreement) out.push([run.agreement === 'full' ? 'supported' : 'contradictory', `Tool agreement: ${run.agreement}${run.disagreements?.length ? ` (${run.disagreements.length} disagreement${run.disagreements.length > 1 ? 's' : ''})` : ''}.`]);
    if (run.narrativeAudit?.length) out.push(['uncertain', `Narrative audit: ${run.narrativeAudit.length} statement${run.narrativeAudit.length > 1 ? 's' : ''} contradict the recommendation.`]);
    for (const w of run.warnings || []) out.push(['warning', w.message]);
    out.push([canLink ? 'supported' : 'uncertain', canLink ? 'All offsets share position, orientation and matrix.' : 'Offsets differ in geometry; comparison is unlinked.']);
    return out;
  }

  // ------------------------------------------------------------ toolbar
  function renderTools() {
    const img = vpA.img;
    const frames = img?.frames || 1;
    const single = frames <= 1;
    const cineWhy = 'Single-frame acquisition: each offset is one image (one trigger time), so there is no cine to play.';
    const seg = (t, label, ic) => h('button', { type: 'button', 'aria-pressed': String(s.tool === t), title: `${label} tool`, onclick: () => setTool(t) }, icon(ic, { size: 16 }), h('span', { class: 'sr' }, label));
    mount(tools,
      h('div', { class: 'cine', title: single ? cineWhy : null },
        iconButton('play', 'Play cine', { disabled: single, title: single ? cineWhy : 'Play' }),
        h('label', { class: 'sr', for: 'frame-slider' }, 'Frame'),
        h('input', { id: 'frame-slider', type: 'range', min: 1, max: frames, value: 1, disabled: single, 'aria-valuetext': `Frame 1 of ${frames}` }),
        h('span', { class: 'mono' }, `1/${frames}`),
        h('label', { class: 'adv', style: { display: 'inline-flex', gap: '4px', alignItems: 'center' } }, 'FPS',
          h('select', { disabled: single, 'aria-label': 'Playback frames per second', style: { height: '30px' }, onchange: (e) => setPref('fps', +e.target.value) },
            [6, 12, 24, 30].map((f) => h('option', { value: f, selected: f === getPref('fps') }, f))))),
      h('span', { class: 'sep' }),
      h('div', { class: 'seg', role: 'group', 'aria-label': 'Pointer tool' }, seg('pan', 'Pan', 'pan'), seg('wl', 'Window/level', 'contrast'), seg('zoom', 'Zoom', 'zoom')),
      iconButton('zoom', 'Zoom in', { onClick: () => vpA.zoomBy(1.25) }),
      iconButton('invert', 'Invert', { pressed: vpA.view.invert, onClick: () => { vpA.setView({ invert: !vpA.view.invert }); if (s.compareWith) vpB.setView({ invert: vpA.view.invert }, { silent: true }); renderTools(); } }),
      iconButton('reset', 'Reset view (0)', { onClick: () => { vpA.reset(); if (s.compareWith) vpB.reset(); } }),
      iconButton('overlay', 'Segmentation overlay', { disabled: true, title: 'Overlay unavailable: the segmentation mask was not saved with this run.' }),
      iconButton('fullscreen', 'Fullscreen viewer', { onClick: fullscreen }),
      h('span', { class: 'grow' }),
      s.compareWith ? [
        iconButton(s.link && canLink ? 'link' : 'unlink', s.link && canLink ? 'Unlink zoom and pan' : 'Link zoom and pan', {
          pressed: s.link && canLink, disabled: !canLink, title: canLink ? (s.link ? 'Zoom and pan linked' : 'Zoom and pan independent') : linkWhy,
          onClick: () => { s.link = !s.link; setPref('linkZoom', s.link); if (s.link) vpB.setView({ zoom: vpA.view.zoom, panX: vpA.view.panX, panY: vpA.view.panY }, { silent: true }); renderTools(); announce(s.link ? 'Zoom and pan linked' : 'Zoom and pan unlinked'); },
        }),
        iconButton('swap', 'Swap sides', { onClick: () => { [s.selected, s.compareWith] = [s.compareWith, s.selected]; renderAll(); announce('Sides swapped'); } }),
        h('div', { class: 'seg adv', role: 'group', 'aria-label': 'Comparison view', title: diffWhy },
          h('button', { type: 'button', 'aria-pressed': 'true' }, 'Side by side'),
          h('button', { type: 'button', disabled: true, title: diffWhy }, 'Swipe'),
          h('button', { type: 'button', disabled: true, title: diffWhy }, 'Difference')),
      ] : null,
      iconButton('camera', 'Capture to report', { disabled: !vpA.img, onClick: capture }));
  }

  function setTool(t) { s.tool = t; vpA.setTool(t); vpB.setTool(t); renderTools(); }

  function capture() {
    const items = [s.selected, s.compareWith].filter(Boolean).map((id) => ({ offsetId: id, hz: byId.get(id)?.hz, view: (id === s.selected ? vpA : vpB).getView() }));
    items.forEach((c) => addCapture(study.id, c));
    announce(`${items.length === 2 ? 'Two frames' : 'Frame'} captured to report (${getCaptures(study.id).length} total)`);
    const n = h('div', { class: 'notice', role: 'status', style: { position: 'fixed', right: '16px', bottom: '16px', zIndex: 50, maxWidth: '340px' } },
      icon('camera'), h('div', { class: 'notice__body' }, h('strong', null, 'Captured to report'), h('span', null, `${items.map((i) => hz(i.hz)).join(' and ')} with current view. `, h('a', { href: `#/reports/${study.id}` }, 'Open report'))));
    document.body.append(n);
    setTimeout(() => n.remove(), 4000);
  }

  function fullscreen() {
    if (document.fullscreenElement) document.exitFullscreen();
    else center.requestFullscreen?.().catch(() => announce('Fullscreen not available'));
  }

  // ------------------------------------------------------------ viewer stage
  function renderStage() {
    const cell = (vp, id, role) => {
      const o = byId.get(id);
      const head = h('div', { class: 'vcell__head' },
        h('span', { class: 'label' }, role),
        role === 'Comparison'
          ? h('select', { 'aria-label': 'Comparison offset', onchange: (e) => { s.compareWith = e.target.value; renderAll(); } },
            study.offsets.filter((x) => x.offsetId !== s.selected).map((x) => h('option', { value: x.offsetId, selected: x.offsetId === id }, `${hz(x.hz)}${x.offsetId === recId ? ' (recommended)' : ''}`)))
          : h('strong', { class: 'mono' }, hz(o?.hz)),
        o?.offsetId === recId ? h('span', { class: 'film__rec' }, 'Recommended') : null,
        h('span', { class: 'grow' }),
        role === 'Comparison' ? iconButton('close', 'Close comparison', { onClick: () => { s.compareWith = null; renderAll(); announce('Comparison closed'); } }) : null);
      return h('div', { class: 'vcell' }, s.compareWith ? head : null, vp.el);
    };
    stage.classList.toggle('is-two', !!s.compareWith);
    mount(stage, cell(vpA, s.selected, 'Primary'), s.compareWith ? cell(vpB, s.compareWith, 'Comparison') : null);
    vpA.setTool(s.tool); vpB.setTool(s.tool);
  }

  async function loadImages() {
    const a = vpA.setOffset(study, byId.get(s.selected));
    const b = s.compareWith ? vpB.setOffset(study, byId.get(s.compareWith)) : null;
    await Promise.all([a, b]);
    if (s.compareWith && s.link && canLink) vpB.setView({ zoom: vpA.view.zoom, panX: vpA.view.panX, panY: vpA.view.panY }, { silent: true });
    renderTools();
    updateProv();
  }

  function updateProv() {
    const o = byId.get(s.selected);
    const img = vpA.img;
    const st = vpA.state;
    mount(prov,
      h('span', null, 'Offset ', h('b', null, hz(o?.hz)), ` (${o?.hzSource || 'unknown'})`),
      h('span', null, 'Instance ', h('b', null, o?.instanceNumber ?? '—')),
      h('span', null, 'Frame ', h('b', null, img ? `1/${img.frames}` : '—')),
      h('span', null, 'File ', h('b', null, o?.fileName || '—')),
      h('span', { class: 'hide-sm' }, 'Series ', h('b', { title: o?.seriesIds?.[0] }, shortUid(o?.seriesIds?.[0]))),
      h('span', { class: 'hide-sm' }, 'Syntax ', h('b', null, TRANSFER_SYNTAX[o?.transferSyntax] || o?.transferSyntax || '—')),
      h('span', null, 'State ', h('b', null, st)));
  }

  // ------------------------------------------------------------ filmstrip
  function renderFilm() { film.render(study, { selected: s.selected, compareWith: s.compareWith, sort: s.sort }); }

  // ------------------------------------------------------------ selection
  function select(id, { announceIt = false } = {}) {
    if (!byId.has(id)) return;
    if (id === s.compareWith) s.compareWith = s.selected; // keep two distinct offsets
    s.selected = id;
    setQuery({ offset: id, compare: s.compareWith });
    renderLeft(); renderFilm(); renderStage(); loadImages();
    if (announceIt) {
      const o = byId.get(id), r = rankOf(study, id);
      announce(`Offset ${hz(o.hz)}${r ? `, rank ${r.rank} of ${ranking.length}` : ''}${id === recId ? ', recommended' : ''}, selected`);
    }
  }

  function toggleCompare() {
    if (small.matches) return;
    if (s.compareWith) s.compareWith = null;
    else {
      const alt = ranking.find((r) => r.offsetId !== s.selected && byId.get(r.offsetId)?.availability === 'available')?.offsetId
        || study.offsets.find((o) => o.offsetId !== s.selected)?.offsetId;
      s.compareWith = alt || null;
    }
    renderAll();
    announce(s.compareWith ? `Comparing with ${hz(byId.get(s.compareWith).hz)}` : 'Comparison closed');
  }

  function toggleDrawer() {
    const open = !right.classList.contains('is-open');
    right.classList.toggle('is-open', open);
    $('.drawer-toggle')?.setAttribute('aria-expanded', String(open));
    renderRight();
    if (open) right.querySelector('button, a')?.focus();
  }

  function renderAll() {
    if (small.matches && s.compareWith) s.compareWith = null;
    setQuery({ offset: s.selected, compare: s.compareWith, sort: s.sort === 'hz' ? null : s.sort });
    top(); renderBanner(); renderLeft(); renderRight(); renderStage(); renderFilm(); renderTools(); loadImages();
  }

  // ------------------------------------------------------------ resizable panes
  function gutter(side) {
    const el = h('div', {
      class: 'gutter', 'data-side': side, role: 'separator', tabindex: '0', 'aria-orientation': 'vertical',
      'aria-label': side === 'l' ? 'Resize offsets pane' : 'Resize evidence panel', 'aria-valuemin': side === 'l' ? 180 : 260, 'aria-valuemax': side === 'l' ? 360 : 440,
    });
    const key = side === 'l' ? 'paneLeft' : 'paneRight';
    const clamp = (v) => Math.round(Math.min(side === 'l' ? 360 : 440, Math.max(side === 'l' ? 180 : 260, v)));
    el.addEventListener('pointerdown', (e) => {
      el.setPointerCapture(e.pointerId);
      const x0 = e.clientX, w0 = live[key] ?? getPref(key);
      const move = (ev) => { const d = ev.clientX - x0; setPane(key, clamp(side === 'l' ? w0 + d : w0 - d), false); };
      const up = () => { el.removeEventListener('pointermove', move); el.removeEventListener('pointerup', up); setPane(key, live[key], true); };
      el.addEventListener('pointermove', move);
      el.addEventListener('pointerup', up);
    });
    el.addEventListener('keydown', (e) => {
      const d = { ArrowLeft: -16, ArrowRight: 16 }[e.key];
      if (!d) return;
      e.preventDefault();
      setPane(key, clamp((live[key] ?? getPref(key)) + (side === 'l' ? d : -d)), true);
    });
    return el;
  }
  // During a drag only the CSS variable changes; the preference is written on release.
  function setPane(key, v, persist) {
    live[key] = v;
    grid.style.setProperty(key === 'paneLeft' ? '--pane-left' : '--pane-right', `${v}px`);
    (key === 'paneLeft' ? gl : gr).setAttribute('aria-valuenow', v);
    if (persist) setPref(key, v);
  }
  function applyPaneSizes() {
    setPane('paneLeft', getPref('paneLeft'), false);
    setPane('paneRight', getPref('paneRight'), false);
  }

  // ------------------------------------------------------------ keyboard
  const onKey = (e) => {
    if (isTyping(e) || e.ctrlKey || e.metaKey || e.altKey || dialogOpen()) return;
    const list = study.offsets;
    const i = list.findIndex((o) => o.offsetId === s.selected);
    const k = e.key;
    if (k === '[' || k === ']') { const j = Math.max(0, Math.min(list.length - 1, i + (k === ']' ? 1 : -1))); select(list[j].offsetId, { announceIt: true }); }
    else if (k === 'c') toggleCompare();
    else if (k === 'i') { vpA.setView({ invert: !vpA.view.invert }); renderTools(); }
    else if (k === 'r') { vpA.reset(); if (s.compareWith) vpB.reset(); }
    else if (k === 'f') fullscreen();
    else if (k === 'e') ctx.go(`/studies/${study.id}/evidence`);
    else if (k === 'p') setTool('pan');
    else if (k === 'w') setTool('wl');
    else if (k === 'z') setTool('zoom');
    else if (k === 'x') { if (study.run?.recommendation) select(study.run.recommendation.offsetId, { announceIt: true }); }
    else if (k === 'Escape' && right.classList.contains('is-open')) toggleDrawer();
    else return;
    e.preventDefault();
  };
  document.addEventListener('keydown', onKey);
  const onMq = () => renderAll();
  small.addEventListener('change', onMq);
  drawerMq.addEventListener('change', onMq);

  renderAll();

  return () => {
    document.removeEventListener('keydown', onKey);
    small.removeEventListener('change', onMq);
    drawerMq.removeEventListener('change', onMq);
    vpA.destroy(); vpB.destroy(); film.destroy();
    document.body.classList.remove('is-ws');
  };
}
