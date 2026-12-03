// /settings: preferences, shortcuts, limits, model and data status, diagnostics (spec 5.10).
import { h, mount, announce } from '../lib/dom.js';
import { getPref, setPref } from '../lib/prefs.js';
import { listStudies, network, lastError } from '../store.js';
import { SUPPORTED_SYNTAXES } from '../lib/dicom.js';
import { TRANSFER_SYNTAX, bytes } from '../lib/format.js';
import { dialog, statusTag, button } from '../components/ui.js';
import { DISCLAIMER } from './common.js';

export const SHORTCUTS = [
  ['Global', [['g then o / s / r / e', 'Go to Overview, Studies, Reports, Evaluation'], ['?', 'Show shortcuts']]],
  ['Viewer', [['[ and ]', 'Previous / next offset (acquisition order)'], ['x', 'Jump to recommended offset'], ['c', 'Toggle comparison'],
    ['p, w, z', 'Pan, window/level, zoom tool'], ['+ and −', 'Zoom (viewport focused)'], ['Arrow keys', 'Pan (viewport focused)'],
    ['0 or r', 'Reset view'], ['i', 'Invert'], ['f', 'Fullscreen'], ['e', 'Open evidence'], ['Shift + drag', 'Window/level with any tool']]],
  ['Filmstrip', [['← →, Home, End', 'Move focus between offsets'], ['Enter or Space', 'Select the focused offset']]],
];

export function shortcutList() {
  return SHORTCUTS.map(([group, rows]) => h('div', { style: { display: 'grid', gap: '8px' } }, h('h3', { class: 'label' }, group),
    h('dl', { class: 'keys' }, rows.map(([k, v]) => [h('dt', null, h('kbd', null, k)), h('dd', { style: { margin: 0 } }, v)]))));
}

export function showShortcuts() {
  dialog('Keyboard shortcuts', [h('p', { class: 'small muted' }, 'Single-key shortcuts are inactive while typing in a field.'), shortcutList()]);
}

export async function render(ctx) {
  const { main, setTop } = ctx;
  setTop({ crumbs: [{ label: 'Settings' }] });
  let lib = null;
  try { lib = await listStudies(); } catch { /* diagnostics shows the error */ }
  if (!ctx.isCurrent()) return;

  const radio = (name, key, opts, help) => h('fieldset', { style: { border: 0, padding: 0, margin: 0, display: 'grid', gap: '8px' } },
    h('legend', { style: { fontWeight: 600, marginBottom: '8px' } }, name),
    help ? h('p', { class: 'small muted' }, help) : null,
    h('div', { class: 'seg', role: 'group' }, opts.map(([v, t]) => h('button', { type: 'button', 'aria-pressed': String(getPref(key) === v), onclick: (e) => {
      setPref(key, v);
      [...e.currentTarget.parentNode.children].forEach((b) => b.setAttribute('aria-pressed', String(b === e.currentTarget)));
      announce(`${name}: ${t}`);
    } }, t))));

  const real = lib?.studies.filter((s) => s.source === 'real') || [];
  const err = lastError();

  mount(main, h('div', { class: 'page', style: { maxWidth: '960px' } },
    h('div', { class: 'page__head' }, h('div', null, h('h1', null, 'Settings'), h('p', null, 'Preferences are stored in this browser only. No DICOM data, identifiers or results are stored.'))),

    section('Display',
      radio('Interface theme', 'shellTheme', [['light', 'Light'], ['dark', 'Dark']], 'Applies to administrative screens. The image workstation is always dark so images are read against a consistent background.'),
      radio('Reduced motion', 'reducedMotion', [['system', 'Follow system'], ['on', 'On'], ['off', 'Off']])),

    section('Viewer',
      h('label', { style: { display: 'grid', gap: '6px', maxWidth: '320px' } }, h('span', { style: { fontWeight: 600 } }, 'Cine playback speed'),
        h('select', { onchange: (e) => setPref('fps', +e.target.value) }, [6, 12, 24, 30].map((f) => h('option', { value: f, selected: getPref('fps') === f }, `${f} frames per second`))),
        h('span', { class: 'small muted' }, 'Used for multi-frame series. The cohort series are single-frame, so playback is disabled there.')),
      radio('Filmstrip order', 'filmSort', [['hz', 'Frequency'], ['rank', 'Model rank'], ['acquisition', 'Acquisition']]),
      radio('Link zoom and pan in comparison', 'linkZoom', [[true, 'Linked'], [false, 'Independent']], 'Only applied when the two offsets share matrix, position and orientation.'),
      h('div', null, button('Reset pane sizes', { size: 'sm', onClick: () => { setPref('paneLeft', 240); setPref('paneRight', 320); announce('Pane sizes reset'); } }))),

    section('Keyboard shortcuts', shortcutList()),

    section('Limits',
      h('dl', { class: 'kv' },
        h('dt', null, 'Import'), h('dd', null, `Up to 64 files, ${bytes(8 * 1024 * 1024)} each, one series per study`),
        h('dt', null, 'Transfer syntaxes'), h('dd', null, SUPPORTED_SYNTAXES.map((x) => TRANSFER_SYNTAX[x]).join(', '), '. Compressed DICOM is rejected with a message.'),
        h('dt', null, 'Images'), h('dd', null, 'Monochrome, 8 or 16 bit. Colour images are rejected.'),
        h('dt', null, 'Image cache'), h('dd', null, '80 decoded images in memory, least recently used evicted'),
        h('dt', null, 'Analysis'), h('dd', null, 'Runs offline in the Python pipeline; this interface reads saved outputs.'))),

    section('Model and data status',
      h('div', { class: 'tablewrap' }, h('table', { class: 't' },
        h('thead', null, h('tr', null, h('th', null, 'Component'), h('th', null, 'Version'), h('th', null, 'Status'))),
        h('tbody', null, [
          ['Offset selector', 'Exp 10 fused selector (frozen in Exp 11)', 'ok', 'Outputs present'],
          ['Neural ranker', 'Exp 5 DINOv2-L stack transformer (LOOCV scores)', 'ok', 'Scores present'],
          ['Segmentation', 'U-Net checkpoint missing at run time', 'warning', 'Intensity fallback used'],
          ['Vision-language model', 'Qwen2-VL-2B-Instruct', 'ok', 'Advisory; zero weight'],
          ['Narrative', 'stage_b_narrative module', 'warning', 'Audit flags contradictions'],
          ['Live inference endpoint', 'None configured', 'not-run', 'Not connected'],
        ].map(([a, b, k, t]) => h('tr', null, h('th', { scope: 'row' }, a), h('td', null, b), h('td', null, statusTag(k, t)))))))),

    section('Diagnostics',
      h('dl', { class: 'kv' },
        h('dt', null, 'Network'), h('dd', null, network() === 'online' ? 'Online' : 'Offline'),
        h('dt', null, 'Fixtures'), h('dd', null, lib ? `${real.length} real studies, run ${lib.meta.runId}` : 'Not loaded'),
        h('dt', null, 'Session imports'), h('dd', null, `${lib?.studies.filter((s) => s.source === 'session').length ?? 0} (memory only)`),
        h('dt', null, 'Last data error'), h('dd', null, err ? `${err.message.replace(/(?:[A-Za-z]:)?[\\/][^\s:]+/g, '[path]')} at ${err.at}` : 'None'),
        h('dt', null, 'Browser'), h('dd', null, `${window.devicePixelRatio}× pixel ratio, ${window.innerWidth}×${window.innerHeight} viewport`),
        h('dt', null, 'Analytics'), h('dd', null, 'None. No telemetry is sent.'))),

    h('p', { class: 'small muted' }, DISCLAIMER)));
}

function section(title, ...kids) {
  return h('section', { class: 'panel' }, h('div', { class: 'panel__head' }, h('h2', null, title)), h('div', { class: 'panel__body', style: { display: 'grid', gap: '20px' } }, kids));
}
