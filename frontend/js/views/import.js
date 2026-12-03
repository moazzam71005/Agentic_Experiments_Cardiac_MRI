// /studies/import: five-step import wizard (spec 5.2). Files are parsed in the browser
// and kept in memory for this session only. Nothing is uploaded or written to storage.
import { h, mount, announce } from '../lib/dom.js';
import { icon } from '../lib/icons.js';
import { hz, bytes, uid as shortUid, TRANSFER_SYNTAX } from '../lib/format.js';
import { parseDicom, putImage, SUPPORTED_SYNTAXES } from '../lib/dicom.js';
import { addSessionStudy } from '../store.js';
import { button, notice, statusTag } from '../components/ui.js';

const STEPS = ['Select files', 'Validate', 'Map offsets', 'Review', 'Open'];
const MAX_FILES = 64;
const MAX_BYTES = 8 * 1024 * 1024;
let sessionCount = 0;

export async function render(ctx) {
  const { main, setTop } = ctx;
  setTop({ crumbs: [{ label: 'Studies', href: '#/studies' }, { label: 'Import' }] });
  const w = { step: 0, files: [], parsed: [], min: -150, step_: 25, order: 'instance', label: '' };
  const body = h('div', { style: { display: 'grid', gap: '16px' } });
  const stepper = h('ol', { class: 'steps', 'aria-label': 'Import progress' });
  mount(main, h('div', { class: 'page', style: { maxWidth: '960px' } },
    h('div', { class: 'page__head' }, h('div', null, h('h1', null, 'Import study'),
      h('p', null, 'Add one frequency-scout series as DICOM files. Files are read in this browser tab only and are discarded when it closes.'))),
    stepper, body));

  function go(n) {
    w.step = n;
    mount(stepper, STEPS.map((t, i) => h('li', { 'aria-current': i === n ? 'step' : null, class: i < n ? 'is-done' : '' },
      h('span', { class: 'n' }, i < n ? '✓' : i + 1), h('span', null, t), i === n ? h('span', { class: 'sr' }, '(current step)') : null)));
    [select, validate, mapping, review, open][n]();
    body.querySelector('h2')?.focus();
    announce(`Step ${n + 1} of 5: ${STEPS[n]}`);
  }
  const nav = (back, next, nextLabel = 'Continue', disabled = false) => h('div', { class: 'toolbar' },
    back != null ? button('Back', { onClick: () => go(back) }) : null, h('span', { class: 'grow' }),
    next != null ? button(nextLabel, { variant: 'primary', disabled, onClick: () => go(next) }) : null);

  // 1 ---------------------------------------------------------------------
  function select() {
    const input = h('input', { type: 'file', multiple: true, accept: '.dcm,application/dicom', class: 'sr', id: 'files', onchange: (e) => take(e.target.files) });
    const drop = h('div', { class: 'drop', ondragover: (e) => { e.preventDefault(); drop.classList.add('is-over'); }, ondragleave: () => drop.classList.remove('is-over'),
      ondrop: (e) => { e.preventDefault(); drop.classList.remove('is-over'); take(e.dataTransfer.files); } },
      icon('upload', { size: 24 }),
      h('strong', null, 'Drop DICOM files here'),
      h('span', { class: 'small muted' }, `One file per offset, one series. Up to ${MAX_FILES} files, ${bytes(MAX_BYTES)} each. Supported: ${SUPPORTED_SYNTAXES.map((x) => TRANSFER_SYNTAX[x]).join(', ')}.`),
      h('label', { class: 'btn', for: 'files' }, 'Choose files'), input);
    mount(body, h('h2', { tabindex: '-1', class: 'sr' }, 'Select files'), drop,
      w.files.length ? h('p', { class: 'small' }, `${w.files.length} file${w.files.length > 1 ? 's' : ''} selected (${bytes(w.files.reduce((a, f) => a + f.size, 0))}).`) : null,
      notice('info', 'Privacy', 'Pixel data and headers stay in this tab. Patient name, ID and dates are not read or shown. Nothing is stored in browser storage.'),
      nav(null, 1, 'Validate files', !w.files.length));
  }
  function take(list) {
    w.files = [...list].slice(0, MAX_FILES);
    select();
  }

  // 2 ---------------------------------------------------------------------
  async function validate() {
    mount(body, h('h2', { tabindex: '-1' }, 'Validating…'), h('div', { role: 'status', class: 'small muted' }, `Reading ${w.files.length} files`));
    w.parsed = [];
    for (const f of w.files) {
      if (f.size > MAX_BYTES) { w.parsed.push({ name: f.name, size: f.size, error: `Larger than ${bytes(MAX_BYTES)}` }); continue; }
      try {
        const img = parseDicom(await f.arrayBuffer());
        w.parsed.push({ name: f.name, size: f.size, img });
      } catch (e) {
        w.parsed.push({ name: f.name, size: f.size, error: messageFor(e) });
      }
    }
    const ok = w.parsed.filter((p) => p.img);
    const series = new Set(ok.map((p) => p.img.seriesUid));
    const matrices = new Set(ok.map((p) => `${p.img.rows}x${p.img.cols}`));
    const issues = [];
    if (series.size > 1) issues.push(['blocking', `Files come from ${series.size} different series. Import one series at a time.`]);
    if (matrices.size > 1) issues.push(['warning', 'Image matrices differ between files; comparison will not be linked.']);
    if (ok.some((p) => p.img.frames > 1)) issues.push(['info', 'Multi-frame files found: frames are shown as a cine.']);
    w.blocking = !ok.length || series.size > 1;
    mount(body, h('h2', { tabindex: '-1' }, 'Validation'),
      issues.map(([k, t]) => notice(k, k === 'blocking' ? 'Cannot continue' : k === 'warning' ? 'Warning' : 'Note', t)),
      h('div', { class: 'tablewrap' }, h('table', { class: 't' },
        h('thead', null, h('tr', null, h('th', null, 'File'), h('th', { class: 'num' }, 'Size'), h('th', { class: 'num' }, 'Instance'), h('th', null, 'Matrix'), h('th', null, 'Result'))),
        h('tbody', null, w.parsed.map((p) => h('tr', null, h('td', { class: 'mono' }, p.name), h('td', { class: 'num' }, bytes(p.size)),
          h('td', { class: 'num' }, p.img?.instanceNumber ?? '—'), h('td', { class: 'mono' }, p.img ? `${p.img.cols}×${p.img.rows}` : '—'),
          h('td', null, p.img ? statusTag('ok', 'Readable') : statusTag('failed', p.error))))))),
      nav(0, 2, 'Map offsets', w.blocking));
  }
  function messageFor(e) {
    return { 'invalid-dicom': 'Not a DICOM file', 'unsupported-transfer-syntax': 'Compressed or unsupported encoding', 'missing-pixels': 'No pixel data', 'unsupported-color': 'Colour images not supported', 'unsupported-bits': 'Unsupported bit depth', truncated: 'File is truncated' }[e.code] || 'Could not be read';
  }

  // 3 ---------------------------------------------------------------------
  function ordered() {
    const ok = w.parsed.filter((p) => p.img);
    return w.order === 'instance' ? [...ok].sort((a, b) => (a.img.instanceNumber ?? 1e9) - (b.img.instanceNumber ?? 1e9)) : [...ok].sort((a, b) => a.name.localeCompare(b.name, undefined, { numeric: true }));
  }
  function mapping() {
    const ok = ordered();
    const inst = ok.map((p) => p.img.instanceNumber).filter((n) => n != null);
    const gaps = inst.length > 1 && Math.max(...inst) - Math.min(...inst) + 1 !== inst.length;
    const firstMissing = inst.length && Math.min(...inst) !== 1;
    const freqInHeader = ok.some((p) => p.img.imagingFrequency) && new Set(ok.map((p) => p.img.imagingFrequency)).size > 1;
    const table = h('div');
    const redraw = () => mount(table, h('div', { class: 'tablewrap' }, h('table', { class: 't' },
      h('thead', null, h('tr', null, h('th', { class: 'num' }, '#'), h('th', null, 'File'), h('th', { class: 'num' }, 'Instance'), h('th', { class: 'num' }, 'Offset'))),
      h('tbody', null, ordered().map((p, i) => h('tr', null, h('td', { class: 'num' }, i + 1), h('td', { class: 'mono' }, p.name),
        h('td', { class: 'num' }, p.img.instanceNumber ?? '—'), h('td', { class: 'num' }, hz(w.min + i * w.step_))))))));
    const field = (label, key) => h('label', { class: 'small', style: { display: 'grid', gap: '4px' } }, label,
      h('input', { type: 'number', value: w[key], step: 5, style: { width: '120px' }, oninput: (e) => { const v = Number(e.target.value); if (Number.isFinite(v)) { w[key] = v; redraw(); } } }));
    mount(body, h('h2', { tabindex: '-1' }, 'Map offsets'),
      notice('info', 'Offset frequency is not in these headers', freqInHeader ? 'Imaging frequency differs between files but is not a reliable offset label. Enter the protocol values.' : 'Enter the protocol minimum and step. Labels you enter are marked “manual” everywhere they appear.'),
      gaps || firstMissing ? notice('warning', 'Instance numbers have gaps', 'One or more images may be missing. Check that the first file really is the minimum offset; a gap shifts every label.') : null,
      h('div', { class: 'toolbar' }, field('Minimum offset (Hz)', 'min'), field('Step (Hz)', 'step_'),
        h('label', { class: 'small', style: { display: 'grid', gap: '4px' } }, 'Order by', h('select', { onchange: (e) => { w.order = e.target.value; redraw(); } },
          h('option', { value: 'instance', selected: w.order === 'instance' }, 'InstanceNumber'), h('option', { value: 'name', selected: w.order === 'name' }, 'File name')))),
      table, nav(1, 3, 'Review'));
    redraw();
  }

  // 4 ---------------------------------------------------------------------
  function review() {
    const ok = ordered();
    const first = ok[0].img;
    if (!w.label) w.label = `Imported study ${sessionCount + 1}`;
    mount(body, h('h2', { tabindex: '-1' }, 'Review'),
      h('dl', { class: 'kv panel panel__body' },
        h('dt', null, 'Label'), h('dd', null, h('input', { type: 'text', value: w.label, 'aria-label': 'Study label', oninput: (e) => { w.label = e.target.value.slice(0, 60); } })),
        h('dt', null, 'Offsets'), h('dd', { class: 'mono' }, `${ok.length} (${hz(w.min)} to ${hz(w.min + (ok.length - 1) * w.step_)}, step ${w.step_} Hz)`),
        h('dt', null, 'Series'), h('dd', { class: 'mono', title: first.seriesUid }, shortUid(first.seriesUid)),
        h('dt', null, 'Matrix'), h('dd', { class: 'mono' }, `${first.cols}×${first.rows}${first.pixelSpacing ? `, ${first.pixelSpacing[1]} mm` : ''}`),
        h('dt', null, 'Skipped'), h('dd', null, `${w.parsed.length - ok.length} unreadable file(s)`),
        h('dt', null, 'Analysis'), h('dd', null, 'Not run. The pipeline runs offline; this study opens for viewing and comparison only.')),
      notice('warning', 'Session only', 'This study is not saved. It is excluded from evaluation and disappears when the tab closes.'),
      nav(2, 4, 'Import and open'));
  }

  // 5 ---------------------------------------------------------------------
  function open() {
    const ok = ordered();
    const id = `S-${Date.now().toString(36)}`;
    sessionCount++;
    const offsets = ok.map((p, i) => {
      const url = `session://${id}/${i}`;
      putImage(url, p.img);
      return {
        offsetId: `o${i}`, hz: w.min + i * w.step_, hzSource: 'manual', hzCandidates: null, seriesIds: [p.img.seriesUid].filter(Boolean),
        frameCount: p.img.frames, availability: 'available', sortIndex: i, instanceNumber: p.img.instanceNumber, file: url, fileName: p.name,
        bytes: p.size, rows: p.img.rows, cols: p.img.cols, pixelSpacing: p.img.pixelSpacing, position: p.img.position, window: [p.img.window.center, p.img.window.width],
        transferSyntax: p.img.transferSyntax, triggerTime: p.img.triggerTime, cardiacImages: p.img.frames,
      };
    });
    const same = (f) => new Set(ok.map((p) => JSON.stringify(f(p.img)))).size === 1;
    const reg = { samePosition: same((i) => i.position), sameOrientation: same((i) => i.orientation), sameMatrix: same((i) => [i.rows, i.cols, i.pixelSpacing]) };
    reg.verified = reg.samePosition && reg.sameOrientation && reg.sameMatrix;
    const study = {
      id, source: 'session', anonymizedLabel: w.label || 'Imported study', metadataStatus: 'ok', importedAt: new Date().toISOString(),
      importWarnings: [], manifest: { minHz: w.min, stepHz: w.step_, maxHz: w.min + (ok.length - 1) * w.step_, expectedOffsets: ok.length, source: 'entered at import', rule: `${hz(w.min)} + ${w.step_} Hz × position (entered manually)` },
      series: [{ uid: ok[0].img.seriesUid, sequence: null, manufacturer: null, model: null, fieldT: null }],
      frequencyInDicom: false, offsets, registration: reg, reference: null, run: null,
    };
    addSessionStudy(study);
    mount(body, h('h2', { tabindex: '-1' }, 'Imported'), notice('info', `${study.anonymizedLabel} is ready`, `${offsets.length} offsets. No analysis run.`),
      h('div', { class: 'toolbar' }, h('a', { class: 'btn btn--primary', href: `#/studies/${id}/analyze` }, 'Open in viewer'), h('a', { class: 'btn', href: '#/studies' }, 'Back to library')));
  }

  go(0);
}
