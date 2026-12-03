// Deterministic synthetic demonstration study (spec 5.8). Every value here is
// generated, labelled synthetic, and excluded from evaluation. It includes one
// deliberate failure: an offset whose image file is missing.
import { putImage } from './lib/dicom.js';

export const DEMO_ID = 'DEMO-0001';
export const DEMO_RUN = 'demo-run-0001';
const N = 11, MIN = -125, STEP = 25, ROWS = 192, COLS = 192;
const MISSING = 9; // +100 Hz: deliberately unavailable
const SCORES = [0.18, 0.31, 0.52, 0.66, 0.74, 0.81, 0.77, 0.63, 0.49, null, 0.22];

/** Short-axis phantom: body ellipse, RV crescent, LV ring and pool, plus a dark band that moves with offset. */
function phantom(i) {
  const px = new Uint16Array(ROWS * COLS);
  let seed = 1234 + i * 97;
  const rnd = () => ((seed = (seed * 1103515245 + 12345) & 0x7fffffff) / 0x7fffffff);
  const bandX = 22 + i * 15; // sweeps left → right across the image
  for (let y = 0; y < ROWS; y++) {
    for (let x = 0; x < COLS; x++) {
      const nx = (x - 96) / 80, ny = (y - 100) / 64;
      let v = 40;
      if (nx * nx + ny * ny < 1) v = 260;
      const lx = x - 108, ly = y - 96, r = Math.hypot(lx, ly);
      if (r < 30) v = 420;            // myocardium
      if (r < 18) v = 820;            // LV blood pool
      const rx = (x - 70) / 16, ry = (y - 92) / 26;
      if (rx * rx + ry * ry < 1 && r >= 30) v = 700; // RV
      const d = Math.abs(x - bandX - (y - 96) * 0.25);
      if (d < 4 && v > 40) v *= 0.12;  // bSSFP null
      else if (d < 7 && v > 40) v *= 0.7;
      px[y * COLS + x] = Math.max(0, Math.round(v + (rnd() - 0.5) * 40));
    }
  }
  return px;
}

function demoImage(i) {
  return {
    transferSyntax: 'synthetic', modality: 'MR', seriesUid: 'synthetic.series.0001', instanceNumber: i + 1,
    position: [0, 0, 0], orientation: [1, 0, 0, 0, 1, 0], triggerTime: null, imagingFrequency: null,
    rows: ROWS, cols: COLS, frames: 1, pixelSpacing: [1.5, 1.5], bitsStored: 12, photometric: 'MONOCHROME2',
    slope: 1, intercept: 0, window: { center: 450, width: 900, source: 'dicom' }, range: [0, 900],
    pixels: [phantom(i)], synthetic: true,
  };
}

export function demoStudy() {
  const offsets = [];
  for (let i = 0; i < N; i++) {
    const url = `synthetic://${DEMO_ID}/${i}`;
    if (i !== MISSING) putImage(url, demoImage(i));
    offsets.push({
      offsetId: `o${i}`, hz: MIN + i * STEP, hzSource: 'manual', hzCandidates: null, seriesIds: ['synthetic.series.0001'],
      frameCount: 1, availability: i === MISSING ? 'missing' : 'available', sortIndex: i, instanceNumber: i + 1,
      file: i === MISSING ? null : url, fileName: i === MISSING ? null : `synthetic_${i + 1}.dcm`, bytes: null,
      rows: ROWS, cols: COLS, pixelSpacing: [1.5, 1.5], position: [0, 0, 0], window: [450, 900],
      transferSyntax: 'synthetic', triggerTime: null, cardiacImages: 1,
    });
  }
  const ranked = SCORES.map((s, i) => [i, s]).filter(([, s]) => s != null).sort((a, b) => b[1] - a[1]);
  const def = 'Synthetic demonstration score. Generated, not produced by any model.';
  const ranking = ranked.map(([i, s], r) => ({ offsetId: `o${i}`, rank: r + 1, rawScore: s, scoreDefinition: def }));
  const recId = ranking[0].offsetId;
  const ev = (id, o, label, value, unit, state, tool, flags = []) => ({
    evidenceId: id, runId: DEMO_RUN, offsetId: o, frameRef: o ? { instanceNumber: Number(o.slice(1)) + 1, frame: 1 } : null,
    type: 'synthetic', label, state, value, unit, tool, modelVersion: 'synthetic', overlayRef: null,
    uncertainty: null, citations: [], qualityFlags: flags, detail: 'Synthetic value for demonstration.',
  });
  const evidence = [];
  SCORES.forEach((s, i) => {
    if (s == null) return;
    evidence.push(ev(`bfm:o${i}`, `o${i}`, 'Banded fraction in myocardium (synthetic)', Math.round((1 - s) * 40 * 10) / 10, '%', 'supported', 'banding'));
  });
  evidence.push(ev('seg', null, 'Segmentation (synthetic)', 'not run', null, 'unavailable', 'segment', ['Demo study has no segmentation.']));
  const t0 = '2026-01-01T09:00:00.000';
  return {
    id: DEMO_ID, source: 'synthetic', anonymizedLabel: 'Synthetic demo study',
    metadataStatus: 'warning',
    importWarnings: [{ code: 'missing-offsets', severity: 'warning', message: 'Deliberate failure: the +100 Hz image is missing from this synthetic study.' }],
    manifest: { minHz: MIN, stepHz: STEP, maxHz: MIN + (N - 1) * STEP, expectedOffsets: N, source: 'demo.js', rule: 'Synthetic: −125 Hz + 25 Hz × position' },
    series: [{ uid: 'synthetic.series.0001', number: 1, manufacturer: null, model: null, fieldT: null, sequence: 'synthetic phantom',
      sliceThickness: null, tr: null, te: null, flip: null, bitsStored: 12, photometric: 'MONOCHROME2', imagingFrequencyMHz: null,
      rows: ROWS, cols: COLS, pixelSpacing: [1.5, 1.5], orientation: [1, 0, 0, 0, 1, 0], transferSyntax: 'synthetic', triggerTime: null, cardiacImages: 1, frames: 1 }],
    frequencyInDicom: false,
    offsets,
    registration: { samePosition: true, sameOrientation: true, sameMatrix: true, verified: true },
    reference: null,
    run: {
      runId: DEMO_RUN, studyId: DEMO_ID, state: 'partial', startedAt: t0, completedAt: '2026-01-01T09:00:04.000',
      modelVersions: { selector: 'synthetic', neural: 'synthetic', segmentation: 'not run', vlm: 'not run', narrative: 'not run' },
      stageStatus: [{ stage: 'Scoring (synthetic)', status: 'complete' }, { stage: 'Segmentation', status: 'skipped' }, { stage: 'Narrative', status: 'skipped' }],
      ranking,
      recommendation: { offsetId: recId, marginScore: null, marginLabel: null, marginBasis: null, marginDefinition: 'No margin score in the demo.', reason: 'Highest synthetic score.' },
      verdicts: Object.fromEntries(offsets.map((o, i) => [o.offsetId, { verdict: SCORES[i] == null ? null : SCORES[i] > 0.7 ? 'acceptable' : SCORES[i] > 0.45 ? 'suboptimal' : 'reject', reason: 'Synthetic verdict.', band: null, vlm: null }])),
      passband: { peak: recId, acceptable: ['o4', 'o5', 'o6'] },
      agreement: null, disagreements: [], warnings: [{ code: 'partial', severity: 'warning', message: 'Partial run: segmentation and narrative were not run for the demo.' }],
      evidence,
      claims: [
        { claimId: 'claim-banding', text: `Lowest synthetic banded fraction at ${MIN + Number(recId.slice(1)) * STEP > 0 ? '+' : ''}${MIN + Number(recId.slice(1)) * STEP} Hz.`, state: 'supported', evidenceIds: [`bfm:${recId}`], tool: 'banding', note: 'Synthetic.' },
        { claimId: 'claim-seg', text: 'Segmentation was not run for this study.', state: 'unavailable', evidenceIds: ['seg'], tool: 'segment', note: null },
        { claimId: 'claim-attention', text: 'Model attention map.', state: 'unavailable', evidenceIds: [], tool: 'neural', note: 'Not produced.' },
      ],
      trace: [
        { eventId: 'demo:1', stage: 'Load', toolName: 'loader', actionSummary: 'Load synthetic offsets', startedAt: t0, finishedAt: '2026-01-01T09:00:01.000', status: 'warning', evidenceIds: [], log: ['10 of 11 images present; +100 Hz missing (deliberate).'] },
        { eventId: 'demo:2', stage: 'Score', toolName: 'synthetic_scorer', actionSummary: 'Assign synthetic scores', startedAt: '2026-01-01T09:00:01.000', finishedAt: '2026-01-01T09:00:02.000', status: 'complete', evidenceIds: ['claim-banding'], log: [] },
        { eventId: 'demo:3', stage: 'Segment', toolName: 'segment', actionSummary: 'Segmentation', startedAt: '2026-01-01T09:00:02.000', finishedAt: null, status: 'skipped', evidenceIds: ['seg'], log: ['Not run in demo mode.'] },
      ],
      narrative: [], narrativeAudit: [],
      provenance: { outputs: 'js/demo.js', log: null, manifest: 'demo.js', dicom: 'generated in browser' },
    },
  };
}
