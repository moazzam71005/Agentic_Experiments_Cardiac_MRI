// Data access: the static fixture index, per-study fixtures, the synthetic demo,
// and studies imported into this browser session (kept in memory only).
import { validateStudy } from './contracts.js';
import { demoStudy, DEMO_ID } from './demo.js';

const state = {
  index: null,          // promise of {meta, studies[]}
  studies: new Map(),   // id → promise of Study
  session: new Map(),   // id → Study (imported this session; never persisted)
  evaluation: null,
  lastError: null,
  network: navigator.onLine ? 'online' : 'offline',
};

window.addEventListener('online', () => { state.network = 'online'; document.dispatchEvent(new CustomEvent('network')); });
window.addEventListener('offline', () => { state.network = 'offline'; document.dispatchEvent(new CustomEvent('network')); });

export const network = () => state.network;
export const lastError = () => state.lastError;

async function getJSON(url) {
  try {
    const r = await fetch(url);
    if (!r.ok) throw new Error(`${url}: HTTP ${r.status}`);
    return await r.json();
  } catch (e) {
    state.lastError = { at: new Date().toISOString(), message: e.message };
    throw e;
  }
}

/** Library rows: real fixtures + session imports + the demo (always labelled). */
export async function listStudies() {
  state.index ||= getJSON('data/index.json').catch((e) => { state.index = null; throw e; });
  const idx = await state.index;
  const session = [...state.session.values()].map(summarise);
  const demo = summarise(getDemo());
  return { meta: idx.meta, studies: [...idx.studies, ...session, demo] };
}

function summarise(s) {
  const rec = s.run?.recommendation ? s.offsets.find((o) => o.offsetId === s.run.recommendation.offsetId) : null;
  return {
    id: s.id, source: s.source, anonymizedLabel: s.anonymizedLabel, metadataStatus: s.metadataStatus,
    warningCount: s.importWarnings.length, offsetCount: s.offsets.length, stepHz: s.manifest?.stepHz ?? null,
    analysisState: s.run?.state ?? 'not-run', runId: s.run?.runId ?? null, recommendedHz: rec ? rec.hz : null,
    recommendedOffsetId: rec?.offsetId ?? null, marginLabel: s.run?.recommendation?.marginLabel ?? null,
    updatedAt: s.run?.completedAt ?? s.importedAt ?? null, bytes: s.offsets.reduce((a, o) => a + (o.bytes || 0), 0) || null,
  };
}

let demo = null;
function getDemo() { return (demo ||= validateStudy(demoStudy())); }

/** One study, validated against the contract. Rejects with a clear error if absent. */
export function getStudy(id) {
  if (id === DEMO_ID) return Promise.resolve(getDemo());
  if (state.session.has(id)) return Promise.resolve(state.session.get(id));
  if (!/^[\w-]+$/.test(id)) return Promise.reject(new Error('Invalid study id.'));
  if (!state.studies.has(id)) {
    const p = getJSON(`data/studies/${id}.json`).then(validateStudy);
    p.catch(() => state.studies.delete(id));
    state.studies.set(id, p);
  }
  return state.studies.get(id);
}

export function addSessionStudy(study) {
  validateStudy(study);
  state.session.set(study.id, study);
}

export function getEvaluation() {
  state.evaluation ||= getJSON('data/evaluation.json').catch((e) => { state.evaluation = null; throw e; });
  return state.evaluation;
}

// Frames captured to the report during this session (offset + view state, not pixels).
const captures = new Map();
export const getCaptures = (id) => captures.get(id) || [];
export function addCapture(id, cap) {
  const list = captures.get(id) || [];
  list.push({ ...cap, capturedAt: new Date().toISOString() });
  captures.set(id, list);
}
export function removeCapture(id, i) {
  const list = captures.get(id) || [];
  list.splice(i, 1);
}

// Offset-mapping decisions made in this session (spec: ambiguous mappings need a
// person's choice). Kept in memory only; the fixture on disk is never changed.
const mappings = new Map(); // studyId → 'fileOrder' | 'instanceNumber'
export const getMapping = (id) => mappings.get(id) || null;
export function setMapping(id, choice) {
  if (choice) mappings.set(id, choice); else mappings.delete(id);
}

/** Study with any session mapping applied: Hz filled from the chosen candidate, hzSource 'manual'. */
export function withMapping(study) {
  const choice = mappings.get(study.id);
  if (!choice || !study.offsets.some((o) => o.hzCandidates)) return study;
  const offsets = study.offsets.map((o) => (o.hzCandidates ? { ...o, hz: o.hzCandidates[choice], hzSource: 'manual' } : o));
  return { ...study, offsets, mappingChoice: choice };
}
