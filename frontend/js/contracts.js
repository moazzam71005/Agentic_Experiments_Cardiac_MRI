// Frontend-facing view models (spec section 7) as JSDoc types plus runtime checks.
// The fixtures written by build_data.py and any future backend adapter must pass
// validateStudy() before a view sees them. Unknown values are null, never zero.

/**
 * @typedef {'synthetic'|'real'|'session'} DataOrigin
 * @typedef {'dicom'|'manifest'|'manual'|'unknown'} HzSource
 * @typedef {'supported'|'contradictory'|'uncertain'|'not-assessable'|'unavailable'} EvidenceState
 *
 * @typedef {Object} Offset
 * @property {string} offsetId          stable id, independent of Hz
 * @property {number|null} hz           null = unknown
 * @property {HzSource} hzSource
 * @property {{fileOrder:number,instanceNumber:number}|null} [hzCandidates]  competing mappings when ambiguous
 * @property {string[]} seriesIds
 * @property {number} frameCount
 * @property {'available'|'missing'|'corrupt'} availability
 * @property {number} sortIndex         acquisition order
 * @property {number|null} instanceNumber
 * @property {string|null} file         URL of the DICOM file
 *
 * @typedef {Object} RankEntry
 * @property {string} offsetId
 * @property {number} rank
 * @property {number|null} [rawScore]
 * @property {string} [scoreDefinition]
 * @property {number} [calibratedProbability]   absent: nothing here is calibrated
 *
 * @typedef {Object} Evidence
 * @property {string} evidenceId
 * @property {string} runId
 * @property {string|null} offsetId
 * @property {{instanceNumber:number, frame:number}|null} frameRef
 * @property {string} type
 * @property {string} label
 * @property {EvidenceState} state
 * @property {number|string|null} value
 * @property {string|null} unit
 * @property {string} tool
 * @property {string|null} modelVersion
 * @property {string|null} overlayRef     always null in the current runs (no saved masks)
 * @property {string[]} qualityFlags
 *
 * @typedef {Object} TraceEvent
 * @property {string} eventId
 * @property {string} stage
 * @property {string} toolName
 * @property {string} actionSummary
 * @property {string} startedAt
 * @property {string|null} finishedAt
 * @property {'running'|'skipped'|'failed'|'complete'|'warning'} status
 * @property {string[]} evidenceIds
 * @property {string[]} log
 *
 * @typedef {Object} AnalysisRun
 * @property {string} runId
 * @property {string} studyId
 * @property {'not-run'|'queued'|'running'|'partial'|'complete'|'failed'|'cancelled'} state
 * @property {RankEntry[]} ranking
 * @property {Evidence[]} evidence
 * @property {TraceEvent[]} trace
 *
 * @typedef {Object} Study
 * @property {string} id
 * @property {DataOrigin} source
 * @property {string} anonymizedLabel
 * @property {'ok'|'warning'|'needs-review'} metadataStatus
 * @property {{code:string, severity:'info'|'warning'|'blocking', message:string}[]} importWarnings
 * @property {Offset[]} offsets
 * @property {AnalysisRun|null} run
 */

export class ContractError extends Error {
  constructor(path, msg) { super(`${path}: ${msg}`); this.path = path; }
}

const ORIGINS = ['synthetic', 'real', 'session'];
const HZ_SOURCES = ['dicom', 'manifest', 'manual', 'unknown'];
const EVIDENCE_STATES = ['supported', 'contradictory', 'uncertain', 'not-assessable', 'unavailable'];
const RUN_STATES = ['not-run', 'queued', 'running', 'partial', 'complete', 'failed', 'cancelled'];

function need(cond, path, msg) { if (!cond) throw new ContractError(path, msg); }
const isNumOrNull = (v) => v === null || (typeof v === 'number' && Number.isFinite(v));

/** Validate and lightly normalise a study. Returns the same object. */
export function validateStudy(s) {
  need(s && typeof s.id === 'string', 'study.id', 'required string');
  need(ORIGINS.includes(s.source), `${s.id}.source`, `must be one of ${ORIGINS}`);
  need(Array.isArray(s.offsets), `${s.id}.offsets`, 'array required');
  const ids = new Set();
  s.offsets.forEach((o, i) => {
    const p = `${s.id}.offsets[${i}]`;
    need(typeof o.offsetId === 'string' && !ids.has(o.offsetId), `${p}.offsetId`, 'unique string required');
    ids.add(o.offsetId);
    need(isNumOrNull(o.hz), `${p}.hz`, 'number or null');
    need(HZ_SOURCES.includes(o.hzSource), `${p}.hzSource`, `must be one of ${HZ_SOURCES}`);
    need(o.hz !== null || o.hzSource === 'unknown', `${p}.hzSource`, 'null hz must have hzSource "unknown"');
    need(Number.isInteger(o.frameCount) && o.frameCount >= 0, `${p}.frameCount`, 'integer');
  });
  if (s.run) {
    const r = s.run;
    need(typeof r.runId === 'string', `${s.id}.run.runId`, 'required');
    need(RUN_STATES.includes(r.state), `${s.id}.run.state`, `must be one of ${RUN_STATES}`);
    (r.ranking || []).forEach((e, i) => {
      need(ids.has(e.offsetId), `${s.id}.run.ranking[${i}]`, `unknown offsetId ${e.offsetId}`);
      need(e.rawScore == null || typeof e.scoreDefinition === 'string', `${s.id}.run.ranking[${i}]`, 'a score needs its definition');
    });
    (r.evidence || []).forEach((e, i) => {
      need(EVIDENCE_STATES.includes(e.state), `${s.id}.run.evidence[${i}].state`, `must be one of ${EVIDENCE_STATES}`);
      need(e.offsetId == null || ids.has(e.offsetId), `${s.id}.run.evidence[${i}].offsetId`, `unknown offsetId ${e.offsetId}`);
    });
    (r.claims || []).forEach((c, i) => need(EVIDENCE_STATES.includes(c.state), `${s.id}.run.claims[${i}].state`, 'invalid state'));
  }
  return s;
}

/** Offsets in a chosen order. Ranking never overwrites Hz values. */
export function sortOffsets(study, mode) {
  const list = [...study.offsets];
  if (mode === 'rank' && study.run?.ranking?.length) {
    const rank = new Map(study.run.ranking.map((e) => [e.offsetId, e.rank]));
    return list.sort((a, b) => (rank.get(a.offsetId) ?? 1e9) - (rank.get(b.offsetId) ?? 1e9));
  }
  if (mode === 'hz') {
    return list.sort((a, b) => (a.hz ?? Infinity) - (b.hz ?? Infinity) || a.sortIndex - b.sortIndex);
  }
  return list.sort((a, b) => a.sortIndex - b.sortIndex);
}

export const rankOf = (study, offsetId) => study.run?.ranking?.find((e) => e.offsetId === offsetId) ?? null;

/** Evaluation must never count synthetic or session data. */
export const countsTowardEvaluation = (study) => study.source === 'real';
