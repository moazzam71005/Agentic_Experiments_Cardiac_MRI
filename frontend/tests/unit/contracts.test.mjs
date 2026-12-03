// Contract and demo rules from the spec: unknown Hz stays unknown, scores carry
// definitions, ranking never relabels Hz, synthetic data never counts toward evaluation.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync, readdirSync } from 'node:fs';
import { validateStudy, sortOffsets, countsTowardEvaluation, ContractError } from '../../js/contracts.js';
import { hz } from '../../js/lib/format.js';

const dir = new URL('../../data/studies/', import.meta.url);
const load = (f) => JSON.parse(readFileSync(new URL(f, dir)));
const all = readdirSync(dir).filter((f) => f.endsWith('.json')).map(load);

test('every fixture satisfies the study contract', () => {
  assert.equal(all.length, 26);
  for (const s of all) validateStudy(s);
});

test('unknown Hz is labelled unknown, never zero', () => {
  assert.equal(hz(null), 'unknown');
  assert.equal(hz(0), '0 Hz');
  assert.equal(hz(-50), '−50 Hz');
  const bve = load('Patient-BVE.json');
  assert.ok(bve.offsets.every((o) => o.hz === null && o.hzSource === 'unknown' && o.hzCandidates));
  assert.throws(() => validateStudy({ ...bve, offsets: [{ ...bve.offsets[0], hzSource: 'manifest' }] }), ContractError);
});

test('a score without its definition is rejected', () => {
  const s = structuredClone(load('Patient-MS.json'));
  delete s.run.ranking[0].scoreDefinition;
  assert.throws(() => validateStudy(s), /definition/);
});

test('sorting by rank changes order, not Hz labels', () => {
  const s = load('Patient-MS.json');
  const byHz = new Map(s.offsets.map((o) => [o.offsetId, o.hz]));
  const ranked = sortOffsets(s, 'rank');
  assert.equal(ranked[0].offsetId, s.run.recommendation.offsetId);
  for (const o of ranked) assert.equal(o.hz, byHz.get(o.offsetId));
  const hzs = sortOffsets(s, 'hz').map((o) => o.hz);
  assert.deepEqual(hzs, [...hzs].sort((a, b) => a - b));
});

test('only real studies count toward evaluation', () => {
  assert.equal(countsTowardEvaluation({ source: 'real' }), true);
  assert.equal(countsTowardEvaluation({ source: 'synthetic' }), false);
  assert.equal(countsTowardEvaluation({ source: 'session' }), false);
  const ev = JSON.parse(readFileSync(new URL('../../data/evaluation.json', import.meta.url)));
  assert.ok(ev.exp11.cases.every((c) => c.id.startsWith('Patient-')));
  assert.equal(ev.exp11.cases.length, ev.exp11.summary.n);
});

test('evaluation summary matches its cases', () => {
  const ev = JSON.parse(readFileSync(new URL('../../data/evaluation.json', import.meta.url)));
  const c = ev.exp11.cases;
  const pct = (n) => Math.round((n / c.length) * 1000) / 10;
  assert.equal(pct(c.filter((x) => x.outcome === 'exact').length), ev.exp11.summary.top1);
  assert.equal(pct(c.filter((x) => x.errorHz <= 25).length), ev.exp11.summary.within25);
});

test('no recommendation is labelled confidence', () => {
  for (const s of all) {
    const text = JSON.stringify(s.run.recommendation) + JSON.stringify(s.run.ranking.map((r) => r.scoreDefinition));
    assert.doesNotMatch(text, /"confidence/i);
  }
});
