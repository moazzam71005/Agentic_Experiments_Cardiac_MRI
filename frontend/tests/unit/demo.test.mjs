import { test } from 'node:test';
import assert from 'node:assert/strict';
import { demoStudy, DEMO_ID } from '../../js/demo.js';
import { validateStudy, countsTowardEvaluation } from '../../js/contracts.js';

test('demo study is valid, synthetic, deterministic and excluded from evaluation', () => {
  const a = validateStudy(demoStudy()), b = demoStudy();
  assert.equal(a.id, DEMO_ID);
  assert.equal(a.source, 'synthetic');
  assert.equal(countsTowardEvaluation(a), false);
  assert.deepEqual(a.run.ranking, b.run.ranking);
});

test('demo has exactly one deliberately missing offset that is never ranked', () => {
  const s = demoStudy();
  const missing = s.offsets.filter((o) => o.availability === 'missing');
  assert.equal(missing.length, 1);
  assert.equal(missing[0].hz, 100);
  assert.ok(!s.run.ranking.some((r) => r.offsetId === missing[0].offsetId));
  assert.ok(s.importWarnings.some((w) => /missing/i.test(w.message)));
});
