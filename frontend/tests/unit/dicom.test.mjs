// Parser tests against the repository's real DICOM files and synthetic edge cases.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync, readdirSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { parseDicom, DicomError } from '../../js/lib/dicom.js';

const root = fileURLToPath(new URL('../../../Dr-Dataset/1st_cohort_SAX/', import.meta.url));
const ab = (b) => b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength);

test('parses every real scout image with consistent geometry', () => {
  let n = 0;
  for (const pid of readdirSync(root)) {
    const files = readdirSync(root + pid).filter((f) => f.endsWith('.dcm')).sort();
    const parsed = files.map((f) => parseDicom(ab(readFileSync(root + pid + '/' + f))));
    for (const img of parsed) {
      assert.equal(img.transferSyntax, '1.2.840.10008.1.2.1');
      assert.equal(img.pixels[0].length, img.rows * img.cols);
      assert.equal(img.window.source, 'dicom');
      assert.ok(img.range[1] > img.range[0], 'non-constant image');
      n++;
    }
    assert.equal(new Set(parsed.map((p) => p.seriesUid)).size, 1, `${pid}: single series`);
  }
  assert.ok(n >= 300, `parsed ${n} images`);
});

test('reads the header values used for provenance', () => {
  const dir = root + 'Patient-MS/';
  const f = readdirSync(dir).sort()[0];
  const img = parseDicom(ab(readFileSync(dir + f)));
  assert.equal(img.instanceNumber, 1);
  assert.equal(img.rows, 256);
  assert.equal(img.cols, 208);
  assert.deepEqual(img.pixelSpacing, [1.5625, 1.5625]);
  assert.equal(img.triggerTime, 660);
  assert.equal(img.imagingFrequency, 123.20036);
});

test('rejects non-DICOM input with a typed error', () => {
  assert.throws(() => parseDicom(new ArrayBuffer(200)), (e) => e instanceof DicomError && e.code === 'invalid-dicom');
});

test('rejects unsupported transfer syntaxes instead of guessing', () => {
  const buf = readFileSync(root + 'Patient-MS/' + readdirSync(root + 'Patient-MS').sort()[0]);
  const copy = Buffer.from(buf);
  const i = copy.indexOf('1.2.840.10008.1.2.1');
  copy.write('1.2.840.10008.1.2.4', i); // JPEG family prefix, same length
  assert.throws(() => parseDicom(ab(copy)), (e) => e.code === 'unsupported-transfer-syntax');
});

test('detects truncated pixel data', () => {
  const buf = readFileSync(root + 'Patient-MS/' + readdirSync(root + 'Patient-MS').sort()[0]);
  assert.throws(() => parseDicom(ab(buf.subarray(0, buf.length - 5000))), (e) => e.code === 'truncated');
});
