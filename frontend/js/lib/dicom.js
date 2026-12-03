// Minimal DICOM Part 10 reader for uncompressed grayscale images.
// Supports Explicit and Implicit VR Little Endian. Anything else is reported as
// unsupported rather than guessed. No dependencies, so the workspace stays light.

export const SUPPORTED_SYNTAXES = ['1.2.840.10008.1.2.1', '1.2.840.10008.1.2'];

export class DicomError extends Error {
  constructor(code, message) { super(message); this.code = code; }
}

const LONG_VR = new Set(['OB', 'OD', 'OF', 'OL', 'OV', 'OW', 'SQ', 'UC', 'UN', 'UR', 'UT', 'SV', 'UV']);
const tagKey = (g, e) => ((g << 16) | e) >>> 0;
const T = {
  TransferSyntax: tagKey(0x0002, 0x0010),
  Modality: tagKey(0x0008, 0x0060),
  SeriesUID: tagKey(0x0020, 0x000e),
  Instance: tagKey(0x0020, 0x0013),
  Position: tagKey(0x0020, 0x0032),
  Orientation: tagKey(0x0020, 0x0037),
  TriggerTime: tagKey(0x0018, 0x1060),
  ImagingFrequency: tagKey(0x0018, 0x0084),
  Frames: tagKey(0x0028, 0x0008),
  Rows: tagKey(0x0028, 0x0010),
  Cols: tagKey(0x0028, 0x0011),
  Spacing: tagKey(0x0028, 0x0030),
  BitsAllocated: tagKey(0x0028, 0x0100),
  BitsStored: tagKey(0x0028, 0x0101),
  PixelRep: tagKey(0x0028, 0x0103),
  Photometric: tagKey(0x0028, 0x0004),
  SamplesPerPixel: tagKey(0x0028, 0x0002),
  WindowCenter: tagKey(0x0028, 0x1050),
  WindowWidth: tagKey(0x0028, 0x1051),
  Intercept: tagKey(0x0028, 0x1052),
  Slope: tagKey(0x0028, 0x1053),
  PixelData: tagKey(0x7fe0, 0x0010),
};
const WANTED = new Set(Object.values(T));
const UNDEFINED = 0xffffffff;

/**
 * Parse a DICOM file. Returns header values and a typed pixel array.
 * @param {ArrayBuffer} buf
 */
export function parseDicom(buf) {
  const dv = new DataView(buf);
  if (buf.byteLength < 132 || String.fromCharCode(dv.getUint8(128), dv.getUint8(129), dv.getUint8(130), dv.getUint8(131)) !== 'DICM') {
    throw new DicomError('invalid-dicom', 'Not a DICOM Part 10 file (missing DICM preamble).');
  }
  const out = new Map();
  // File meta group is always Explicit VR Little Endian.
  let pos = readElements(dv, 132, buf.byteLength, true, out, (g) => g === 0x0002);
  const ts = text(dv, out.get(T.TransferSyntax));
  if (!SUPPORTED_SYNTAXES.includes(ts)) {
    throw new DicomError('unsupported-transfer-syntax', `Transfer syntax ${ts || 'unknown'} is not supported (compressed or big endian).`);
  }
  readElements(dv, pos, buf.byteLength, ts === '1.2.840.10008.1.2.1', out, null);

  const rows = uint(dv, out.get(T.Rows));
  const cols = uint(dv, out.get(T.Cols));
  const bits = uint(dv, out.get(T.BitsAllocated));
  const samples = uint(dv, out.get(T.SamplesPerPixel)) ?? 1;
  const pix = out.get(T.PixelData);
  if (!rows || !cols || !pix) throw new DicomError('missing-pixels', 'Image dimensions or pixel data missing.');
  if (samples !== 1) throw new DicomError('unsupported-color', 'Only single-channel grayscale images are supported.');
  if (bits !== 16 && bits !== 8) throw new DicomError('unsupported-bits', `BitsAllocated ${bits} is not supported.`);
  const signed = uint(dv, out.get(T.PixelRep)) === 1;
  const frames = intText(dv, out.get(T.Frames)) || 1;
  const n = rows * cols;
  const bytesPerFrame = n * (bits / 8);
  if (pix.off + bytesPerFrame * frames > buf.byteLength) throw new DicomError('truncated', 'File ends before the pixel data does (partial or corrupt file).');
  if (pix.len !== UNDEFINED && pix.len < bytesPerFrame * frames) throw new DicomError('truncated', 'Pixel data is shorter than rows × columns × frames.');
  if (pix.len === UNDEFINED) throw new DicomError('unsupported-transfer-syntax', 'Encapsulated pixel data is not supported.');

  // Copy to an aligned buffer (the element offset may be odd).
  const raw = buf.slice(pix.off, pix.off + bytesPerFrame * frames);
  const Arr = bits === 8 ? (signed ? Int8Array : Uint8Array) : (signed ? Int16Array : Uint16Array);
  const all = new Arr(raw);
  const slope = num(dv, out.get(T.Slope)) ?? 1;
  const intercept = num(dv, out.get(T.Intercept)) ?? 0;
  const framesArr = [];
  for (let f = 0; f < frames; f++) framesArr.push(all.subarray(f * n, (f + 1) * n));

  let min = Infinity, max = -Infinity;
  const f0 = framesArr[0];
  for (let i = 0; i < f0.length; i++) { const v = f0[i]; if (v < min) min = v; if (v > max) max = v; }
  const wc = num(dv, out.get(T.WindowCenter));
  const ww = num(dv, out.get(T.WindowWidth));

  return {
    transferSyntax: ts,
    modality: text(dv, out.get(T.Modality)),
    seriesUid: text(dv, out.get(T.SeriesUID)),
    instanceNumber: intText(dv, out.get(T.Instance)),
    position: nums(dv, out.get(T.Position)),
    orientation: nums(dv, out.get(T.Orientation)),
    triggerTime: num(dv, out.get(T.TriggerTime)),
    imagingFrequency: num(dv, out.get(T.ImagingFrequency)),
    rows, cols, frames,
    pixelSpacing: nums(dv, out.get(T.Spacing)), // [row spacing, column spacing] mm
    bitsStored: uint(dv, out.get(T.BitsStored)),
    photometric: text(dv, out.get(T.Photometric)) || 'MONOCHROME2',
    slope, intercept,
    window: wc != null && ww != null ? { center: wc, width: ww, source: 'dicom' }
      : { center: (min + max) / 2 * slope + intercept, width: Math.max(1, (max - min) * slope), source: 'auto' },
    range: [min * slope + intercept, max * slope + intercept],
    pixels: framesArr,
  };
}

function readElements(dv, pos, end, explicit, out, keepGroup) {
  while (pos + 8 <= end) {
    const g = dv.getUint16(pos, true);
    if (keepGroup && !keepGroup(g)) return pos;
    const e = dv.getUint16(pos + 2, true);
    let vr = null, len, hdr;
    if (g === 0xfffe) { // item / delimiters at top level: skip
      len = dv.getUint32(pos + 4, true); hdr = 8;
      pos += hdr + (len === UNDEFINED ? 0 : len);
      continue;
    }
    if (explicit) {
      vr = String.fromCharCode(dv.getUint8(pos + 4), dv.getUint8(pos + 5));
      if (LONG_VR.has(vr)) { len = dv.getUint32(pos + 8, true); hdr = 12; }
      else { len = dv.getUint16(pos + 6, true); hdr = 8; }
    } else {
      len = dv.getUint32(pos + 4, true); hdr = 8;
    }
    const key = tagKey(g, e);
    const valOff = pos + hdr;
    if (key === T.PixelData) { out.set(key, { off: valOff, len, vr }); return end; }
    if (len === UNDEFINED) { pos = skipUndefined(dv, valOff, end, explicit); continue; }
    if (WANTED.has(key)) out.set(key, { off: valOff, len, vr });
    pos = valOff + len;
  }
  return pos;
}

// Skip a sequence or element of undefined length by walking items to the delimiter.
function skipUndefined(dv, pos, end, explicit) {
  while (pos + 8 <= end) {
    const g = dv.getUint16(pos, true), e = dv.getUint16(pos + 2, true);
    const len = dv.getUint32(pos + 4, true);
    if (g === 0xfffe && e === 0xe0dd) return pos + 8; // sequence delimiter
    if (g === 0xfffe && e === 0xe000) {               // item
      if (len === UNDEFINED) pos = skipItem(dv, pos + 8, end, explicit);
      else pos += 8 + len;
      continue;
    }
    pos += 8; // unexpected; advance defensively
  }
  return end;
}

function skipItem(dv, pos, end, explicit) {
  while (pos + 8 <= end) {
    const g = dv.getUint16(pos, true), e = dv.getUint16(pos + 2, true);
    if (g === 0xfffe && e === 0xe00d) return pos + 8; // item delimiter
    let len, hdr;
    if (explicit && g !== 0xfffe) {
      const vr = String.fromCharCode(dv.getUint8(pos + 4), dv.getUint8(pos + 5));
      if (LONG_VR.has(vr)) { len = dv.getUint32(pos + 8, true); hdr = 12; } else { len = dv.getUint16(pos + 6, true); hdr = 8; }
    } else { len = dv.getUint32(pos + 4, true); hdr = 8; }
    pos = len === UNDEFINED ? skipUndefined(dv, pos + hdr, end, explicit) : pos + hdr + len;
  }
  return end;
}

function text(dv, el) {
  if (!el) return null;
  let s = '';
  for (let i = 0; i < el.len; i++) { const c = dv.getUint8(el.off + i); if (c) s += String.fromCharCode(c); }
  return s.trim();
}
function nums(dv, el) {
  const s = text(dv, el);
  if (!s) return null;
  const v = s.split('\\').map(Number);
  return v.some(Number.isNaN) ? null : v;
}
function num(dv, el) { const v = nums(dv, el); return v ? v[0] : null; }
function intText(dv, el) { const v = num(dv, el); return v == null ? null : Math.round(v); }
function uint(dv, el) {
  if (!el) return null;
  if (el.len === 2) return dv.getUint16(el.off, true);
  if (el.len === 4) return dv.getUint32(el.off, true);
  return null;
}

// ---------------------------------------------------------------- rendering
/**
 * Render one frame to an ImageData using a linear VOI window.
 * @param {ReturnType<typeof parseDicom>} img
 */
export function renderFrame(img, { frame = 0, center, width, invert = false, target } = {}) {
  const c = center ?? img.window.center;
  const w = Math.max(1, width ?? img.window.width);
  const px = img.pixels[frame];
  const data = target && target.width === img.cols && target.height === img.rows ? target : new ImageData(img.cols, img.rows);
  const out = data.data;
  const lo = c - w / 2, scale = 255 / w;
  const flip = invert !== (img.photometric === 'MONOCHROME1');
  const { slope, intercept } = img;
  for (let i = 0, j = 0; i < px.length; i++, j += 4) {
    let v = (px[i] * slope + intercept - lo) * scale;
    v = v < 0 ? 0 : v > 255 ? 255 : v;
    if (flip) v = 255 - v;
    out[j] = out[j + 1] = out[j + 2] = v;
    out[j + 3] = 255;
  }
  return data;
}

// ---------------------------------------------------------------- loading + cache
const cache = new Map(); // url → Promise<parsed>
const LIMIT = 80;

/** Fetch and parse with an LRU cache. Aborting a request rejects but never caches. */
export function loadDicom(url, { signal } = {}) {
  if (cache.has(url)) {
    const p = cache.get(url);
    cache.delete(url); cache.set(url, p);
    return p;
  }
  const p = fetch(url, { signal })
    .then((r) => {
      if (!r.ok) throw new DicomError(r.status === 404 ? 'missing-file' : 'http-error', `Could not load image (HTTP ${r.status}).`);
      return r.arrayBuffer();
    })
    .then(parseDicom);
  cache.set(url, p);
  p.catch(() => cache.delete(url));
  while (cache.size > LIMIT) cache.delete(cache.keys().next().value);
  return p;
}

/** Register an already-parsed image (session imports, synthetic demo). */
export function putImage(url, img) { cache.set(url, Promise.resolve(img)); }
