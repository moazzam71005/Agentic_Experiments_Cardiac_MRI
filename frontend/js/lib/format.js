// Formatting. Unknown is never rendered as zero.

export const DASH = '—';
const MINUS = '−';

/** Signed offset label. null → "unknown". */
export function hz(v, { unit = true } = {}) {
  if (v == null || Number.isNaN(v)) return 'unknown';
  const s = v === 0 ? '0' : (v > 0 ? '+' : MINUS) + Math.abs(v);
  return unit ? `${s} Hz` : s;
}

export function num(v, d = 2) {
  return v == null || Number.isNaN(v) ? DASH : Number(v).toFixed(d);
}

export function pct(v, d = 1) {
  return v == null ? DASH : `${Number(v).toFixed(d)}%`;
}

export function bytes(n) {
  if (n == null) return DASH;
  if (n < 1024) return `${n} B`;
  if (n < 1024 * 1024) return `${(n / 1024).toFixed(0)} KB`;
  return `${(n / 1024 / 1024).toFixed(1)} MB`;
}

/** ISO-ish timestamp from the run log → "24 Aug 2026, 03:14:02". */
export function when(iso) {
  if (!iso) return DASH;
  const d = new Date(iso.replace(' ', 'T'));
  if (Number.isNaN(d.getTime())) return iso;
  return d.toLocaleString('en-GB', { day: 'numeric', month: 'short', year: 'numeric', hour: '2-digit', minute: '2-digit', second: '2-digit', hour12: false });
}

export function duration(a, b) {
  if (!a || !b) return DASH;
  const ms = new Date(b) - new Date(a);
  if (Number.isNaN(ms)) return DASH;
  if (ms < 1000) return `${ms} ms`;
  if (ms < 60000) return `${(ms / 1000).toFixed(1)} s`;
  return `${Math.round(ms / 60000)} min`;
}

export const cap = (s) => (s ? s.charAt(0).toUpperCase() + s.slice(1) : '');

/** Shorten a DICOM UID for display; the full value stays in title/copy. */
export function uid(u) {
  if (!u) return DASH;
  return u.length > 22 ? `${u.slice(0, 8)}…${u.slice(-10)}` : u;
}

export const TRANSFER_SYNTAX = {
  '1.2.840.10008.1.2': 'Implicit VR Little Endian',
  '1.2.840.10008.1.2.1': 'Explicit VR Little Endian',
  '1.2.840.10008.1.2.2': 'Explicit VR Big Endian (unsupported)',
};
