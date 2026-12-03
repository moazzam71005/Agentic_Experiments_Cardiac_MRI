// Per-user interface preferences only. Never stores DICOM, pixel data or identifiers.
const KEY = 'cardiotune.prefs.v1';
const DEFAULTS = {
  shellTheme: 'light',      // light | dark   (the MRI workstation is always dark)
  reducedMotion: 'system',  // system | on | off
  railCollapsed: false,
  paneLeft: 240,
  paneRight: 320,
  filmSort: 'hz',           // hz | rank | acquisition
  fps: 12,
  linkZoom: true,
};

let cache = null;
const listeners = new Set();

function read() {
  if (cache) return cache;
  let saved = {};
  try { saved = JSON.parse(localStorage.getItem(KEY) || '{}') || {}; } catch { saved = {}; }
  cache = { ...DEFAULTS, ...saved };
  return cache;
}

export function getPref(k) { return read()[k]; }

export function setPref(k, v) {
  const p = read();
  if (p[k] === v) return;
  p[k] = v;
  try { localStorage.setItem(KEY, JSON.stringify(p)); } catch { /* private mode: keep in memory */ }
  listeners.forEach((fn) => fn(k, v));
}

export function onPref(fn) { listeners.add(fn); return () => listeners.delete(fn); }

export function prefersReducedMotion() {
  const m = getPref('reducedMotion');
  if (m === 'on') return true;
  if (m === 'off') return false;
  return window.matchMedia?.('(prefers-reduced-motion: reduce)').matches ?? false;
}

export function applyGlobalPrefs() {
  const html = document.documentElement;
  html.dataset.shell = getPref('shellTheme');
  html.dataset.motion = prefersReducedMotion() ? 'reduce' : 'full';
}
