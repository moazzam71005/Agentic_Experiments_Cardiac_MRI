// Outline icons in the Lucide style (24px grid, 2px stroke, ISC-licensed design language).
import { h } from './dom.js';

const P = (d) => ['path', { d }];
const C = (cx, cy, r) => ['circle', { cx, cy, r }];
const R = (x, y, width, height, rx = 2) => ['rect', { x, y, width, height, rx }];

const ICONS = {
  overview: [R(3, 3, 7, 9, 1), R(14, 3, 7, 5, 1), R(14, 12, 7, 9, 1), R(3, 16, 7, 5, 1)],
  library: [P('m6 14 1.45-2.9A2 2 0 0 1 9.24 10H20a2 2 0 0 1 1.94 2.5l-1.55 6a2 2 0 0 1-1.94 1.5H4a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2h3.93a2 2 0 0 1 1.66.9l.82 1.2a2 2 0 0 0 1.66.9H18a2 2 0 0 1 2 2v2')],
  workspace: [P('M3 7V5a2 2 0 0 1 2-2h2'), P('M17 3h2a2 2 0 0 1 2 2v2'), P('M21 17v2a2 2 0 0 1-2 2h-2'), P('M7 21H5a2 2 0 0 1-2-2v-2'), C(12, 12, 4)],
  report: [P('M15 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V7Z'), P('M14 2v4a2 2 0 0 0 2 2h4'), P('M16 13H8'), P('M16 17H8'), P('M10 9H8')],
  evaluation: [P('M3 3v16a2 2 0 0 0 2 2h16'), P('M18 17V9'), P('M13 17V5'), P('M8 17v-3')],
  settings: [P('M21 4h-7'), P('M10 4H3'), P('M21 12h-9'), P('M8 12H3'), P('M21 20h-5'), P('M12 20H3'), P('M14 2v4'), P('M8 10v4'), P('M16 18v4')],
  demo: [P('M10 2v7.53a2 2 0 0 1-.21.9L4.72 20.55a1 1 0 0 0 .9 1.45h12.76a1 1 0 0 0 .9-1.45l-5.07-10.13A2 2 0 0 1 14 9.53V2'), P('M8.5 2h7'), P('M7 16h10')],
  upload: [P('M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4'), P('m17 8-5-5-5 5'), P('M12 3v12')],
  download: [P('M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4'), P('m7 10 5 5 5-5'), P('M12 15V3')],
  play: [P('M6 3l14 9-14 9z')],
  pause: [R(6, 4, 4, 16, 1), R(14, 4, 4, 16, 1)],
  zoom: [C(11, 11, 8), P('m21 21-4.3-4.3'), P('M11 8v6'), P('M8 11h6')],
  pan: [P('m5 9-3 3 3 3'), P('m9 5 3-3 3 3'), P('m15 19-3 3-3-3'), P('m19 9 3 3-3 3'), P('M2 12h20'), P('M12 2v20')],
  contrast: [C(12, 12, 10), P('M12 18a6 6 0 0 0 0-12v12z')],
  invert: [C(12, 12, 10), P('M12 2v20'), P('M12 7a5 5 0 0 1 0 10')],
  reset: [P('M3 12a9 9 0 1 0 9-9 9.75 9.75 0 0 0-6.74 2.74L3 8'), P('M3 3v5h5')],
  fullscreen: [P('M8 3H5a2 2 0 0 0-2 2v3'), P('M21 8V5a2 2 0 0 0-2-2h-3'), P('M3 16v3a2 2 0 0 0 2 2h3'), P('M16 21h3a2 2 0 0 0 2-2v-3')],
  overlay: [P('M12.83 2.18a2 2 0 0 0-1.66 0L2.6 6.08a1 1 0 0 0 0 1.83l8.58 3.91a2 2 0 0 0 1.66 0l8.58-3.9a1 1 0 0 0 0-1.83Z'), P('m22 17.65-9.17 4.16a2 2 0 0 1-1.65 0L2 17.65'), P('m22 12.65-9.17 4.16a2 2 0 0 1-1.65 0L2 12.65')],
  compare: [R(3, 3, 18, 18), P('M12 3v18')],
  swap: [P('M8 3 4 7l4 4'), P('M4 7h16'), P('m16 21 4-4-4-4'), P('M20 17H4')],
  link: [P('M10 13a5 5 0 0 0 7.54.54l3-3a5 5 0 0 0-7.07-7.07l-1.72 1.71'), P('M14 11a5 5 0 0 0-7.54-.54l-3 3a5 5 0 0 0 7.07 7.07l1.71-1.71')],
  unlink: [P('m18.84 12.25 1.72-1.71a5 5 0 0 0-7.07-7.07l-1.72 1.71'), P('m5.17 11.75-1.71 1.71a5 5 0 0 0 7.07 7.07l1.71-1.71'), P('M8 2v3'), P('M2 8h3'), P('M16 22v-3'), P('M22 16h-3')],
  panel: [R(3, 3, 18, 18), P('M9 3v18')],
  supported: [C(12, 12, 10), P('m9 12 2 2 4-4')],
  contradictory: [C(12, 12, 10), P('m15 9-6 6'), P('m9 9 6 6')],
  uncertain: [C(12, 12, 10), P('M9.09 9a3 3 0 0 1 5.83 1c0 2-3 3-3 3'), P('M12 17h.01')],
  'not-assessable': [C(12, 12, 10), P('M8 12h8')],
  unavailable: [C(12, 12, 10), P('M4.93 4.93l14.14 14.14')],
  warning: [P('m21.73 18-8-14a2 2 0 0 0-3.48 0l-8 14A2 2 0 0 0 4 21h16a2 2 0 0 0 1.73-3'), P('M12 9v4'), P('M12 17h.01')],
  info: [C(12, 12, 10), P('M12 16v-4'), P('M12 8h.01')],
  camera: [P('M14.5 4h-5L7 7H4a2 2 0 0 0-2 2v9a2 2 0 0 0 2 2h16a2 2 0 0 0 2-2V9a2 2 0 0 0-2-2h-3z'), C(12, 13, 3)],
  search: [C(11, 11, 8), P('m21 21-4.3-4.3')],
  chevronRight: [P('m9 18 6-6-6-6')],
  chevronLeft: [P('m15 18-6-6 6-6')],
  chevronDown: [P('m6 9 6 6 6-6')],
  close: [P('M18 6 6 18'), P('m6 6 12 12')],
  print: [P('M6 9V2h12v7'), P('M6 18H4a2 2 0 0 1-2-2v-5a2 2 0 0 1 2-2h16a2 2 0 0 1 2 2v5a2 2 0 0 1-2 2h-2'), R(6, 14, 12, 8, 0)],
  sort: [P('m21 16-4 4-4-4'), P('M17 20V4'), P('m3 8 4-4 4 4'), P('M7 4v16')],
  keyboard: [R(2, 4, 20, 16), P('M6 8h.01'), P('M10 8h.01'), P('M14 8h.01'), P('M18 8h.01'), P('M8 12h.01'), P('M12 12h.01'), P('M16 12h.01'), P('M7 16h10')],
  trace: [P('m3 17 2 2 4-4'), P('m3 7 2 2 4-4'), P('M13 6h8'), P('M13 12h8'), P('M13 18h8')],
  copy: [R(8, 8, 14, 14), P('M4 16a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h10a2 2 0 0 1 2 2')],
  more: [C(12, 12, 1), C(19, 12, 1), C(5, 12, 1)],
  evidence: [P('M9 11l3 3L22 4'), P('M21 12v7a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2h11')],
  file: [P('M15 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V7Z'), P('M14 2v4a2 2 0 0 0 2 2h4')],
};

/** Inline SVG icon. `filled` is reserved for selected tool states. */
export function icon(name, { size = 18, label, filled = false, cls = '' } = {}) {
  const parts = ICONS[name] || ICONS.info;
  return h('svg', {
    class: `icon ${cls}`.trim(), width: size, height: size, viewBox: '0 0 24 24',
    fill: filled ? 'currentColor' : 'none', stroke: 'currentColor', 'stroke-width': 2,
    'stroke-linecap': 'round', 'stroke-linejoin': 'round',
    'aria-hidden': label ? null : 'true', role: label ? 'img' : null, 'aria-label': label || null,
  }, parts.map(([tag, attrs]) => h(tag, attrs)));
}
