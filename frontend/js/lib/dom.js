// Small DOM helpers. No framework: views build real nodes and replace regions.

const SVGNS = 'http://www.w3.org/2000/svg';
const SVG_TAGS = new Set(['svg', 'path', 'circle', 'rect', 'line', 'polyline', 'polygon', 'g', 'text', 'title', 'defs', 'clipPath']);

/** Create an element. Attributes: class, style (object), on* handlers, text, dataset via data-*, boolean attrs. */
export function h(tag, attrs, ...kids) {
  const el = SVG_TAGS.has(tag) ? document.createElementNS(SVGNS, tag) : document.createElement(tag);
  if (attrs) {
    for (const [k, v] of Object.entries(attrs)) {
      if (v == null || v === false) continue;
      if (k === 'class') el.setAttribute('class', v);
      else if (k === 'style' && typeof v === 'object') Object.assign(el.style, v);
      else if (k.startsWith('on') && typeof v === 'function') el.addEventListener(k.slice(2).toLowerCase(), v);
      else if (k === 'text') el.textContent = v;
      else if (k === 'ref' && typeof v === 'function') v(el);
      else el.setAttribute(k, v === true ? '' : String(v));
    }
  }
  append(el, kids);
  return el;
}

function append(el, kids) {
  for (const kid of kids) {
    if (kid == null || kid === false) continue;
    if (Array.isArray(kid)) append(el, kid);
    else el.append(kid.nodeType ? kid : String(kid));
  }
}

export const $ = (sel, root = document) => root.querySelector(sel);
export const $$ = (sel, root = document) => [...root.querySelectorAll(sel)];

/** Replace a node's children. */
export function mount(target, ...kids) {
  const el = typeof target === 'string' ? $(target) : target;
  if (!el) return null;
  el.replaceChildren();
  append(el, kids);
  return el;
}

/** Polite live-region announcement, throttled so screen readers are not flooded. */
let announceTimer = 0;
export function announce(msg) {
  const live = $('#live');
  if (!live) return;
  clearTimeout(announceTimer);
  announceTimer = setTimeout(() => { live.textContent = msg; }, 150);
}

/** True while the user is typing, so single-key shortcuts stay inactive. */
export function isTyping(e) {
  const t = e.target;
  return t && (t.isContentEditable || /^(INPUT|SELECT|TEXTAREA)$/.test(t.tagName));
}
