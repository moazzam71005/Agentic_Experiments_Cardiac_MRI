// CineViewport: renders one DICOM frame with window/level, zoom, pan and invert.
// States: idle | loading | ready | missing | unsupported | corrupted.
// A failed load clears the canvas so a previous scan is never shown under a new label.
import { h } from '../lib/dom.js';
import { loadDicom, renderFrame } from '../lib/dicom.js';
import { hz, uid as shortUid } from '../lib/format.js';

const put = (el, ...kids) => el.replaceChildren(...kids.filter((k) => k != null && k !== false));
const ERROR_STATE = { 'missing-file': 'missing', 'http-error': 'missing', 'unsupported-transfer-syntax': 'unsupported', 'unsupported-color': 'unsupported', 'unsupported-bits': 'unsupported', 'truncated': 'corrupted', 'invalid-dicom': 'corrupted', 'missing-pixels': 'corrupted' };

export class Viewport {
  /** @param {{label?:string, onView?:(v:object, src:Viewport)=>void, onState?:(s:string)=>void}} opts */
  constructor(opts = {}) {
    this.opts = opts;
    this.img = null;
    this.offset = null;
    this.state = 'idle';
    this.tool = 'pan';
    this.view = { zoom: 1, panX: 0, panY: 0, center: null, width: null, invert: false, userWL: false };
    this.token = 0;
    this.abort = null;

    this.canvas = h('canvas', { class: 'vp__canvas', 'aria-hidden': 'true' });
    this.src = document.createElement('canvas');
    this.msg = h('div', { class: 'vp__msg', role: 'status' });
    this.tl = h('div', { class: 'vp__ov vp__ov--tl' });
    this.tr = h('div', { class: 'vp__ov vp__ov--tr' });
    this.bl = h('div', { class: 'vp__ov vp__ov--bl' });
    this.br = h('div', { class: 'vp__ov vp__ov--br' });
    this.el = h('div', {
      class: 'vp', tabindex: '0', role: 'img', 'aria-roledescription': 'MRI viewport',
      'aria-label': opts.label || 'MRI viewport, no image loaded',
    }, this.canvas, this.tl, this.tr, this.bl, this.br, this.msg);
    this.#bind();
    this.ro = new ResizeObserver(() => this.draw());
    this.ro.observe(this.el);
  }

  destroy() { this.ro.disconnect(); this.abort?.abort(); }

  /** Load an offset. Resolves when rendered or failed. */
  async setOffset(study, offset) {
    const token = ++this.token;
    this.abort?.abort();
    this.abort = new AbortController();
    const prev = this.img;
    this.offset = offset;
    this.study = study;
    this.#setState('loading');
    this.#clear();
    this.#corners();
    if (!offset || offset.availability !== 'available' || !offset.file) {
      this.img = null;
      this.#setState('missing', offset ? `No image for ${hz(offset.hz)}: ${offset.availability === 'missing' ? 'file missing from the study' : 'unavailable'}.` : 'No offset selected.');
      return;
    }
    try {
      const img = await loadDicom(offset.file, { signal: this.abort.signal });
      if (token !== this.token) return;
      if (offset.seriesIds?.length && img.seriesUid && !img.synthetic && !offset.seriesIds.includes(img.seriesUid)) {
        throw Object.assign(new Error('Image series does not match the study record.'), { code: 'invalid-dicom' });
      }
      const comparable = prev && prev.rows === img.rows && prev.cols === img.cols && String(prev.pixelSpacing) === String(img.pixelSpacing);
      if (!comparable) this.view = { ...this.view, zoom: 1, panX: 0, panY: 0 };
      this.resetNote = prev && !comparable ? 'View reset: different image matrix' : '';
      this.img = img;
      if (!this.view.userWL) { this.view.center = img.window.center; this.view.width = img.window.width; }
      this.#paintSource();
      this.#setState('ready');
      this.draw();
      this.#corners();
    } catch (e) {
      if (e.name === 'AbortError' || token !== this.token) return;
      this.img = null;
      this.#clear();
      this.#setState(ERROR_STATE[e.code] || 'corrupted', e.message);
    }
  }

  setView(v, { silent = false } = {}) {
    Object.assign(this.view, v);
    if (this.img && ('center' in v || 'width' in v || 'invert' in v)) this.#paintSource();
    this.draw();
    this.#corners();
    if (!silent) this.opts.onView?.(this.getView(), this);
  }
  getView() { return { ...this.view }; }
  setTool(t) { this.tool = t; this.el.dataset.tool = t; }

  reset() {
    const img = this.img;
    this.setView({ zoom: 1, panX: 0, panY: 0, invert: false, userWL: false, center: img?.window.center ?? null, width: img?.window.width ?? null });
  }

  zoomBy(f, cx, cy) {
    const z = Math.min(16, Math.max(0.25, this.view.zoom * f));
    const r = this.el.getBoundingClientRect();
    const ax = (cx ?? r.width / 2) - r.width / 2, ay = (cy ?? r.height / 2) - r.height / 2;
    const k = z / this.view.zoom;
    this.setView({ zoom: z, panX: ax - (ax - this.view.panX) * k, panY: ay - (ay - this.view.panY) * k });
  }

  #paintSource() {
    const { img } = this;
    this.src.width = img.cols; this.src.height = img.rows;
    const ctx = this.src.getContext('2d');
    ctx.putImageData(renderFrame(img, { center: this.view.center, width: this.view.width, invert: this.view.invert }), 0, 0);
  }

  #clear() {
    const ctx = this.canvas.getContext('2d');
    ctx.setTransform(1, 0, 0, 1, 0, 0);
    ctx.clearRect(0, 0, this.canvas.width, this.canvas.height);
  }

  draw() {
    const r = this.el.getBoundingClientRect();
    const dpr = window.devicePixelRatio || 1;
    const w = Math.max(1, Math.round(r.width * dpr)), hgt = Math.max(1, Math.round(r.height * dpr));
    if (this.canvas.width !== w || this.canvas.height !== hgt) { this.canvas.width = w; this.canvas.height = hgt; }
    const ctx = this.canvas.getContext('2d');
    ctx.setTransform(1, 0, 0, 1, 0, 0);
    ctx.clearRect(0, 0, w, hgt);
    if (!this.img || this.state !== 'ready') return;
    const { img, view } = this;
    // Physical aspect: display size follows pixel spacing (row, column).
    const [rs, cs] = img.pixelSpacing || [1, 1];
    const physW = img.cols * cs, physH = img.rows * rs;
    const fit = Math.min(r.width / physW, r.height / physH) * 0.96;
    const s = fit * view.zoom;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.imageSmoothingEnabled = view.zoom < 3;
    ctx.imageSmoothingQuality = 'high';
    const dw = physW * s, dh = physH * s;
    ctx.drawImage(this.src, r.width / 2 - dw / 2 + view.panX, r.height / 2 - dh / 2 + view.panY, dw, dh);
    this.scaleMmPerPx = 1 / s;
  }

  #corners() {
    const o = this.offset, img = this.img, v = this.view, st = this.study;
    const synthetic = st?.source === 'synthetic';
    put(this.tl,
      h('div', { class: 'vp__hz' }, o ? hz(o.hz) : '—'),
      o?.hzSource && o.hzSource !== 'manifest' ? h('div', null, `Hz source: ${o.hzSource}`) : null,
      synthetic ? h('div', { class: 'vp__synthetic' }, 'SYNTHETIC') : null);
    put(this.tr,
      h('div', null, o ? `Instance ${o.instanceNumber ?? '—'}` : ''),
      h('div', null, img ? `Frame 1 / ${img.frames}` : ''),
      img?.triggerTime != null ? h('div', null, `Trigger ${img.triggerTime} ms`) : null);
    put(this.bl,
      img ? h('div', null, `W ${Math.round(v.width)}  L ${Math.round(v.center)}${v.userWL ? '' : ' (DICOM)'}`) : null,
      img ? h('div', null, `${img.cols}×${img.rows}  ${img.pixelSpacing ? img.pixelSpacing[1] + ' mm' : ''}`) : null,
      this.resetNote ? h('div', null, this.resetNote) : null);
    put(this.br,
      img ? h('div', null, `Zoom ${Math.round(v.zoom * 100)}%${v.invert ? '  Inverted' : ''}`) : null,
      o?.seriesIds?.[0] ? h('div', { title: o.seriesIds[0] }, `Series ${shortUid(o.seriesIds[0])}`) : null);
    const label = o ? `${synthetic ? 'Synthetic' : 'MRI'} short-axis frame, offset ${hz(o.hz)}, instance ${o.instanceNumber ?? 'unknown'}, ${this.state}` : 'MRI viewport, no image loaded';
    this.el.setAttribute('aria-label', label);
  }

  #setState(s, message = '') {
    this.state = s;
    this.el.dataset.state = s;
    const text = { loading: 'Loading image…', missing: message || 'Image missing.', unsupported: message || 'Unsupported image encoding.', corrupted: message || 'Image could not be read.' }[s] || '';
    this.msg.textContent = text;
    this.msg.hidden = !text;
    this.opts.onState?.(s, this);
  }

  #bind() {
    let drag = null;
    this.el.addEventListener('pointerdown', (e) => {
      if (!this.img) return;
      this.el.setPointerCapture(e.pointerId);
      const tool = e.button === 2 || e.shiftKey ? 'wl' : this.tool;
      drag = { x: e.clientX, y: e.clientY, tool, v: this.getView() };
    });
    this.el.addEventListener('pointermove', (e) => {
      if (!drag) return;
      const dx = e.clientX - drag.x, dy = e.clientY - drag.y;
      if (drag.tool === 'pan') this.setView({ panX: drag.v.panX + dx, panY: drag.v.panY + dy });
      else if (drag.tool === 'zoom') this.setView({ zoom: Math.min(16, Math.max(0.25, drag.v.zoom * Math.exp(-dy / 200))) });
      else {
        const span = (this.img.range[1] - this.img.range[0]) || 1000;
        this.setView({ width: Math.max(1, drag.v.width + dx * span / 400), center: drag.v.center + dy * span / 400, userWL: true });
      }
    });
    const end = () => { drag = null; };
    this.el.addEventListener('pointerup', end);
    this.el.addEventListener('pointercancel', end);
    this.el.addEventListener('contextmenu', (e) => e.preventDefault());
    this.el.addEventListener('wheel', (e) => {
      if (!this.img) return;
      e.preventDefault();
      const r = this.el.getBoundingClientRect();
      this.zoomBy(e.deltaY < 0 ? 1.12 : 1 / 1.12, e.clientX - r.left, e.clientY - r.top);
    }, { passive: false });
    this.el.addEventListener('dblclick', () => this.reset());
    this.el.addEventListener('keydown', (e) => {
      if (!this.img || e.altKey || e.ctrlKey || e.metaKey) return;
      const step = 24;
      const map = {
        '+': () => this.zoomBy(1.2), '=': () => this.zoomBy(1.2), '-': () => this.zoomBy(1 / 1.2),
        ArrowLeft: () => this.setView({ panX: this.view.panX - step }), ArrowRight: () => this.setView({ panX: this.view.panX + step }),
        ArrowUp: () => this.setView({ panY: this.view.panY - step }), ArrowDown: () => this.setView({ panY: this.view.panY + step }),
        '0': () => this.reset(),
      };
      if (map[e.key]) { map[e.key](); e.preventDefault(); e.stopPropagation(); }
    });
  }
}
