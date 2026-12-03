// OffsetFilmstrip: every available candidate, in a visible sort mode.
// Listbox semantics: arrows move focus, Enter or Space selects, click selects.
import { h } from '../lib/dom.js';
import { loadDicom, renderFrame } from '../lib/dicom.js';
import { hz } from '../lib/format.js';
import { sortOffsets, rankOf } from '../contracts.js';
import { verdictMark } from './ui.js';

const THUMB = 76;

export class Filmstrip {
  /** @param {{onSelect:(offsetId:string)=>void, onSort:(mode:string)=>void}} opts */
  constructor(opts) {
    this.opts = opts;
    this.el = h('div', { class: 'film' });
    this.abort = null;
  }

  destroy() { this.abort?.abort(); }

  render(study, { selected, compareWith, sort }) {
    this.study = study;
    this.selected = selected;
    const list = sortOffsets(study, sort);
    const n = study.offsets.length;
    const recId = study.run?.recommendation?.offsetId;
    const ranked = !!study.run?.ranking?.length;
    const sortLabels = { hz: 'Frequency (Hz)', rank: 'Model rank', acquisition: 'Acquisition order' };
    const head = h('div', { class: 'film__head' },
      h('span', { class: 'label', id: 'film-label' }, `Frequency offsets · ${n}`),
      h('label', { class: 'film__sort' }, h('span', null, 'Sort'),
        h('select', { 'aria-label': 'Sort offsets by', onchange: (e) => this.opts.onSort(e.target.value) },
          Object.entries(sortLabels).map(([k, v]) => h('option', { value: k, selected: k === sort, disabled: k === 'rank' && !ranked }, v)))));
    this.options = list.map((o) => {
      const rank = rankOf(study, o.offsetId);
      const isSel = o.offsetId === selected;
      const v = study.run?.verdicts?.[o.offsetId]?.verdict;
      const canvas = h('canvas', { class: 'film__thumb', width: THUMB, height: THUMB, 'aria-hidden': 'true' });
      const sr = `Offset ${hz(o.hz)}${rank ? `, rank ${rank.rank} of ${study.run.ranking.length}` : ranked ? ', not ranked' : ''}${o.offsetId === recId ? ', recommended' : ''}${o.availability !== 'available' ? `, ${o.availability}` : ''}${isSel ? ', selected' : ''}`;
      const opt = h('div', {
        role: 'option', id: `opt-${o.offsetId}`, 'aria-selected': String(isSel), 'aria-label': sr, tabindex: isSel ? '0' : '-1',
        class: `film__opt${isSel ? ' is-selected' : ''}${o.offsetId === compareWith ? ' is-compare' : ''}${o.availability !== 'available' ? ' is-missing' : ''}`,
        'data-id': o.offsetId,
        onclick: () => this.opts.onSelect(o.offsetId),
        onkeydown: (e) => this.#key(e, o.offsetId),
      },
        h('div', { class: 'film__img' }, canvas, o.availability !== 'available' ? h('span', { class: 'film__na' }, o.availability === 'missing' ? 'Missing' : 'N/A') : null),
        h('div', { class: 'film__meta' },
          h('span', { class: 'film__hz mono', title: o.hz == null ? 'Hz unknown: mapping needs review' : null }, o.hz == null ? `? i${o.instanceNumber}` : hz(o.hz, { unit: false })),
          h('span', { class: 'film__rank mono' }, rank ? `#${rank.rank}` : '—')),
        h('div', { class: 'film__tags' },
          v ? verdictMark(v, { compact: true }) : null,
          o.offsetId === recId ? h('span', { class: 'film__rec' }, 'Recommended') : null));
      opt._canvas = canvas;
      opt._offset = o;
      return opt;
    });
    this.listbox = h('div', { class: 'film__list', role: 'listbox', 'aria-labelledby': 'film-label', 'aria-orientation': 'horizontal' }, this.options);
    this.el.replaceChildren(head, h('p', { class: 'film__sortnote' }, `Sorted by ${sortLabels[sort].toLowerCase()}. Rank order never changes Hz labels.`), this.listbox);
    this.#thumbs();
    requestAnimationFrame(() => {
      const o = this.options.find((x) => x.dataset.id === selected);
      if (o) this.listbox.scrollLeft = o.offsetLeft - (this.listbox.clientWidth - o.offsetWidth) / 2;
    });
  }

  focusSelected() {
    this.options?.find((o) => o.getAttribute('aria-selected') === 'true')?.focus();
  }

  #key(e, id) {
    const i = this.options.findIndex((o) => o.dataset.id === id);
    let j = i;
    if (e.key === 'ArrowRight' || e.key === 'ArrowDown') j = Math.min(this.options.length - 1, i + 1);
    else if (e.key === 'ArrowLeft' || e.key === 'ArrowUp') j = Math.max(0, i - 1);
    else if (e.key === 'Home') j = 0;
    else if (e.key === 'End') j = this.options.length - 1;
    else if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); this.opts.onSelect(id); return; }
    else return;
    e.preventDefault();
    e.stopPropagation();
    this.options[i].tabIndex = -1;
    this.options[j].tabIndex = 0;
    this.options[j].focus();
    this.options[j].scrollIntoView({ block: 'nearest', inline: 'nearest' });
  }

  // Thumbnails from the real DICOM pixels, three at a time, cancelled on study switch.
  async #thumbs() {
    this.abort?.abort();
    const ctl = (this.abort = new AbortController());
    const queue = this.options.filter((o) => o._offset.availability === 'available' && o._offset.file);
    // selected first
    queue.sort((a, b) => (b.dataset.id === this.selected) - (a.dataset.id === this.selected));
    const worker = async () => {
      while (queue.length && !ctl.signal.aborted) {
        const opt = queue.shift();
        try {
          const img = await loadDicom(opt._offset.file, { signal: ctl.signal });
          if (ctl.signal.aborted) return;
          drawThumb(opt._canvas, img);
          opt.classList.add('has-thumb');
        } catch (e) {
          if (e.name === 'AbortError') return;
          opt.classList.add('is-error');
          opt.querySelector('.film__img').append(h('span', { class: 'film__na' }, 'Unreadable'));
        }
      }
    };
    await Promise.all([worker(), worker(), worker()]);
  }
}

export function drawThumb(canvas, img) {
  const src = document.createElement('canvas');
  src.width = img.cols; src.height = img.rows;
  src.getContext('2d').putImageData(renderFrame(img), 0, 0);
  const ctx = canvas.getContext('2d');
  const [rs, cs] = img.pixelSpacing || [1, 1];
  const pw = img.cols * cs, ph = img.rows * rs;
  const s = Math.min(canvas.width / pw, canvas.height / ph);
  ctx.fillStyle = '#000';
  ctx.fillRect(0, 0, canvas.width, canvas.height);
  ctx.imageSmoothingQuality = 'high';
  ctx.drawImage(src, (canvas.width - pw * s) / 2, (canvas.height - ph * s) / 2, pw * s, ph * s);
}
