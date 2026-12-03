// Shared UI pieces: status labels (icon + word, never colour alone), buttons,
// metric definitions, drawers and dialogs.
import { h, $ } from '../lib/dom.js';
import { icon } from '../lib/icons.js';

export const EVIDENCE_LABEL = {
  supported: 'Supported', contradictory: 'Contradictory', uncertain: 'Uncertain',
  'not-assessable': 'Not assessable', unavailable: 'Unavailable',
};

export function evidenceState(state) {
  return h('span', { class: `state state--${state}` }, icon(state, { size: 15 }), h('span', null, EVIDENCE_LABEL[state] || state));
}

const VERDICT = {
  optimal: ['supported', 'Optimal'], acceptable: ['supported', 'Acceptable'],
  suboptimal: ['warning', 'Suboptimal'], reject: ['contradictory', 'Reject'],
};
/** Stage A verdict for one offset. */
export function verdictMark(v, { compact = false } = {}) {
  const [ic, word] = VERDICT[v] || ['not-assessable', 'No verdict'];
  return h('span', { class: `verdict verdict--${v || 'none'}`, title: compact ? word : null },
    icon(ic, { size: 14 }), compact ? h('span', { class: 'sr' }, word) : h('span', null, word));
}

const STATUS = {
  ok: ['supported', 'Metadata OK'], warning: ['warning', 'Warnings'], 'needs-review': ['warning', 'Mapping needs review'],
  complete: ['supported', 'Analysis complete'], partial: ['warning', 'Partial analysis'], 'not-run': ['not-assessable', 'Not analysed'],
  failed: ['contradictory', 'Failed'], running: ['info', 'Running'], queued: ['info', 'Queued'], skipped: ['not-assessable', 'Skipped'],
  info: ['info', 'Info'], blocking: ['warning', 'Blocking'],
};
export function statusTag(kind, text) {
  const [ic, word] = STATUS[kind] || ['info', kind];
  return h('span', { class: `status status--${kind}` }, icon(ic, { size: 14 }), h('span', null, text || word));
}

export function originTag(source) {
  const t = { real: 'Real', synthetic: 'Synthetic', session: 'Imported (session)' }[source] || source;
  return h('span', { class: `origin origin--${source}` }, t);
}

export function button(label, { variant = 'secondary', iconName, onClick, disabled, title, size, type = 'button', pressed, attrs = {} } = {}) {
  return h('button', {
    type, class: `btn btn--${variant}${size ? ' btn--' + size : ''}`, onclick: onClick, disabled: !!disabled,
    title: title || null, 'aria-pressed': pressed == null ? null : String(!!pressed), ...attrs,
  }, iconName ? icon(iconName) : null, label ? h('span', null, label) : null);
}

export function iconButton(name, label, { onClick, disabled, pressed, title, attrs = {} } = {}) {
  return h('button', {
    type: 'button', class: `ibtn${pressed ? ' is-on' : ''}`, onclick: onClick, disabled: !!disabled,
    'aria-label': label, title: title || label, 'aria-pressed': pressed == null ? null : String(!!pressed), ...attrs,
  }, icon(name, { filled: false }));
}

/** A value with its definition one hover/focus away (and always in the accessible description). */
export function defined(term, definition) {
  const id = `def-${Math.random().toString(36).slice(2, 8)}`;
  return h('span', { class: 'defined' },
    h('span', { tabindex: '0', 'aria-describedby': id, class: 'defined__term' }, term),
    h('span', { role: 'tooltip', id, class: 'defined__tip' }, definition));
}

/** Banner for warnings that change how data must be read. */
export function notice(kind, title, body, actions) {
  return h('div', { class: `notice notice--${kind}`, role: kind === 'blocking' ? 'alert' : 'note' },
    icon(kind === 'info' ? 'info' : 'warning', { size: 18 }),
    h('div', { class: 'notice__body' }, h('strong', null, title), body ? h('div', null, body) : null),
    actions ? h('div', { class: 'notice__actions' }, actions) : null);
}

export function empty(title, body, actions) {
  return h('div', { class: 'empty' }, h('h2', null, title), body ? h('p', null, body) : null, actions ? h('div', { class: 'empty__actions' }, actions) : null);
}

// ---------------------------------------------------------------- modal dialog
let openDialog = null;
/** Modal with focus trap; Escape closes; focus returns to the opener. */
export function dialog(title, content, { actions = [], onClose, wide = false } = {}) {
  closeDialog();
  const opener = document.activeElement;
  const titleId = 'dlg-title';
  const box = h('div', { class: `dialog${wide ? ' dialog--wide' : ''}`, role: 'dialog', 'aria-modal': 'true', 'aria-labelledby': titleId },
    h('div', { class: 'dialog__head' }, h('h2', { id: titleId }, title), iconButton('close', 'Close dialog', { onClick: () => closeDialog() })),
    h('div', { class: 'dialog__body' }, content),
    actions.length ? h('div', { class: 'dialog__foot' }, actions) : null);
  const scrim = h('div', { class: 'scrim', onclick: (e) => { if (e.target === scrim) closeDialog(); } }, box);
  scrim.addEventListener('keydown', (e) => {
    if (e.key === 'Escape') { e.stopPropagation(); closeDialog(); }
    if (e.key === 'Tab') {
      const f = [...box.querySelectorAll('button, [href], input, select, textarea, [tabindex]:not([tabindex="-1"])')].filter((x) => !x.disabled);
      if (!f.length) return;
      if (e.shiftKey && document.activeElement === f[0]) { f[f.length - 1].focus(); e.preventDefault(); }
      else if (!e.shiftKey && document.activeElement === f[f.length - 1]) { f[0].focus(); e.preventDefault(); }
    }
  });
  document.body.append(scrim);
  openDialog = { scrim, opener, onClose };
  (box.querySelector('.dialog__body button, .dialog__body input, .dialog__body select, .dialog__foot button') || box.querySelector('button')).focus();
  return box;
}
export function closeDialog() {
  if (!openDialog) return;
  const { scrim, opener, onClose } = openDialog;
  openDialog = null;
  scrim.remove();
  onClose?.();
  if (opener && document.contains(opener)) opener.focus();
}
export const dialogOpen = () => !!openDialog || !!$('.drawer.is-open');
