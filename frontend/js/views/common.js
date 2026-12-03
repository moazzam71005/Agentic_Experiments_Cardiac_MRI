// Helpers shared by views: study context for the top bar, loading and error blocks.
import { h } from '../lib/dom.js';
import { statusTag, originTag, notice } from '../components/ui.js';
import { scrub } from '../main.js';

export function loadingBlock(label = 'Loading…') {
  return h('div', { class: 'page', role: 'status' }, h('div', { class: 'skeleton', style: { height: '28px', width: '40%' } }),
    h('div', { class: 'skeleton', style: { height: '220px' } }), h('span', { class: 'sr' }, label));
}

export function errorBlock(title, err, retry) {
  return h('div', { class: 'page' }, notice('error', title, scrub(err?.message || String(err)),
    retry ? h('button', { class: 'btn', type: 'button', onclick: retry }, 'Retry') : null));
}

/** Data origin, run ID, run state: shown in the top bar of every study screen. */
export function studyMeta(study) {
  const run = study.run;
  return [
    originTag(study.source),
    run ? h('span', { class: 'mono small hide-sm', title: 'Analysis run ID' }, run.runId) : null,
    statusTag(run?.state || 'not-run'),
  ];
}

export function studyCrumbs(study, leaf) {
  return [{ label: 'Studies', href: '#/studies' }, { label: study.anonymizedLabel, href: `#/studies/${study.id}/analyze` }, { label: leaf }];
}

export const DISCLAIMER = 'Research prototype: not for clinical decision-making.';

/** Generated narrative section titles shown with the spec's vocabulary: an uncalibrated
 *  margin is never presented under a probability-like name. */
export function narrativeTitle(t) {
  return /^confidence$/i.test(t.trim()) ? 'Margin score (uncalibrated; renamed from the generator’s heading)' : t;
}
