// Shell: navigation rail, top bar, hash router, global shortcuts.
import { h, $, mount, isTyping } from './lib/dom.js';
import { icon } from './lib/icons.js';
import { applyGlobalPrefs, getPref, setPref, onPref } from './lib/prefs.js';
import { network } from './store.js';
import { dialogOpen, notice } from './components/ui.js';

const NAV = [
  { group: 'Work' },
  { path: '/overview', label: 'Overview', icon: 'overview' },
  { path: '/studies', label: 'Studies', icon: 'library' },
  { path: '/reports', label: 'Reports', icon: 'report', optional: true },
  { group: 'Research' },
  { path: '/evaluation', label: 'Evaluation', icon: 'evaluation' },
  { path: '/demo', label: 'Demo', icon: 'demo', optional: true },
  { group: 'System' },
  { path: '/settings', label: 'Settings', icon: 'settings' },
];

const ROUTES = [
  [/^\/overview$/, () => import('./views/overview.js')],
  [/^\/studies$/, () => import('./views/studies.js')],
  [/^\/studies\/import$/, () => import('./views/import.js')],
  [/^\/studies\/([\w-]+)\/analyze$/, () => import('./views/analyze.js'), ['id']],
  [/^\/studies\/([\w-]+)\/evidence$/, () => import('./views/evidence.js'), ['id']],
  [/^\/reports$/, () => import('./views/reports.js')],
  [/^\/reports\/([\w-]+)$/, () => import('./views/reports.js'), ['id']],
  [/^\/evaluation$/, () => import('./views/evaluation.js')],
  [/^\/settings$/, () => import('./views/settings.js')],
  [/^\/demo$/, () => import('./views/demo.js')],
];

let cleanup = null;
let navToken = 0;

function parseHash() {
  const raw = location.hash.replace(/^#/, '') || '/overview';
  const [path, qs = ''] = raw.split('?');
  return { path, query: new URLSearchParams(qs) };
}

/** Navigate inside the app. replace=true avoids a history entry (state-only changes). */
export function go(path, { replace = false } = {}) {
  const url = `#${path}`;
  if (replace) { history.replaceState(null, '', url); route(); }
  else location.hash = path;
}

/** Update the query string without re-rendering the view. */
export function setQuery(params) {
  const { path, query } = parseHash();
  for (const [k, v] of Object.entries(params)) { if (v == null || v === '') query.delete(k); else query.set(k, v); }
  const qs = query.toString();
  history.replaceState(null, '', `#${path}${qs ? '?' + qs : ''}`);
}

// ---------------------------------------------------------------- top bar
/**
 * crumbs: [{label, href?}], meta: Node[], actions: Node[], ws: dark workstation bar.
 */
function setTop({ crumbs = [], meta = [], actions = [], ws = false } = {}) {
  const top = $('#top');
  top.classList.toggle('is-ws', ws);
  mount(top,
    h('nav', { class: 'crumbs', 'aria-label': 'Breadcrumb' },
      crumbs.map((c, i) => [
        i ? icon('chevronRight', { size: 14 }) : null,
        c.href && i < crumbs.length - 1 ? h('a', { href: c.href }, c.label) : h('strong', { 'aria-current': i === crumbs.length - 1 ? 'page' : null }, c.label),
      ])),
    meta.length ? h('div', { class: 'top__meta' }, meta) : null,
    h('div', { class: 'top__actions' }, actions));
}

function renderNav(path) {
  const top = '/' + (path.split('/')[1] || '');
  mount('#nav', NAV.map((n) => n.group
    ? h('div', { class: 'rail__group label' }, n.group)
    : h('a', {
      href: `#${n.path}`, 'aria-current': top === n.path ? 'page' : null, title: n.label,
      'data-optional': n.optional ? '' : null,
    }, icon(n.icon), h('span', { class: 'rail__text' }, n.label))));
}

async function route() {
  const token = ++navToken;
  const { path, query } = parseHash();
  renderNav(path);
  let match = null;
  for (const [re, load, keys = []] of ROUTES) {
    const m = path.match(re);
    if (m) { match = { load, params: Object.fromEntries(keys.map((k, i) => [k, decodeURIComponent(m[i + 1])])) }; break; }
  }
  try { cleanup?.(); } catch { /* view already gone */ }
  cleanup = null;
  const main = $('#main');
  document.body.classList.remove('is-ws');
  if (!match) {
    setTop({ crumbs: [{ label: 'Not found' }] });
    mount(main, h('div', { class: 'page' }, notice('warning', 'This address does not match a screen.', `No route for “${path}”.`, h('a', { class: 'btn', href: '#/overview' }, 'Go to overview'))));
    return;
  }
  main.setAttribute('aria-busy', 'true');
  try {
    const mod = await match.load();
    if (token !== navToken) return;
    const ctx = { main, params: match.params, query, setTop, go, setQuery, isCurrent: () => token === navToken };
    cleanup = (await mod.render(ctx)) || null;
  } catch (e) {
    if (token !== navToken) return;
    console.error(e);
    setTop({ crumbs: [{ label: 'Error' }] });
    mount(main, h('div', { class: 'page' }, notice('error', 'This screen could not load.', scrub(e.message),
      h('button', { class: 'btn', type: 'button', onclick: () => route() }, 'Retry'))));
  } finally {
    if (token === navToken) main.removeAttribute('aria-busy');
  }
  // Move focus to the content on navigation (not on first load) for screen-reader users.
  if (route.started && !main.contains(document.activeElement)) main.focus({ preventScroll: true });
  route.started = true;
  window.scrollTo(0, 0);
}

/** Error text without file-system paths or identifiers. */
export function scrub(msg = '') {
  return String(msg).replace(/(?:[A-Za-z]:)?[\\/][^\s:]+/g, '[path]').slice(0, 300);
}

// ---------------------------------------------------------------- shell chrome
function applyRail() {
  const collapsed = !!getPref('railCollapsed');
  $('#app').classList.toggle('is-collapsed', collapsed);
  const b = $('#collapse');
  b.setAttribute('aria-expanded', String(!collapsed));
  b.replaceChildren(icon(collapsed ? 'chevronRight' : 'chevronLeft', { size: 16 }), h('span', { class: 'rail__text' }, 'Collapse'));
  b.setAttribute('aria-label', collapsed ? 'Expand navigation' : 'Collapse navigation');
}

function applyNet() {
  const el = $('#net');
  const n = network();
  el.dataset.net = n;
  el.querySelector('span').textContent = n === 'online' ? 'Fixtures served locally' : 'Offline: cached data only';
}

const SHORTCUT_ROUTES = { o: '/overview', s: '/studies', r: '/reports', e: '/evaluation' };
let gPending = 0;
document.addEventListener('keydown', (e) => {
  if (isTyping(e) || e.ctrlKey || e.metaKey || e.altKey || dialogOpen()) return;
  if (e.key === 'g') { gPending = Date.now(); return; }
  if (gPending && Date.now() - gPending < 1200 && SHORTCUT_ROUTES[e.key]) { gPending = 0; go(SHORTCUT_ROUTES[e.key]); e.preventDefault(); return; }
  gPending = 0;
  if (e.key === '?') { import('./views/settings.js').then((m) => m.showShortcuts()); e.preventDefault(); }
});

applyGlobalPrefs();
applyRail();
applyNet();
$('#collapse').addEventListener('click', () => setPref('railCollapsed', !getPref('railCollapsed')));
onPref(() => { applyGlobalPrefs(); applyRail(); });
document.addEventListener('network', applyNet);
window.addEventListener('hashchange', route);
route();
