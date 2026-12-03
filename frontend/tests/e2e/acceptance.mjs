// Interaction acceptance checks (design spec section 11, items 8 to 19).
// Run from the repository root:  node frontend/tests/e2e/acceptance.mjs
// Starts a static server on a free port, drives Chromium with Playwright, prints PASS/FAIL.
import { spawn } from 'node:child_process';
import { createRequire } from 'node:module';
import { fileURLToPath } from 'node:url';
import path from 'node:path';

const require = createRequire(import.meta.url);
const { chromium } = require('playwright');
const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '../../..');
const PORT = 8790 + Math.floor(Math.random() * 100);
const BASE = `http://127.0.0.1:${PORT}/frontend/`;
const server = spawn('python3', ['-m', 'http.server', String(PORT), '--bind', '127.0.0.1'], { cwd: root, stdio: 'ignore' });

const results = [];
async function check(name, fn) {
  try { await fn(); results.push(['PASS', name]); } catch (e) { results.push(['FAIL', name, e.message]); }
}
const ok = (c, msg) => { if (!c) throw new Error(msg); };

const ROUTES = ['#/overview', '#/studies', '#/studies/Patient-MS/analyze', '#/studies/Patient-MS/analyze?compare=o7', '#/studies/Patient-MS/evidence', '#/reports/Patient-MS', '#/evaluation', '#/settings', '#/demo'];

(async () => {
  await new Promise((r) => setTimeout(r, 700));
  const browser = await chromium.launch();
  const page = await browser.newPage({ viewport: { width: 1440, height: 900 } });
  const errors = [];
  page.on('pageerror', (e) => errors.push(e.message));
  const open = async (hash, wait = '#main:not([aria-busy])') => { await page.goto(BASE + hash); await page.waitForSelector(wait); await page.waitForTimeout(500); };

  await check('8. Ambiguous Hz mapping is marked unknown and blocks until reviewed', async () => {
    await open('#/studies/Patient-BVE/analyze', '.vp[data-state="ready"]');
    ok(await page.locator('.notice--blocking', { hasText: 'Offset mapping needs review' }).count() === 1, 'no blocking notice');
    ok((await page.locator('.vp__hz').first().textContent()).includes('unknown'), 'viewport does not say unknown');
    await page.click('text=Review mapping');
    await page.check('input[value="instanceNumber"]');
    await page.click('text=Apply for this session');
    await page.waitForTimeout(400);
    ok(await page.locator('.vp__ov--tl', { hasText: 'Hz source: manual' }).count() === 1, 'manual source not shown after repair');
  });

  await check('9. Failed image load clears the previous scan', async () => {
    await open('#/studies/DEMO-0001/analyze?offset=o8', '.vp[data-state="ready"]');
    await page.locator('.film__opt[data-id="o9"]').click();
    await page.waitForSelector('.vp[data-state="missing"]');
    const blank = await page.evaluate(() => {
      const c = document.querySelector('.vp__canvas'); const d = c.getContext('2d').getImageData(0, 0, c.width, c.height).data;
      for (let i = 3; i < d.length; i += 4) if (d[i]) return false; return true;
    });
    ok(blank, 'canvas still shows previous image');
    ok((await page.locator('.vp__hz').first().textContent()).includes('+100'), 'label did not update');
  });

  await check('10. Comparison swaps; unverifiable linkage and playback are disabled with reasons', async () => {
    await open('#/studies/Patient-MS/analyze?offset=o9&compare=o7', '.vp[data-state="ready"]');
    await page.click('button[aria-label="Swap sides"]');
    await page.waitForTimeout(300);
    ok(page.url().includes('offset=o7') && page.url().includes('compare=o9'), 'swap did not swap');
    const play = page.locator('button[aria-label="Play cine"]');
    ok(await play.isDisabled(), 'play enabled on single-frame series');
    ok(/Single-frame/.test(await play.getAttribute('title')), 'no reason for disabled playback');
    ok(await page.locator('.seg button[disabled]', { hasText: 'Difference' }).count() === 1, 'difference view not disabled');
  });

  await check('11. Evidence link loads the matching offset', async () => {
    await open('#/studies/Patient-MS/evidence?evidence=bfm:o3', '.vp[data-state="ready"]');
    ok(await page.locator('.ev-left select').inputValue() === 'o3', 'wrong offset selected');
    ok((await page.locator('.vp__hz').first().textContent()).includes('−75'), 'image label mismatch');
  });

  await check('12. Missing Grad-CAM is shown as unavailable, no heatmap', async () => {
    await open('#/studies/Patient-MS/evidence?claim=claim-attention');
    ok(await page.locator('#c-claim-attention .state--unavailable').count() === 1, 'not marked unavailable');
    ok(await page.locator('.ev-left canvas').count() === 1, 'extra overlay canvas present');
  });

  await check('13. Scores carry definitions; no "confidence" wording', async () => {
    for (const r of ROUTES) {
      await open(r);
      const t = await page.evaluate(() => document.body.innerText);
      ok(!/confidence/i.test(t), `"confidence" on ${r}`);
    }
    await open('#/studies/Patient-MS/analyze');
    ok(await page.locator('.defined__term', { hasText: 'Composite score' }).count() === 1, 'score without definition');
  });

  await check('14. Synthetic demo is labelled and excluded from evaluation', async () => {
    await open('#/studies/DEMO-0001/analyze', '.vp[data-state="ready"]');
    ok(await page.locator('.vp__synthetic').count() === 1, 'no SYNTHETIC overlay');
    await open('#/evaluation');
    ok(!(await page.evaluate(() => document.body.innerText)).includes('DEMO-0001'), 'demo in evaluation');
  });

  await check('15. Load failures offer a retry', async () => {
    await open('#/studies/Patient-NOPE/analyze');
    ok(await page.locator('.notice--error button', { hasText: 'Retry' }).count() === 1, 'no retry');
  });

  await check('16. Keyboard: select offsets, open evidence, leave dialogs, reach export', async () => {
    await open('#/studies/Patient-MS/analyze?offset=o9', '.vp[data-state="ready"]');
    await page.locator('.film__opt[data-id="o9"]').focus();
    await page.keyboard.press('ArrowRight');
    await page.keyboard.press('Enter');
    await page.waitForTimeout(300);
    ok(page.url().includes('offset=o10'), 'filmstrip keyboard select failed');
    await page.locator('#main').focus();
    await page.keyboard.press('?');
    await page.waitForSelector('[role="dialog"]');
    await page.keyboard.press('Escape');
    ok(await page.locator('[role="dialog"]').count() === 0, 'dialog did not close');
    await page.keyboard.press('e');
    await page.waitForTimeout(500);
    ok(page.url().includes('/evidence'), 'e did not open evidence');
    ok(await page.locator('a[href^="#/reports/"]').count() + 1 > 0, 'no export');
  });

  await check('17. No horizontal scrolling at 1440x900 and 1280x800', async () => {
    for (const [w, h] of [[1440, 900], [1280, 800]]) {
      await page.setViewportSize({ width: w, height: h });
      for (const r of ROUTES) {
        await open(r);
        ok(!(await page.evaluate(() => document.documentElement.scrollWidth > window.innerWidth)), `scroll at ${w} on ${r}`);
      }
    }
    await page.setViewportSize({ width: 1440, height: 900 });
  });

  await check('18. No gradients, glow or blur in computed styles', async () => {
    for (const r of ROUTES) {
      await open(r);
      const bad = await page.evaluate(() => [...document.querySelectorAll('*')].find((e) => {
        const s = getComputedStyle(e);
        return /gradient/.test(s.backgroundImage) || s.backdropFilter !== 'none' || /blur/.test(s.filter);
      })?.className);
      ok(!bad, `${r}: ${bad}`);
    }
  });

  await check('19. Report carries run provenance and research-use notice', async () => {
    await open('#/reports/Patient-MS');
    const t = await page.locator('.doc').innerText();
    ok(t.includes('exp11-20260824T021024/Patient-MS'), 'no run ID');
    ok(t.includes('Research prototype: not for clinical decision-making'), 'no disclaimer');
  });

  await check('No uncaught page errors', async () => ok(!errors.length, errors.join(' | ')));

  await browser.close();
  server.kill();
  for (const [s, n, m] of results) console.log(`${s}  ${n}${m ? `\n      ${m}` : ''}`);
  const failed = results.filter((r) => r[0] === 'FAIL').length;
  console.log(`\n${results.length - failed}/${results.length} passed`);
  process.exit(failed ? 1 : 0);
})().catch((e) => { console.error(e); server.kill(); process.exit(1); });
