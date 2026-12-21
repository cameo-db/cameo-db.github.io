// Checks a built site in a browser. Every benchmark and study page must open without an error or a blank value,
// the Database must fold studies by campaign, a rule study must show code and no layer tabs, and the page's
// checker must agree with kit/cameo.py on every study file.
//   python3 tools/build_site.py _site && (cd _site && python3 -m http.server 8770 &) && node tests/site_check.js
// Needs Node with Playwright. Arguments: the site folder (default _site) and the address (default http://localhost:8770).
const { chromium } = require('playwright'); const fs = require('fs'), path = require('path'); const { execFileSync } = require('child_process');
const ROOT = path.resolve(__dirname, '..'), SITE = path.resolve(process.argv[2] || path.join(ROOT, '_site')), B = (process.argv[3] || 'http://localhost:8770') + '/index.html';
let fails = 0; const ok = (c, m) => { if (!c) { fails++; console.log('FAIL:', m); } };
(async () => {
  const b = await chromium.launch(); const p = await (await b.newContext({ viewport: { width: 1440, height: 1000 } })).newPage(); let errs = [];
  p.on('pageerror', e => errs.push(e.message)); p.on('console', m => { if (m.type() === 'error' && !/fonts\.g|ERR_|Failed to load resource/.test(m.text())) errs.push(m.text()); });
  const I = JSON.parse(fs.readFileSync(path.join(SITE, 'index.json'), 'utf8'));
  // text the depositor wrote may say NaN or TODO; only the page's own labels and values are checked
  const scan = async w => { const t = await p.locator('#app').evaluate(e => { const c = e.cloneNode(true); c.querySelectorAll('pre, code, .q, .finding, details.desc, .about-grid, .sec p').forEach(x => x.remove()); return c.textContent; });
    const m = t.replace(/NaN as 0/g, '').match(/\bundefined\b|\bNaN\b|\[object |not_reported|TODO_/); ok(!m && !errs.length, w + (m ? ': "' + m[0] + '" near "' + t.slice(Math.max(0, m.index - 50), m.index + 30).replace(/\s+/g, ' ') + '"' : '') + ' ' + errs.slice(0, 2).join(' | ')); errs = []; };
  const go = async (h, sel) => { await p.goto(B + h, { waitUntil: 'networkidle' }); await p.waitForSelector(sel, { timeout: 60000, state: 'attached' }); };
  await go('', '#totals'); ok(new RegExp(I.totals.studies + ' stud', 'i').test(await p.locator('#totals').innerText()), 'the front page counts the studies'); await scan('front page');
  await go('#/database', '.srow'); ok(await p.locator('.srow').count() === I.studies.length, 'the Database lists every study');
  const camps = new Set(I.studies.map(s => s.campaign || 'Other studies')).size;
  if (camps > 1 && I.studies.length > 12) { ok(await p.locator('.camp:not(.sub)').count() === camps && await p.locator('.camp[open]').count() === 0, 'studies are folded by campaign');
    const subs = await p.locator('.camp.sub').count(); if (subs) ok(await p.locator('.camp.sub .srow').count() > subs && (await p.locator('.camp.sub > summary .camp-t').first().textContent()) === 'Student searches', 'student searches are grouped inside their campaign');
    await p.fill('#browseq', I.studies[0].title.split(' ')[0]); await p.waitForTimeout(500); ok(await p.locator('.camp').count() === 0 || await p.locator('.camp:not([open])').count() === 0, 'a search opens the groups it matches'); await p.fill('#browseq', ''); }
  if (await p.locator('.camp-all').count()) { const n0 = await p.locator('.camp').first().locator('.srow').count(); await p.locator('.camp-all').first().check();
    ok(await p.locator('.camp').first().locator('.spick input:checked').count() === n0 && await p.locator('.spick input:checked').count() === n0 && !(await p.locator('.camp').first().evaluate(e => e.open)), 'one tick selects every study of a campaign, and only those, without unfolding it');
    await p.locator('.camp-all').first().uncheck(); ok(await p.locator('.spick input:checked').count() === 0, 'and one tick clears them'); }
  await scan('database');
  await go('#/leaderboards', '.lbitem'); { const groups = new Set(I.benchmarks.map(b => b.dataset_group || b.dataset || b.title)).size;
    ok(await p.locator('.lbgroup').count() === groups && await p.locator('.lbitem').count() === I.benchmarks.length, 'Leaderboards lists every benchmark under its dataset'); await scan('leaderboards'); }
  for (const x of I.benchmarks) { await go('#/b/' + x.id, '#board tbody tr'); await scan('benchmark ' + x.id); }
  for (const s of I.studies) { await go('#/s/' + s.id, '#tbl tbody tr'); await p.waitForTimeout(120); await p.locator('#tbl tbody tr').first().click(); await p.waitForTimeout(120); await scan('study ' + s.id);
    if (s.model_kind && s.model_kind !== 'network') { await p.click('#insp .itabs >> text=Model'); await p.waitForTimeout(100); ok(await p.locator('#mtab-diagram').count() === 0 && await p.locator('#insp pre.src').count() === 1, s.id + ': a ' + s.model_kind + ' shows its code and no layer tabs'); await p.click('#insp .itabs >> text=Summary'); } }
  const key = a => a.map(x => x.id + '|' + x.message).join('\n');
  for (const s of I.studies) { const f = path.join(ROOT, 'studies', s.id + '.json'); if (!fs.existsSync(f)) continue; let P; try { P = JSON.parse(execFileSync('python3', [path.join(ROOT, 'kit', 'cameo.py'), 'check', f, '--json'], { maxBuffer: 1 << 28 }).toString()); } catch (e) { P = JSON.parse(e.stdout.toString()); }
    const J = await p.evaluate(async u => checkStudy(toInternal(await (await fetch(u)).json())), 'studies/' + s.id + '.json');
    ok(J.star.level === P.star.level && key(J.blocking) === key(P.blocking) && key(J.suggested) === key(P.suggested), s.id + ': the page and cameo.py give the same report'); ok(P.ok, s.id + ' passes the check'); }
  console.log(fails ? fails + ' problem(s)' : 'all checks passed: ' + (2 + I.benchmarks.length + I.studies.length) + ' pages, ' + I.studies.length + ' study files'); await b.close(); process.exit(fails ? 1 : 0);
})();
