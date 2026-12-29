// Record the running operator application in a fresh browser: every frame is the real page, live.
// node scripts/record_app.mjs PLAYWRIGHT_CORE_DIR URL OUT_DIR '{"method":"A*","environment":"boxhagen-busy","seed":"1","condition":"normal","battery":"full"}' [options JSON]
import { createRequire } from 'module'; import fs from 'fs';
const [, , lib, url, out, setup, opt = '{}'] = process.argv; const { chromium } = createRequire(import.meta.url)(lib); const o = { tail: 4, truth: false, max: 200, ...JSON.parse(opt) };
fs.mkdirSync(out, { recursive: true }); const b = await chromium.launch({ channel: 'chrome', headless: true }); const p = await b.newPage({ viewport: { width: 1920, height: 988 } });
await p.goto(url); await p.addStyleTag({ content: 'html { zoom: 1.25 }' }); await p.waitForFunction(() => document.querySelector('select[name=method]').options.length > 0); const c = await p.context().newCDPSession(p); let n = 0; const times = [];
c.on('Page.screencastFrame', async f => { fs.writeFileSync(`${out}/${String(n++).padStart(5, '0')}.jpg`, Buffer.from(f.data, 'base64')); times.push(f.metadata.timestamp); await c.send('Page.screencastFrameAck', { sessionId: f.sessionId }).catch(() => {}); });
await c.send('Page.startScreencast', { format: 'jpeg', quality: 92, maxWidth: 1920, maxHeight: 988, everyNthFrame: 2 });
for (const [k, v] of Object.entries(JSON.parse(setup))) { const s = p.locator(`[name=${k}]`); if (k === 'seed') await s.fill(String(v)); else await s.selectOption(v); await p.waitForTimeout(350); }
if (o.truth) await p.check('#truth'); await p.click('button.go'); const t0 = Date.now(); let state; const clock = [];
await p.waitForTimeout(1500);
do { await p.waitForTimeout(200); state = await (await fetch(url + '/api/state')).json(); clock.push([Date.now() / 1000, state.status, state.t]); if (o.stopAt && state.t > o.stopAt) { await p.click('#stop'); o.stopAt = 0; } } while (!['finished', 'error', 'cancelled'].includes(state.status) && (Date.now() - t0) / 1000 < o.max);
await p.waitForTimeout(1000 * o.tail); await c.send('Page.stopScreencast'); await b.close(); fs.writeFileSync(`${out}/times.json`, JSON.stringify({ times, clock, result: state.result, setup: state.setup, events: state.events })); console.log(n, 'frames', state.status, state.result?.outcome, state.t);
