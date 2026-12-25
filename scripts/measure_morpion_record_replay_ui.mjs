// Owner-run browser probe. Uses existing Chrome's local DevTools pipe, no npm/CDN.
import {spawn, spawnSync} from 'node:child_process';
import {openSync, closeSync, writeFileSync, mkdtempSync, rmSync} from 'node:fs';
import {join} from 'node:path';
import {performance} from 'node:perf_hooks';

const [url, output, attempt] = process.argv.slice(2);
if (!url || !output || !attempt) throw Error('Expected URL OUTPUT ATTEMPT');
const binary = ['google-chrome', 'chromium'].find(name => spawnSync('which', [name]).status === 0);
if (!binary) throw Error('No existing local Chrome');
// Chrome singleton sockets have a strict Unix path limit. Keep transient socket
// files short even when the retained evidence directory has a long name.
const socketRoot = mkdtempSync('/tmp/mrr-');
const log = openSync(join(output, `chrome-${attempt}.log`), 'w');
const browser = spawn(binary, [
  '--headless', '--no-sandbox', '--disable-gpu', '--disable-background-networking',
  '--no-first-run', '--no-default-browser-check', '--disable-extensions',
  '--host-resolver-rules=MAP * ~NOTFOUND, EXCLUDE 127.0.0.1',
  '--remote-debugging-pipe', '--window-size=1440,1100',
  `--user-data-dir=${join(output, `chrome-profile-${attempt}`)}`, 'about:blank',
], {stdio: ['ignore', log, log, 'pipe', 'pipe'], env: {...process.env, TMPDIR: socketRoot}});
let sequence = 0, pending = new Map(), buffer = '';
const rejectPending = error => {
  for (const {reject, timer} of pending.values()) { clearTimeout(timer); reject(error); }
  pending.clear();
};
browser.on('error', rejectPending);
browser.stdio[3].on('error', rejectPending);
browser.stdio[4].on('error', rejectPending);
browser.on('exit', (code, signal) => rejectPending(Error(`Chrome exited: ${code ?? signal}; inspect chrome log`)));

browser.stdio[4].on('data', chunk => {
  buffer += chunk.toString();
  let end;
  while ((end = buffer.indexOf('\0')) >= 0) {
    const message = JSON.parse(buffer.slice(0, end));
    buffer = buffer.slice(end + 1);
    if (pending.has(message.id)) {
      const {resolve, reject, timer} = pending.get(message.id);
      clearTimeout(timer); pending.delete(message.id);
      if (message.error) reject(Error(JSON.stringify(message.error))); else resolve(message.result);
    }
  }
});
const cdp = (method, params = {}, sessionId) => new Promise((resolve, reject) => {
  const id = ++sequence;
  const timer = setTimeout(() => { pending.delete(id); reject(Error(`CDP timeout: ${method}`)); }, 35000);
  pending.set(id, {resolve, reject, timer});
  browser.stdio[3].write(JSON.stringify({id, method, params, sessionId}) + '\0');
});
let session;
const evaluate = async expression => {
  const result = await cdp('Runtime.evaluate', {expression, awaitPromise: true, returnByValue: true}, session);
  if (result.exceptionDetails) throw Error(JSON.stringify(result.exceptionDetails));
  return result.result.value;
};
// Bounded DOM readiness, not a backend process/log monitor.
const wait = expression => evaluate(`new Promise((resolve, reject) => {
  const start = performance.now();
  const check = () => {
    try { if (${expression}) return resolve(true); } catch (_) {}
    if (performance.now() - start > 30000) return reject(Error('UI readiness timeout'));
    setTimeout(check, 25);
  }; check();
})`);
const frameExpression = `document.querySelector('iframe[title*="morpion_record_replay"]')?.contentWindow`;
try {
  const {targetId} = await cdp('Target.createTarget', {url: 'about:blank'});
  session = (await cdp('Target.attachToTarget', {targetId, flatten: true})).sessionId;
  await cdp('Page.enable', {}, session);
  const firstRequest = performance.now();
  await cdp('Page.navigate', {url}, session);
  await wait(`[...document.querySelectorAll('label')].some(e => e.textContent.trim() === 'Record')`);
  const overviewReady = performance.now();
  const recordRequested = performance.now();
  await evaluate(`[...document.querySelectorAll('label')].find(e => e.textContent.trim() === 'Record').click()`);
  await wait(`${frameExpression}?.morpionReplayTimings?.render_ms !== null && ${frameExpression}?.document.querySelector('#board svg')`);
  const recordReady = performance.now();
  const measurements = await evaluate(`(async () => {
    const frame = ${frameExpression};
    const doc = frame.document;
    const clickToFrame = async id => {
      const start = performance.now();
      doc.getElementById(id).click();
      await new Promise(resolve => frame.requestAnimationFrame(() => frame.requestAnimationFrame(resolve)));
      return performance.now() - start;
    };
    const navigation = [];
    for (let i = 0; i < 20; i++) navigation.push(await clickToFrame(i % 2 ? 'next' : 'previous'));
    const jumpStart = performance.now();
    const slider = doc.getElementById('jump');
    slider.value = Math.floor(Number(slider.max) / 2);
    slider.dispatchEvent(new frame.Event('input', {bubbles: true}));
    await new Promise(resolve => frame.requestAnimationFrame(() => frame.requestAnimationFrame(resolve)));
    return {
      browser_first_render_ms: frame.morpionReplayTimings.render_ms,
      click_to_two_animation_frames_ms: navigation,
      slider_to_two_animation_frames_ms: performance.now() - jumpStart,
      move_counter: doc.getElementById('counter').textContent,
      note: 'Actual headless browser frames on this machine; excludes physical display/input latency.'
    };
  })()`);
  const result = {
    server_to_overview_ms: overviewReady - firstRequest,
    first_record_request_to_ready_ms: recordReady - recordRequested,
    ...measurements,
    page_text: await evaluate('document.body.innerText'),
  };
  const screenshot = await cdp('Page.captureScreenshot', {format: 'png'}, session);
  writeFileSync(join(output, `record-${attempt}.png`), Buffer.from(screenshot.data, 'base64'));
  writeFileSync(join(output, `ui-${attempt}.json`), JSON.stringify(result, null, 2));
  console.log(`Saved ui-${attempt}.json and record-${attempt}.png`);
} finally {
  for (const {timer} of pending.values()) clearTimeout(timer);
  pending.clear();
  browser.kill('SIGTERM');
  await new Promise(resolve => { browser.once('exit', resolve); setTimeout(() => { browser.kill('SIGKILL'); resolve(); }, 3000).unref(); });
  closeSync(log);
  rmSync(socketRoot, {recursive: true, force: true});
}
