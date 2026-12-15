// Round 2 (prompt 113c): the page in Chrome, double-clicked, networking refused.
//
//   node docs/reports/probe113/browser113c.mjs URL OUT.json SHOTS_DIR
//
// As browser113b.mjs: Chrome headless, every request sent to a closed local
// port and every host name unresolvable, driven over the DevTools protocol on
// a pipe (no debugging port). It reads the default state's sentences, then
// chooses "Detections I enter" (the demonstration's detections carried over)
// and types a noise floor of 0.00005, as a reader does (the box's value set
// and its change event fired). It records the tracing's sentence, its detail
// line, whether the page computed a tracing, and a screenshot,
// floor_low_113c.png in SHOTS_DIR. The controls are not timed again.

import { spawn } from "node:child_process";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";

const CHROME = process.env.CHROME || "C:/Program Files/Google/Chrome/Application/chrome.exe";
const [url, out, shots] = process.argv.slice(2);
const profile = fs.mkdtempSync(path.join(os.tmpdir(), "browser113c-"));
const chrome = spawn(
  CHROME,
  [
    "--headless=new",
    "--no-first-run",
    "--no-default-browser-check",
    `--user-data-dir=${profile}`,
    "--proxy-server=127.0.0.1:9",
    "--proxy-bypass-list=<-loopback>",
    "--host-resolver-rules=MAP * ~NOTFOUND, EXCLUDE 127.0.0.1",
    "--window-size=1400,1000",
    "--remote-debugging-pipe",
    "about:blank",
  ],
  { stdio: ["ignore", "ignore", "ignore", "pipe", "pipe"] }
);
const send = chrome.stdio[3];
const receive = chrome.stdio[4];
let next = 1;
const waiting = new Map();
const events = [];
let buffer = "";
receive.on("data", (chunk) => {
  buffer += chunk.toString("utf8");
  let end;
  while ((end = buffer.indexOf("\0")) >= 0) {
    const message = JSON.parse(buffer.slice(0, end));
    buffer = buffer.slice(end + 1);
    if (message.id && waiting.has(message.id)) {
      const { resolve, reject } = waiting.get(message.id);
      waiting.delete(message.id);
      if (message.error) reject(new Error(JSON.stringify(message.error)));
      else resolve(message.result);
    } else if (message.method) {
      events.push(message);
    }
  }
});

function call(method, params = {}, sessionId = undefined) {
  const id = next++;
  send.write(JSON.stringify({ id, method, params, sessionId }) + "\0");
  return new Promise((resolve, reject) => waiting.set(id, { resolve, reject }));
}

async function evaluate(session, expression) {
  const result = await call("Runtime.evaluate", { expression, awaitPromise: true, returnByValue: true }, session);
  if (result.exceptionDetails) throw new Error(JSON.stringify(result.exceptionDetails));
  return result.result.value;
}

const pause = (ms) => new Promise((resolve) => setTimeout(resolve, ms));
const SENTENCES =
  "Object.fromEntries(['placement','coverage','backtrack','clean'].map(k => [k, document.getElementById('answer-' + k).textContent]))";

async function load(session) {
  await call("Page.navigate", { url }, session);
  for (let i = 0; i < 120; i++) {
    await pause(500);
    if (await evaluate(session, "document.body && document.body.dataset.ready === 'true'")) return;
  }
  throw new Error("the page never said it was ready");
}

async function screenshot(session, file) {
  const size = await evaluate(session, "({w: document.documentElement.scrollWidth, h: document.documentElement.scrollHeight})");
  const image = await call(
    "Page.captureScreenshot",
    { format: "png", captureBeyondViewport: true, clip: { x: 0, y: 0, width: size.w, height: size.h, scale: 1 } },
    session
  );
  fs.writeFileSync(path.join(shots, file), Buffer.from(image.data, "base64"));
}

try {
  const version = await call("Browser.getVersion");
  const { targetInfos } = await call("Target.getTargets");
  const target = targetInfos.find((t) => t.type === "page");
  const { sessionId } = await call("Target.attachToTarget", { targetId: target.targetId, flatten: true });
  await call("Network.enable", {}, sessionId);
  await call("Page.enable", {}, sessionId);
  await call("Runtime.enable", {}, sessionId);
  await load(sessionId);
  const sentences = await evaluate(sessionId, SENTENCES);
  await evaluate(sessionId, "document.getElementById('mode-detections').click()");
  await evaluate(sessionId, "new Promise(r => requestAnimationFrame(() => setTimeout(r, 50)))");
  const carried = await evaluate(sessionId, "decisionPage.page.state.detections.size");
  await evaluate(
    sessionId,
    "(() => { const b = document.getElementById('floor'); b.value = '0.00005'; b.dispatchEvent(new Event('input', {bubbles: true})); b.dispatchEvent(new Event('change', {bubbles: true})); })()"
  );
  await evaluate(sessionId, "new Promise(r => requestAnimationFrame(() => setTimeout(r, 50)))");
  const low = await evaluate(
    sessionId,
    `(() => {
      const res = decisionPage.page.result;
      return {
        floor: decisionPage.page.state.floor,
        mode: decisionPage.page.state.mode,
        detections_carried: decisionPage.page.state.detections.size,
        sentence: document.getElementById('answer-backtrack').textContent,
        lead: document.getElementById('lead-backtrack').textContent,
        detail: document.getElementById('backtrack-detail').textContent,
        refused: res ? res.refused.backtrack : null,
        traced: res ? Boolean(res.backtrack) : null,
        status_hidden: document.getElementById('status').hidden,
      };
    })()`
  );
  await screenshot(sessionId, "floor_low_113c.png");
  const requests = events.filter((e) => e.method === "Network.requestWillBeSent").map((e) => e.params.request.url);
  const errors = events
    .filter((e) => e.method === "Runtime.exceptionThrown")
    .map((e) => e.params.exceptionDetails.text + " " + (e.params.exceptionDetails.exception || {}).description);
  const record = {
    url,
    browser: version.product,
    networking: "refused: proxy 127.0.0.1:9 for every request, every host name unresolvable",
    requests: [...new Set(requests)],
    errors,
    sentences,
    detections_carried: carried,
    floor_low: low,
    when: new Date().toISOString(),
  };
  fs.writeFileSync(out, JSON.stringify(record, null, 1) + "\n");
  console.log(JSON.stringify(record, null, 1));
} finally {
  const exited = new Promise((resolve) => chrome.on("exit", resolve));
  await Promise.race([call("Browser.close").catch(() => {}), pause(5000)]);
  await Promise.race([exited, pause(5000)]);
  chrome.kill();
  await pause(500);
  try {
    fs.rmSync(profile, { recursive: true, force: true, maxRetries: 5, retryDelay: 200 });
  } catch {
    // The profile is a temporary folder; one Windows still holds open is left for its cleaner.
  }
}
