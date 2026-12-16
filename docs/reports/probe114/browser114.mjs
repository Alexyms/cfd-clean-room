// Prompt 114: the two rooms and their comparison in Chrome, double-clicked, networking refused.
//
//   node docs/reports/probe114/browser114.mjs URL OUT.json SHOTS_DIR
//
// As probe113's browser113c.mjs: Chrome headless, every request sent to a
// closed local port and every host name unresolvable, driven over the DevTools
// protocol on a pipe (no debugging port). It reads the purpose-built room's
// default sentences and the comparison, takes a screenshot of each room and of
// the comparison (rooms_purpose_built.png, rooms_adapted.png,
// rooms_comparison.png in SHOTS_DIR), times the switch between rooms and the
// best layout of 50 sensors on each room (REQ-U04, from the change to the next
// frame painted), and records every request the page made.

import { spawn } from "node:child_process";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";

const CHROME = process.env.CHROME || "C:/Program Files/Google/Chrome/Application/chrome.exe";
const [url, out, shots] = process.argv.slice(2);
const profile = fs.mkdtempSync(path.join(os.tmpdir(), "browser114-"));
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

async function screenshot(session, file, id = null) {
  const size = await evaluate(
    session,
    id
      ? `(() => { const r = document.getElementById(${JSON.stringify(id)}).getBoundingClientRect(); return {x: r.left + scrollX, y: r.top + scrollY, w: r.width, h: r.height}; })()`
      : "({x: 0, y: 0, w: document.documentElement.scrollWidth, h: document.documentElement.scrollHeight})"
  );
  const image = await call(
    "Page.captureScreenshot",
    { format: "png", captureBeyondViewport: true, clip: { x: size.x, y: size.y, width: size.w, height: size.h, scale: 1 } },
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
  const frame = "new Promise(r => requestAnimationFrame(() => setTimeout(r, 50)))";
  const READ = `(() => ({
    room: document.getElementById('answers-room').textContent,
    sentences: ${SENTENCES},
    compare_words: document.getElementById('compare-words').textContent,
    compare_rows: ['compare-coverage-body', 'compare-clean-body'].map(id => [...document.getElementById(id).children].map(r => [...r.children].map(c => c.textContent))),
  }))()`;
  const purposeBuilt = await evaluate(sessionId, READ);
  await screenshot(sessionId, "rooms_purpose_built.png");
  await screenshot(sessionId, "rooms_comparison.png", "compare");
  // The switch timed from the click to the next frame painted.
  const timed = async (expression) =>
    evaluate(
      sessionId,
      `(async () => { const t0 = performance.now(); ${expression}; await new Promise(r => requestAnimationFrame(r)); return performance.now() - t0; })()`
    );
  const switches = [];
  for (let n = 0; n < 3; n++) {
    switches.push(await timed("document.getElementById('room-adapted').click()"));
    switches.push(await timed("document.getElementById('room-purpose_built').click()"));
  }
  await evaluate(sessionId, "document.getElementById('room-adapted').click()");
  await evaluate(sessionId, frame);
  const adapted = await evaluate(sessionId, READ);
  await screenshot(sessionId, "rooms_adapted.png");
  const set = (id, value) =>
    `(() => { const b = document.getElementById('${id}'); b.value = '${value}'; b.dispatchEvent(new Event('input', {bubbles: true})); b.dispatchEvent(new Event('change', {bubbles: true})); })()`;
  const fifty = {};
  for (const room of ["adapted", "purpose_built"]) {
    await evaluate(sessionId, `document.getElementById('room-${room}').click()`);
    await evaluate(sessionId, frame);
    fifty[room] = [];
    for (let n = 0; n < 3; n++) {
      fifty[room].push(await timed(set("count", "50")));
      fifty[room].push(await timed(set("count", "4")));
    }
  }
  const compareTimes = [];
  for (let n = 0; n < 3; n++) {
    compareTimes.push(await timed(set("compare-size", "3")));
    compareTimes.push(await timed(set("compare-size", "1")));
  }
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
    purpose_built: purposeBuilt,
    adapted,
    timings_ms: { room_switch: switches, count_50: fifty, comparison_size: compareTimes },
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
