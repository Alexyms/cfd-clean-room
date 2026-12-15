// The page opened in a desktop browser with its networking refused (prompt 113, DoD 4 to 6).
//
//   node docs/reports/probe113/browser113.mjs URL OUT.json [SCREENSHOT.png]
//
// Starts Chrome headless with every network request sent to a closed local
// port and every host name unresolvable, and drives it over the DevTools
// protocol on a pipe (no debugging port is opened). It records every request
// the page makes, waits for the page to say it is ready, reads the four
// sentences, takes a screenshot of the whole page when asked, and times each
// control with the page's own `decisionPage.timeControls` (REQ-U04).

import { spawn } from "node:child_process";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";

const CHROME = process.env.CHROME || "C:/Program Files/Google/Chrome/Application/chrome.exe";
const [url, out, shot] = process.argv.slice(2);
const profile = fs.mkdtempSync(path.join(os.tmpdir(), "browser113-"));
const chrome = spawn(
  CHROME,
  [
    "--headless=new",
    "--no-first-run",
    "--no-default-browser-check",
    `--user-data-dir=${profile}`,
    "--proxy-server=127.0.0.1:9",
    // Served from a local static server: that server alone bypasses the refusal.
    `--proxy-bypass-list=<-loopback>${url.startsWith("http") ? ";" + new URL(url).host : ""}`,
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
  const result = await call(
    "Runtime.evaluate",
    { expression, awaitPromise: true, returnByValue: true },
    session
  );
  if (result.exceptionDetails) throw new Error(JSON.stringify(result.exceptionDetails));
  return result.result.value;
}

const pause = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

try {
  const version = await call("Browser.getVersion");
  const { targetInfos } = await call("Target.getTargets");
  const page = targetInfos.find((t) => t.type === "page");
  const { sessionId } = await call("Target.attachToTarget", { targetId: page.targetId, flatten: true });
  await call("Network.enable", {}, sessionId);
  await call("Page.enable", {}, sessionId);
  await call("Page.navigate", { url }, sessionId);
  let ready = false;
  for (let i = 0; i < 120 && !ready; i++) {
    await pause(500);
    ready = await evaluate(sessionId, "document.body && document.body.dataset.ready === 'true'");
  }
  if (!ready) throw new Error("the page never said it was ready");
  const sentences = await evaluate(
    sessionId,
    "Object.fromEntries(['placement','coverage','backtrack','clean'].map(k => [k, document.getElementById('answer-' + k).textContent]))"
  );
  const loadTiming = await evaluate(sessionId, "document.getElementById('timing').textContent");
  if (shot) {
    const size = await evaluate(
      sessionId,
      "({w: document.documentElement.scrollWidth, h: document.documentElement.scrollHeight})"
    );
    const image = await call(
      "Page.captureScreenshot",
      {
        format: "png",
        captureBeyondViewport: true,
        clip: { x: 0, y: 0, width: size.w, height: size.h, scale: 1 },
      },
      sessionId
    );
    fs.writeFileSync(shot, Buffer.from(image.data, "base64"));
  }
  const timing = await evaluate(sessionId, "decisionPage.timeControls(3)");
  const requests = events
    .filter((e) => e.method === "Network.requestWillBeSent")
    .map((e) => e.params.request.url);
  const failed = events
    .filter((e) => e.method === "Network.loadingFailed")
    .map((e) => e.params.errorText);
  const record = {
    url,
    browser: version.product,
    userAgent: timing.userAgent,
    networking: "refused: proxy 127.0.0.1:9 for every request, every host name unresolvable",
    requests,
    failed,
    sentences,
    loadTiming,
    slowest: timing.slowest,
    timings: timing.all,
    when: new Date().toISOString(),
  };
  fs.writeFileSync(out, JSON.stringify(record, null, 1) + "\n");
  console.log(JSON.stringify({ requests, slowest: timing.slowest }, null, 1));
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
