// decision.js against the Python reference's answers (prompt 113; REQ-D07).
//
//   node tests/js/parity.mjs DATA.js CASES.json EXPECTED.bin [DECISION.js]
//
// DATA.js is the page's data (scripts/page_data.py); CASES.json and
// EXPECTED.bin hold, for each case, its arguments and the reference's answers,
// written by tests/test_decision_page.py from the batch file itself. Every
// value of every answer is compared, none sampled: a number within the stated
// tolerance, a non-finite value as the same kind (+inf, -inf, NaN), an index
// or a flag exactly. Prints a summary as JSON; exits 1 when any value differs.

import fs from "node:fs";
import path from "node:path";
import vm from "node:vm";
import { createRequire } from "node:module";
import { fileURLToPath } from "node:url";

const require = createRequire(import.meta.url);
const HERE = path.dirname(fileURLToPath(import.meta.url));
const [dataPath, casesPath, expectedPath, decisionArg] = process.argv.slice(2);
const decisionPath = path.resolve(
  decisionArg || path.join(HERE, "..", "..", "site", "decision_tools", "decision.js")
);
const D = require(decisionPath);

// The stated tolerance: seconds for a time, a fraction for a share.
const ABSOLUTE = 1e-9;
const RELATIVE = 1e-12;

function loadData(file) {
  // The data file sets globalThis.DECISION_DATA: in a context of its own,
  // globalThis is the sandbox.
  const sandbox = {};
  vm.runInNewContext(fs.readFileSync(file, "utf8"), sandbox);
  return sandbox.DECISION_DATA;
}

function same(got, want) {
  if (Number.isNaN(want)) return Number.isNaN(got);
  if (!Number.isFinite(want)) return got === want;
  if (!Number.isFinite(got)) return false;
  return Math.abs(got - want) <= ABSOLUTE + RELATIVE * Math.abs(want);
}

const R = await D.loadRecords(loadData(dataPath));
const cases = JSON.parse(fs.readFileSync(casesPath, "utf8"));
const raw = fs.readFileSync(expectedPath);
const expected = new Float64Array(raw.buffer, raw.byteOffset, raw.byteLength / 8);

function want(slot) {
  return expected.subarray(slot.offset, slot.offset + slot.length);
}

function weightsOf(c) {
  return c.regions == null ? null : D.regionWeights(R, c.regions);
}

function run(c) {
  switch (c.kind) {
    case "detection":
      return { time: D.detectionTimes(R, c.sensors, c.floor, c.size) };
    case "coverage": {
      const got = D.coverage(R, c.sensors, c.floor, c.size, weightsOf(c), c.budget);
      return { share: [got.share], time: got.time, detected: got.detected };
    }
    case "greedy": {
      const got = D.greedy(R, c.count, c.floor, c.size, weightsOf(c), c.budget);
      return { sensors: got.sensors, shares: got.shares };
    }
    case "backtrack": {
      const detections = new Map(c.detections.map(([p, t]) => [p, t]));
      const got = D.backtrack(R, c.layout, detections, c.floor, c.size_range, c.tolerance, c.window);
      return {
        consistent: got.consistent,
        size: got.size,
        release_time: got.releaseTime,
        spread: got.spread,
        earliest: got.earliest,
        latest: got.latest,
        // Prompt 122: the region's spread and the release-time interval.
        region_spread: [D.regionSpread(R, got.consistent)],
        interval: D.releaseInterval(got),
      };
    }
    case "clean":
      return { time: D.cleanTimes(R, c.size, c.limit, c.hold) };
    case "weights":
      return { weights: D.regionWeights(R, c.regions) };
    case "median":
      // JSON holds no infinity: null stands for one.
      return { median: [D.median(c.values.map((v) => (v === null ? Infinity : v)))] };
    case "spread":
      return { region_spread: [D.regionSpread(R, Uint8Array.from(c.consistent))] };
    case "percentile":
      return { percentile: [D.percentile(c.values.map((v) => (v === null ? Infinity : v)), c.percent)] };
    default:
      throw new Error(`unknown case ${c.kind}`);
  }
}

let compared = 0;
const differences = [];
for (const [n, c] of cases.entries()) {
  if (c.refused) {
    // The reference refuses this case (a level below the ladder): so must the page.
    let refused = false;
    try {
      run(c);
    } catch (error) {
      refused = error instanceof RangeError;
    }
    compared += 1;
    if (!refused) differences.push({ case: n, kind: c.kind, field: "refusal" });
    continue;
  }
  let got;
  try {
    got = run(c);
  } catch (error) {
    differences.push({ case: n, kind: c.kind, error: String(error) });
    continue;
  }
  for (const [field, slot] of Object.entries(c.expected)) {
    const values = want(slot);
    const mine = got[field];
    if (!mine || mine.length !== values.length) {
      differences.push({ case: n, kind: c.kind, field, lengths: [mine ? mine.length : null, values.length] });
      continue;
    }
    for (let i = 0; i < values.length; i++) {
      compared += 1;
      const exact = field === "sensors" || field === "detected" || field === "consistent";
      const ok = exact ? Number(mine[i]) === values[i] : same(Number(mine[i]), values[i]);
      if (!ok && differences.length < 50) {
        differences.push({ case: n, kind: c.kind, field, index: i, got: String(mine[i]), want: String(values[i]) });
      } else if (!ok) {
        differences.push(null);
      }
    }
  }
}

// REQ-U03: the words for a capped spot and for a level outside the records' range.
// A capped spot is "not shown clean within the run, at least" a bound that is
// no later than what its run confirms, its last reading less the hold, read
// here from the records, and within one step of the words' rounding of it.
function boundOk(text, confirmed) {
  const found = /^not shown clean within the run, at least (\d+(?:\.\d+)?) (s|minutes)$/.exec(text);
  if (!found) return false;
  const seconds = Number(found[1]) * (found[2] === "s" ? 1 : 60);
  const step = found[2] === "s" ? 1 : 6;
  return seconds <= confirmed && seconds > confirmed - step;
}
const words = [];
for (const c of cases.filter((x) => x.kind === "clean" && x.capped_spot != null)) {
  const clean = D.cleanTimes(R, c.size, c.limit, c.hold);
  const s = c.capped_spot;
  const text = D.cleanWords(R, s, clean[s]);
  words.push({
    check: "capped",
    spot: s,
    text,
    ok: !Number.isFinite(clean[s]) && boundOk(text, R.runEnd[s] - R.hold),
  });
}
const outside = cases.find((x) => x.kind === "coverage" && x.refused);
if (outside) {
  const sensors = outside.sensors.length ? outside.sensors : [0];
  const state = {
    sensors,
    count: 1,
    floor: outside.floor,
    size: outside.size,
    budget: null,
    regions: [],
    tolerance: R.tolerance,
    sizeRange: R.sizeRange,
    mode: "spot",
    releaseSpot: 0,
    detections: new Map(),
    cleanSpot: 0,
  };
  const result = D.answer(R, state);
  const texts = [result.sentences.placement, result.sentences.coverage, result.sentences.backtrack];
  words.push({
    check: "outside",
    texts,
    ok: result.outside && texts.every((t) => t.includes(D.OUTSIDE) && !/\d+(\.\d+)?%/.test(t)),
  });
}
for (const w of words) if (!w.ok) differences.push({ words: w });

const summary = {
  decision: path.basename(decisionPath),
  cases: cases.length,
  compared,
  differences: differences.filter((d) => d !== null).length + differences.filter((d) => d === null).length,
  first: differences.filter((d) => d !== null).slice(0, 10),
  words,
  tolerance: { absolute: ABSOLUTE, relative: RELATIVE },
};
console.log(JSON.stringify(summary));
// exitCode, not exit(): a pipe write is asynchronous on Linux, and exit() drops what is still queued.
process.exitCode = summary.differences === 0 ? 0 : 1;
