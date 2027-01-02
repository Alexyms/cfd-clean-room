/*
 * The decision tools' arithmetic in the browser (prompt 113; REQ-D03 to REQ-D07).
 *
 * Plain functions of the release records and the reader's choices, with no
 * dependence on the page, so Node runs this same file against the Python
 * reference (tests/js/parity.mjs). Each function follows its namesake in
 * src/decision_reference.py line by line: the same rules, the same order of
 * operations, the same ties. Two rules every function shares:
 *
 * - Linearity. A release `size` times the unit reaches a level L exactly when
 *   the unit release reaches L / size; every question is asked of the unit
 *   records at a level per unit release.
 * - Between ladder levels, a time is the straight line between the times at
 *   the two levels around it, with the natural logarithm of the level as the
 *   abscissa. Above the highest level a reading reached, its peak and the
 *   peak's time close the bracket; past the peak the level is never reached.
 *
 * Times are seconds from the release's start. Infinity means never: a sensor
 * that never detects, a room not clean by the run's end less the hold.
 *
 * The file is a classic script, not a module: a browser refuses a module
 * script from a page opened from a folder. In a page it sets
 * `globalThis.Decision`; under Node it is `module.exports`.
 */
(function (root, factory) {
  "use strict";
  const api = factory();
  if (typeof module === "object" && module.exports) {
    module.exports = api;
  } else {
    root.Decision = api;
  }
})(typeof globalThis !== "undefined" ? globalThis : this, function () {
  "use strict";

  const OUTSIDE = "outside the range the runs cover";
  // The label of a share scored on the releases its layout was chosen on (REQ-U05).
  const IN_SAMPLE = "scored on the releases they were chosen on";

  /** A level below the ladder's lowest: the records do not read it (REQ-U03). */
  class OutsideRange extends RangeError {
    constructor(level, lowest) {
      super(
        `the level ${level} per unit release is below the ladder's lowest, ` +
          `${lowest}: ${OUTSIDE}`
      );
      this.name = "OutsideRange";
      this.level = level;
      this.lowest = lowest;
    }
  }

  // ---------------------------------------------------------------------
  // The data: data/records.js, written by scripts/page_data.py
  // ---------------------------------------------------------------------

  const VIEWS = {
    float64: Float64Array,
    float32: Float32Array,
    int32: Int32Array,
    uint32: Uint32Array,
    uint16: Uint16Array,
    uint8: Uint8Array,
  };

  function base64Bytes(text) {
    const binary = atob(text);
    const out = new Uint8Array(binary.length);
    for (let i = 0; i < binary.length; i++) out[i] = binary.charCodeAt(i);
    return out;
  }

  async function gunzip(bytes) {
    // The browser's own decompressor: nothing is fetched or installed.
    const stream = new Blob([bytes]).stream().pipeThrough(new DecompressionStream("gzip"));
    return new Uint8Array(await new Response(stream).arrayBuffer());
  }

  /** The arrays of the data's blob, by name, as typed arrays over one buffer. */
  async function unpack(data) {
    const bytes = await gunzip(base64Bytes(data.blob));
    const buffer = bytes.byteOffset === 0 ? bytes.buffer : bytes.slice().buffer;
    const arrays = {};
    for (const section of data.meta.sections) {
      const View = VIEWS[section.dtype];
      if (!View) throw new Error(`unknown dtype ${section.dtype}`);
      arrays[section.name] = new View(buffer, section.offset, section.length);
    }
    return arrays;
  }

  /**
   * The records as the functions below read them, from the data's
   * description and arrays. The reach times stay sparse: for each spot, the
   * points that reach the ladder's lowest level (`pair*`), each with its
   * reach times up to its peak; any other point never reaches a level.
   */
  function makeRecords(meta, a) {
    const counts = meta.counts;
    const attrs = meta.source.attributes;
    const pairs = counts.pairs;
    const timeStart = new Uint32Array(pairs + 1);
    for (let n = 0; n < pairs; n++) timeStart[n + 1] = timeStart[n] + a.pair_count[n];
    const pairSpot = new Uint32Array(pairs);
    for (let s = 0; s < counts.spots; s++) {
      for (let n = a.pair_start[s]; n < a.pair_start[s + 1]; n++) pairSpot[n] = s;
    }
    // Each point's pairs, in the order of their spots.
    const pointPairStart = new Uint32Array(counts.points + 1);
    for (let n = 0; n < pairs; n++) pointPairStart[a.pair_point[n] + 1]++;
    for (let p = 0; p < counts.points; p++) pointPairStart[p + 1] += pointPairStart[p];
    const fill = pointPairStart.slice(0, counts.points);
    const pointPairs = new Uint32Array(pairs);
    for (let n = 0; n < pairs; n++) pointPairs[fill[a.pair_point[n]]++] = n;
    return {
      meta,
      levels: a.levels,
      nSpots: counts.spots,
      nPoints: counts.points,
      nLevels: counts.levels,
      spotCentre: a.spot_centre,
      spotBox: a.spot_box,
      runEnd: a.spot_run_end,
      frameInterval: a.spot_frame_interval,
      capped: a.spot_capped,
      extra: a.spot_extra,
      roomLastAbove: a.room_last_above,
      cleanSizes: a.clean_sizes,
      roomCleanSince: a.room_clean_since,
      roomPeak: a.room_peak,
      roomPeakTime: a.room_peak_time,
      pointCentre: a.point_centre,
      pointConfigured: a.point_configured,
      pairStart: a.pair_start,
      pairPoint: a.pair_point,
      pairCount: a.pair_count,
      pairPeak: a.pair_peak,
      pairPeakTime: a.pair_peak_time,
      times: a.times,
      timeStart,
      pairSpot,
      pointPairStart,
      pointPairs,
      classLimit: attrs.class_limit,
      hold: attrs.hold,
      defaultFloor: attrs.default_floor,
      lowestFloor: attrs.lowest_floor,
      maxCount: meta.page.max_count,
      heldOut: meta.held_out,
      window: meta.page.window,
      tolerance: attrs.tolerance,
      sizeRange: [attrs.size_range[0], attrs.size_range[1]],
      cap: attrs.cap,
      onset: attrs.release_onset,
    };
  }

  /** The records of a data/records.js object, `{meta, blob}`. */
  async function loadRecords(data) {
    return makeRecords(data.meta, await unpack(data));
  }

  // ---------------------------------------------------------------------
  // The bracket and the interpolation (decision_reference._bracket, _between)
  // ---------------------------------------------------------------------

  /** The index k with levels[k] <= level < levels[k + 1] (k the last at or above the top). */
  function bracket(levels, level) {
    if (!(Number.isFinite(level) && level > 0)) {
      throw new RangeError(`a level must be positive and finite, got ${level}`);
    }
    if (level < levels[0]) throw new OutsideRange(level, levels[0]);
    let lo = 0;
    let hi = levels.length;
    while (lo < hi) {
      const mid = (lo + hi) >> 1;
      if (levels[mid] <= level) lo = mid + 1;
      else hi = mid;
    }
    return lo - 1;
  }

  /** The time at `level` on the straight line in ln(level) from (low, tLow) to (high, tHigh). */
  function between(level, low, tLow, high, tHigh) {
    const span = Math.log(high) - Math.log(low);
    const fraction = span > 0 ? (Math.log(level) - Math.log(low)) / span : 0;
    return tLow + (tHigh - tLow) * fraction;
  }

  /** The pair index of point p in spot s's list, or -1 when s never reaches p. */
  function pairOf(R, s, p) {
    let lo = R.pairStart[s];
    let hi = R.pairStart[s + 1];
    while (lo < hi) {
      const mid = (lo + hi) >> 1;
      const q = R.pairPoint[mid];
      if (q === p) return mid;
      if (q < p) lo = mid + 1;
      else hi = mid;
    }
    return -1;
  }

  /** The record's first reach of ladder level k at point p for spot s: Infinity when never. */
  function reachAt(R, s, p, k) {
    const n = pairOf(R, s, p);
    if (n < 0 || k >= R.pairCount[n]) return Infinity;
    return R.times[R.timeStart[n] + k];
  }

  /** The first time pair n reaches `level`, whose bracket is k (reach_times, one element). */
  function pairTime(R, n, level, k) {
    const peak = R.pairPeak[n];
    if (!(peak >= level)) return Infinity;
    const m = R.pairCount[n];
    const t0 = R.timeStart[n];
    const tLow = R.times[t0 + k];
    let high;
    let tHigh;
    if (k + 1 < R.nLevels) {
      const upperReached = k + 1 < m;
      high = upperReached ? R.levels[k + 1] : peak;
      tHigh = upperReached ? R.times[t0 + k + 1] : R.pairPeakTime[n];
    } else {
      high = peak;
      tHigh = R.pairPeakTime[n];
    }
    return between(level, R.levels[k], tLow, high, tHigh);
  }

  /** The first time point p reaches `level` (bracket k) for a release at spot s. */
  function timeAt(R, s, p, level, k) {
    const n = pairOf(R, s, p);
    return n < 0 ? Infinity : pairTime(R, n, level, k);
  }

  // ---------------------------------------------------------------------
  // Detection (REQ-D02)
  // ---------------------------------------------------------------------

  /**
   * REQ-D02's noise floor: `count` particles in one sample's volume, per cubic
   * metre. The count is the batch configuration's (ISO 14644-1's 20), with no
   * default here (prompt 120).
   */
  function defaultFloor(flowRate, sampleTime, count) {
    return count / (flowRate * sampleTime);
  }

  /**
   * Each sensor's detection time for a release of `size` at each spot: the
   * unit release's reading reaches floor / size. [spots * sensors], row by spot.
   */
  function detectionTimes(R, sensors, floor, size) {
    const level = floor / size;
    const k = bracket(R.levels, level);
    const out = new Float64Array(R.nSpots * sensors.length);
    for (let s = 0; s < R.nSpots; s++) {
      for (let j = 0; j < sensors.length; j++) {
        out[s * sensors.length + j] = timeAt(R, s, sensors[j], level, k);
      }
    }
    return out;
  }

  // ---------------------------------------------------------------------
  // Coverage (REQ-D03)
  // ---------------------------------------------------------------------

  /**
   * Each spot's weight: `fallback` unless a region holds its centre, edges
   * included; the last region listed that holds it gives its weight.
   * regions: [[x0, x1, y0, y1, weight], ...], metres.
   */
  function regionWeights(R, regions = [], fallback = 1.0) {
    const weights = new Float64Array(R.nSpots).fill(fallback);
    for (const [x0, x1, y0, y1, weight] of regions) {
      if (weight < 0) throw new RangeError(`a region's weight must be non-negative, got ${weight}`);
      for (let s = 0; s < R.nSpots; s++) {
        const x = R.spotCentre[2 * s];
        const y = R.spotCentre[2 * s + 1];
        if (x0 <= x && x <= x1 && y0 <= y && y <= y1) weights[s] = weight;
      }
    }
    return weights;
  }

  function checkedWeights(R, weights) {
    if (weights == null) return new Float64Array(R.nSpots).fill(1.0);
    if (weights.length !== R.nSpots) {
      throw new RangeError("weights must be one non-negative value per spot, not all zero");
    }
    let total = 0;
    for (let s = 0; s < R.nSpots; s++) {
      if (!(weights[s] >= 0)) {
        throw new RangeError("weights must be one non-negative value per spot, not all zero");
      }
      total += weights[s];
    }
    if (!(total > 0)) {
      throw new RangeError("weights must be one non-negative value per spot, not all zero");
    }
    return weights;
  }

  function weightedShare(weights, chosen) {
    let part = 0;
    let total = 0;
    for (let s = 0; s < weights.length; s++) {
      total += weights[s];
      if (chosen[s]) part += weights[s];
    }
    return part / total;
  }

  /**
   * The weighted share of release spots a layout detects, and when. A spot is
   * detected when some sensor's time is finite and, with a budget, at or
   * below it. Returns {share, time: Float64Array[spots], detected: Uint8Array[spots]}.
   */
  function coverage(R, sensors, floor, size, weights = null, budget = null) {
    const w = checkedWeights(R, weights);
    const time = new Float64Array(R.nSpots).fill(Infinity);
    if (sensors.length) {
      const level = floor / size;
      const k = bracket(R.levels, level);
      for (let s = 0; s < R.nSpots; s++) {
        let best = Infinity;
        for (const p of sensors) {
          const t = timeAt(R, s, p, level, k);
          if (t < best) best = t;
        }
        time[s] = best;
      }
    }
    const detected = new Uint8Array(R.nSpots);
    for (let s = 0; s < R.nSpots; s++) {
      detected[s] = Number.isFinite(time[s]) && (budget == null || time[s] <= budget) ? 1 : 0;
    }
    return { share: weightedShare(w, detected), time, detected };
  }

  // ---------------------------------------------------------------------
  // Placement (REQ-D04)
  // ---------------------------------------------------------------------

  /**
   * A layout of `count` sensors chosen greedily for coverage: each step adds
   * the candidate that detects the most weight of the spots not yet detected,
   * the lowest point index on a tie. Candidates: every point that is not a
   * configured sensor, unless given. Returns {sensors, shares}.
   */
  function greedy(R, count, floor, size, weights = null, budget = null, candidates = null) {
    const w = checkedWeights(R, weights);
    let cands;
    if (candidates == null) {
      cands = [];
      for (let p = 0; p < R.nPoints; p++) if (!R.pointConfigured[p]) cands.push(p);
    } else {
      cands = Array.from(candidates, Number).sort((a, b) => a - b);
    }
    if (!(Number.isInteger(count) && count >= 1 && count <= cands.length)) {
      throw new RangeError(`count must be 1 to ${cands.length}, got ${count}`);
    }
    const level = floor / size;
    const k = bracket(R.levels, level);
    // Each candidate's spots detected, in the order of the spots.
    const hitStart = new Uint32Array(cands.length + 1);
    const hitList = [];
    for (let c = 0; c < cands.length; c++) {
      const p = cands[c];
      for (let q = R.pointPairStart[p]; q < R.pointPairStart[p + 1]; q++) {
        const n = R.pointPairs[q];
        const t = pairTime(R, n, level, k);
        if (Number.isFinite(t) && (budget == null || t <= budget)) hitList.push(R.pairSpot[n]);
      }
      hitStart[c + 1] = hitList.length;
    }
    const hits = Uint32Array.from(hitList);
    const covered = new Uint8Array(R.nSpots);
    const available = new Uint8Array(cands.length).fill(1);
    const chosen = [];
    const shares = [];
    for (let step = 0; step < count; step++) {
      let best = -1;
      let bestGain = -Infinity;
      for (let c = 0; c < cands.length; c++) {
        let gain = -1.0;
        if (available[c]) {
          gain = 0.0;
          for (let h = hitStart[c]; h < hitStart[c + 1]; h++) {
            const s = hits[h];
            if (!covered[s]) gain += w[s];
          }
        }
        if (gain > bestGain) {
          bestGain = gain;
          best = c;
        }
      }
      available[best] = 0;
      for (let h = hitStart[best]; h < hitStart[best + 1]; h++) covered[hits[h]] = 1;
      chosen.push(cands[best]);
      shares.push(weightedShare(w, covered));
    }
    return { sensors: chosen, shares };
  }

  // ---------------------------------------------------------------------
  // Backtracking (REQ-D05)
  // ---------------------------------------------------------------------

  /** The release sizes on the ladder within a range: [[k, size], ...], smallest first. */
  function ladderSizes(R, floor, sizeRange) {
    const [low, high] = sizeRange;
    const found = [];
    for (let k = 0; k < R.nLevels; k++) {
      const size = floor / R.levels[k];
      if (low <= size && size <= high) found.push([k, size]);
    }
    return found.sort((a, b) => a[1] - b[1]);
  }

  /**
   * The release spots consistent with the detections seen, release time and
   * size unknown (decision_reference.backtrack, prompt 120). `detections`
   * maps each detecting sensor (a point of the layout) to its time on any one
   * clock; `window` is the seconds the sensors were watched after the first
   * detection, at least the detections' span (the span when null). A spot is
   * consistent at a ladder size when some release time, no later than the
   * first detection, fits every detection within the tolerance, and no silent
   * sensor would have fired less than window - tolerance after the sensor
   * that fired first (the lowest index on a tie). Returns {consistent, size,
   * releaseTime, spread, earliest, latest}, one value per spot; releaseTime
   * is the centre of the deviations clamped into [earliest, latest].
   */
  function backtrack(R, layout, detections, floor, sizeRange, tolerance, window = null) {
    const given = detections instanceof Map ? detections : new Map(Object.entries(detections).map(([p, t]) => [Number(p), t]));
    if (given.size === 0) throw new RangeError("backtracking needs at least one detection");
    const inLayout = new Set(layout.map(Number));
    for (const p of given.keys()) {
      if (!inLayout.has(p)) throw new RangeError("every detecting sensor must be one of the layout's");
    }
    const detecting = Array.from(given.keys()).sort((a, b) => a - b);
    const silent = Array.from(inLayout).filter((p) => !given.has(p)).sort((a, b) => a - b);
    const observed = detecting.map((p) => given.get(p));
    let first = Infinity;
    let last = -Infinity;
    for (const t of observed) {
      if (t < first) first = t;
      if (t > last) last = t;
    }
    const span = last - first;
    const watched = window == null ? span : window;
    if (!(Number.isFinite(watched) && watched >= span)) {
      throw new RangeError(
        `the window must be a finite number of seconds at least the detections' span, ${span}, got ${watched}`
      );
    }
    // The sensor that fired first: the lowest index among those at the first time.
    let firstSensor = 0;
    while (observed[firstSensor] !== first) firstSensor++;
    const S = R.nSpots;
    const consistent = new Uint8Array(S);
    const bestSize = new Float64Array(S).fill(NaN);
    const bestTime = new Float64Array(S).fill(NaN);
    const bestSpread = new Float64Array(S).fill(Infinity);
    const bestEarliest = new Float64Array(S).fill(NaN);
    const bestLatest = new Float64Array(S).fill(NaN);
    for (const [k, size] of ladderSizes(R, floor, sizeRange)) {
      for (let s = 0; s < S; s++) {
        let allReached = true;
        let latest = -Infinity;
        let earliest = Infinity;
        let firstDelay = NaN;
        for (let j = 0; j < detecting.length; j++) {
          const d = reachAt(R, s, detecting[j], k);
          if (!Number.isFinite(d)) {
            allReached = false;
            break;
          }
          if (j === firstSensor) firstDelay = d;
          const implied = observed[j] - d;
          if (implied > latest) latest = implied;
          if (implied < earliest) earliest = implied;
        }
        if (!allReached) continue;
        const spread = (latest - earliest) / 2.0;
        const lower = latest - tolerance;
        const upper = Math.min(earliest + tolerance, first);
        let fits = spread <= tolerance && lower <= first;
        if (fits) {
          for (const q of silent) {
            if (!(reachAt(R, s, q, k) - firstDelay >= watched - tolerance)) {
              fits = false;
              break;
            }
          }
        }
        if (!fits) continue;
        consistent[s] = 1;
        if (spread < bestSpread[s]) {
          const centre = (latest + earliest) / 2.0;
          bestSize[s] = size;
          bestTime[s] = Math.min(Math.max(centre, lower), upper);
          bestSpread[s] = spread;
          bestEarliest[s] = lower;
          bestLatest[s] = upper;
        }
      }
    }
    for (let s = 0; s < S; s++) if (!consistent[s]) bestSpread[s] = NaN;
    return {
      consistent,
      size: bestSize,
      releaseTime: bestTime,
      spread: bestSpread,
      earliest: bestEarliest,
      latest: bestLatest,
    };
  }

  /**
   * How far apart the spots a tracing leaves can be (decision_reference.region_spread,
   * prompt 122): the largest distance between the centres of two consistent
   * spots, metres; 0 for one spot, NaN for none.
   */
  function regionSpread(R, consistent) {
    const kept = [];
    for (let s = 0; s < R.nSpots; s++) if (consistent[s]) kept.push(s);
    if (kept.length === 0) return NaN;
    let widest = 0.0;
    for (let n = 0; n < kept.length; n++) {
      const x = R.spotCentre[2 * kept[n]];
      const y = R.spotCentre[2 * kept[n] + 1];
      for (let m = n; m < kept.length; m++) {
        const dx = R.spotCentre[2 * kept[m]] - x;
        const dy = R.spotCentre[2 * kept[m] + 1] - y;
        const d = Math.sqrt(dx * dx + dy * dy);
        if (d > widest) widest = d;
      }
    }
    return widest;
  }

  /**
   * The release times a tracing allows at any spot it leaves
   * (decision_reference.release_interval): [the smallest earliest, the
   * largest latest] over the consistent spots, on the detections' clock;
   * [NaN, NaN] for none.
   */
  function releaseInterval(found) {
    let earliest = Infinity;
    let latest = -Infinity;
    let any = false;
    for (let s = 0; s < found.consistent.length; s++) {
      if (!found.consistent[s]) continue;
      any = true;
      if (found.earliest[s] < earliest) earliest = found.earliest[s];
      if (found.latest[s] > latest) latest = found.latest[s];
    }
    return any ? [earliest, latest] : [NaN, NaN];
  }

  /** The ladder size within the range nearest `size` in its logarithm, the smaller on a tie: [k, size]. */
  function nearestLadderSize(R, floor, size, sizeRange) {
    let best = null;
    let gap = Infinity;
    for (const [k, s] of ladderSizes(R, floor, sizeRange)) {
      const d = Math.abs(Math.log(s) - Math.log(size));
      if (d < gap) {
        gap = d;
        best = [k, s];
      }
    }
    return best;
  }

  /**
   * The demonstration's window: from its first detection to its run's end,
   * on the release's clock; 0 when nothing fired.
   */
  function demonstrationWindow(R, spot, detections) {
    let first = Infinity;
    for (const t of detections.values()) if (t < first) first = t;
    return Number.isFinite(first) ? R.runEnd[spot] - first : 0;
  }

  /** What a release at `spot` of the ladder's size k shows: each sensor that ever detects, and when. */
  function simulateDetections(R, spot, layout, k) {
    const out = new Map();
    for (const p of layout) {
      const t = reachAt(R, spot, p, k);
      if (Number.isFinite(t)) out.set(p, t);
    }
    return out;
  }

  /**
   * The release the tracing demonstration starts from: of the extra spots
   * (prompt 110's release positions), in their order, the first that sets
   * off the most sensors of the layout at the ladder size nearest `size`;
   * the first spot when none is extra.
   */
  function defaultReleaseSpot(R, layout, floor, size, sizeRange) {
    const pick = nearestLadderSize(R, floor, size, sizeRange);
    let best = 0;
    let most = -1;
    for (let s = 0; s < R.nSpots; s++) {
      if (!R.extra[s]) continue;
      const fired = pick == null ? 0 : simulateDetections(R, s, layout, pick[0]).size;
      if (fired > most) {
        most = fired;
        best = s;
      }
    }
    return best;
  }

  // ---------------------------------------------------------------------
  // Clean time (REQ-D06)
  // ---------------------------------------------------------------------

  /**
   * When the whole room is clean after a release of `size` at each spot:
   * from the first frame after the last one at which any air cell was at or
   * above limit / size (one frame spacing after it, prompt 120), the run
   * continuing at least `hold` past it; Infinity where it does not. At the
   * sizes the batch recorded (prompt 121) the clean time is the record's,
   * read from the frames; between two of them it is on the straight line in
   * ln(size), Infinity where the larger size's is (the reference's
   * `_recorded_clean`).
   */
  function cleanTimes(R, size, limit = null, hold = null) {
    const lim = limit == null ? R.classLimit : limit;
    const h = hold == null ? R.hold : hold;
    const recorded = recordedClean(R, size, lim);
    if (recorded != null) {
      for (let s = 0; s < R.nSpots; s++) {
        if (!(R.runEnd[s] - recorded[s] >= h)) recorded[s] = Infinity;
      }
      return recorded;
    }
    const level = lim / size;
    const L = R.nLevels;
    const k = bracket(R.levels, level);
    const out = new Float64Array(R.nSpots);
    for (let s = 0; s < R.nSpots; s++) {
      const aLow = R.roomLastAbove[s * L + k];
      let high;
      let aHigh;
      if (k + 1 < L) {
        const above1 = R.roomLastAbove[s * L + k + 1];
        const upperAbove = Number.isFinite(above1);
        high = upperAbove ? R.levels[k + 1] : R.roomPeak[s];
        aHigh = upperAbove ? above1 : R.roomPeakTime[s];
      } else {
        high = R.roomPeak[s];
        aHigh = R.roomPeakTime[s];
      }
      const above = R.roomPeak[s] >= level;
      const clean = above ? between(level, R.levels[k], aLow, high, aHigh) + R.frameInterval[s] : 0.0;
      out[s] = R.runEnd[s] - clean >= h ? clean : Infinity;
    }
    return out;
  }

  /** Each spot's clean time at `size` from the recorded sizes, or null off them. */
  function recordedClean(R, size, limit) {
    const sizes = R.cleanSizes;
    if (sizes == null || R.roomCleanSince == null || limit !== R.classLimit) return null;
    if (!(Number.isFinite(size) && size > 0)) {
      throw new RangeError(`a release size must be positive and finite, got ${size}`);
    }
    const n = sizes.length;
    if (size < sizes[0] || size > sizes[n - 1]) return null;
    const k = bracket(sizes, size);
    const out = new Float64Array(R.nSpots);
    for (let s = 0; s < R.nSpots; s++) {
      const low = R.roomCleanSince[s * n + k];
      if (sizes[k] === size || k + 1 === n) {
        out[s] = low;
        continue;
      }
      const high = R.roomCleanSince[s * n + k + 1];
      out[s] = high === Infinity ? Infinity : between(size, sizes[k], low, sizes[k + 1], high);
    }
    return out;
  }

  // ---------------------------------------------------------------------
  // The answers in words (REQ-U01, REQ-U03)
  // ---------------------------------------------------------------------

  function trimmed(value, digits) {
    return Number(value.toFixed(digits)).toString();
  }

  /**
   * The time from the release's start up to which spot s's run confirms the
   * room clean: its last reading less the hold, since a room is clean only
   * once it has stayed below the limit for the hold (prompt 114).
   */
  function confirmedUpTo(R, s) {
    return R.runEnd[s] - R.hold;
  }

  /** A lower bound in words, never rounded up: whole seconds below two minutes, tenths of a minute above. */
  function atLeast(seconds) {
    if (seconds < 120) return `${Math.floor(seconds)} s`;
    return `${Math.floor(seconds / 6) / 10} minutes`;
  }

  /**
   * The words for a room its run does not show clean (REQ-U03, prompt 114):
   * a run confirms clean only up to its end less the hold, so beyond that the
   * page states that bound and never a time past it.
   */
  function notShownWords(seconds) {
    return `not shown clean within the run, at least ${atLeast(seconds)}`;
  }

  /** Spot s's clean time in words: "clean after" its time, or not shown clean and its bound. */
  function cleanWords(R, s, seconds) {
    return Number.isFinite(seconds)
      ? `clean after ${duration(seconds)}`
      : notShownWords(confirmedUpTo(R, s));
  }

  /** A share as a percentage, one decimal. */
  function percent(share) {
    return `${(100 * share).toFixed(1)}%`;
  }

  /** A finite time from the release's start in words. */
  function duration(seconds) {
    if (seconds < 120) return `${Math.round(seconds)} s`;
    return `${trimmed(seconds / 60, 1)} minutes`;
  }

  /**
   * The median of times, infinities among them (decision_reference.median):
   * on an even count the mean of the two middle values, Infinity when either is.
   */
  function median(values) {
    const sorted = Array.from(values).sort((a, b) => a - b);
    if (sorted.length === 0 || sorted.some(Number.isNaN)) {
      throw new RangeError("a median needs at least one value and no NaN");
    }
    const middle = sorted.length >> 1;
    if (sorted.length % 2) return sorted[middle];
    return (sorted[middle - 1] + sorted[middle]) / 2.0;
  }

  /**
   * A percentile of times, infinities among them, by the nearest rank
   * (decision_reference.percentile, prompt 122): the value of rank
   * ceil(percent n / 100) in ascending order, never interpolated.
   */
  function percentile(values, percent) {
    if (!(Number.isInteger(percent) && percent >= 1 && percent <= 100)) {
      throw new RangeError(`a percentile must be a whole number from 1 to 100, got ${percent}`);
    }
    const sorted = Array.from(values).sort((a, b) => a - b);
    if (sorted.length === 0 || sorted.some(Number.isNaN)) {
      throw new RangeError("a percentile needs at least one value and no NaN");
    }
    const rank = Math.max(1, Math.ceil((percent * sorted.length) / 100));
    return sorted[rank - 1];
  }

  function spotWords(R, s) {
    const x = R.spotCentre[2 * s];
    const y = R.spotCentre[2 * s + 1];
    return `${x.toFixed(2)} m along, ${y.toFixed(2)} m up`;
  }

  // ---------------------------------------------------------------------
  // The reader's inputs (prompt 113b)
  // ---------------------------------------------------------------------

  /** A number box's text as a number: NaN when it is empty or not a number. */
  function boxNumber(text) {
    const trimmed = String(text).trim();
    return trimmed === "" ? NaN : Number(trimmed);
  }

  /**
   * The inputs a state holds that no answer can use, each named with what it
   * takes: an empty list when every input can be used. The page calls this
   * before `answer` and shows no answer while the list is not empty; `answer`
   * checks none of it, so a test can reach its every branch.
   *
   * state: as `answer` reads it, with each box's number from `boxNumber`
   * (NaN for an empty box) and `budget` null when the budget is not ticked.
   */
  /** The most sensors the best layout may be asked for: the page's cap, or every candidate if fewer. */
  function countLimit(R) {
    let candidates = 0;
    for (let p = 0; p < R.nPoints; p++) if (!R.pointConfigured[p]) candidates++;
    return Math.min(R.maxCount, candidates);
  }

  function checkInputs(R, state) {
    const problems = [];
    const positive = (value) => Number.isFinite(value) && value > 0;
    if (!positive(state.size)) {
      problems.push("Release size (units) must be a positive number.");
    }
    if (!positive(state.floor)) {
      problems.push("Noise floor (particles per cubic metre) must be a positive number.");
    } else if (state.floor < R.lowestFloor) {
      // Prompt 114: the records' ladder starts at the lowest floor over the
      // largest size, so a floor below it is outside what the runs cover.
      problems.push(
        `Noise floor (particles per cubic metre) must be at least ${R.lowestFloor}, the lowest the ` +
          "records cover."
      );
    }
    if (!(Number.isFinite(state.tolerance) && state.tolerance >= 0)) {
      problems.push("Timing tolerance (seconds) must be zero or a positive number.");
    }
    if (!(Number.isFinite(state.window) && state.window >= 0)) {
      problems.push("Watched after the first detection (seconds) must be zero or a positive number.");
    }
    const [low, high] = state.sizeRange;
    if (!(positive(low) && positive(high) && high >= low)) {
      problems.push(
        "Release sizes traced (units) must be two positive numbers, the second at least the first."
      );
    }
    const most = countLimit(R);
    if (!(Number.isInteger(state.count) && state.count >= 1 && state.count <= most)) {
      problems.push(`Best layout's sensors must be a whole number from 1 to ${most}.`);
    }
    if (state.budget !== null && !positive(state.budget)) {
      problems.push("Time budget (seconds) must be a positive number when it is ticked.");
    }
    return problems;
  }

  /** What each answer says while an input cannot be used: no answer, and why. */
  function noAnswer(problems) {
    return `No answer: ${problems.join(" ")}`;
  }

  /** Whether the records cover a release size: their range, its ends included (REQ-U03). */
  function insideSizes(R, size) {
    return R.sizeRange[0] <= size && size <= R.sizeRange[1];
  }

  /** The words for an answer the records do not cover, naming the range they do. */
  function outsideSizes(R) {
    return `${OUTSIDE}, ${R.sizeRange[0]} to ${R.sizeRange[1]} units`;
  }

  /**
   * The share layouts of this many sensors detect of releases kept out of
   * their choice, where the data hold it for this state's settings; null
   * elsewhere (REQ-U05). It was measured at one noise floor and one release
   * size, with every spot weighted alike and no time budget.
   */
  function heldOutShare(R, state, weighted) {
    const held = R.heldOut;
    if (!held || weighted || state.budget != null) return null;
    if (state.floor !== held.floor || state.size !== held.size) return null;
    const row = held.shares.find(({ sensors }) => sensors === state.count);
    return row ? row.share : null;
  }

  /** Whether two lists hold the same sensors, in any order; an empty one matches nothing. */
  function sameSensors(a, b) {
    return a.length > 0 && a.length === b.length && a.every((p) => b.includes(p));
  }

  /**
   * Everything the page shows for one state of its controls: the four
   * answers' arithmetic and their sentences. An answer the records do not
   * cover is said in words, never computed (REQ-U03): a release size outside
   * the records' range refuses placement, coverage, clean time and the
   * tracing demonstration; a traced range reaching outside it refuses the
   * tracing; for a size inside it, a level below the ladder refuses
   * placement, coverage and the tracing in both modes; entered detections
   * with no ladder size in the traced range are refused, not counted
   * (`tracingWords`). `refused` says which answers were refused.
   *
   * A share scored on the releases its layout was chosen on says so, and a
   * share measured on releases kept out of the choice comes first where the
   * data hold one (REQ-U05). `chosen` is the layout the page last gave the
   * reader, which stays a chosen one when a setting changes.
   *
   * state: {sensors, chosen, count, floor, size, budget, regions, tolerance,
   *         sizeRange, mode: "spot" | "detections", releaseSpot, detections,
   *         cleanSpot}
   */
  function answer(R, state) {
    const weights = regionWeights(R, state.regions || []);
    const refused = { placement: false, coverage: false, backtrack: false, clean: false };
    const out = { weights, outside: false, refused, sentences: {} };
    const sized = insideSizes(R, state.size);
    const level = state.floor / state.size;
    const release = `For a release of ${state.size} units`;
    if (!sized) {
      refused.placement = true;
      refused.coverage = true;
      out.sentences.placement = `${release}, where sensors should go is ${outsideSizes(R)}.`;
      out.sentences.coverage = `${release}, what a layout detects is ${outsideSizes(R)}.`;
    } else if (level < R.levels[0]) {
      out.outside = true;
      refused.placement = true;
      refused.coverage = true;
      out.sentences.placement = `For a release of this size at this noise floor, where sensors should go is ${OUTSIDE}.`;
      out.sentences.coverage = `For a release of this size at this noise floor, what a layout detects is ${OUTSIDE}.`;
    } else {
      out.coverage = coverage(R, state.sensors, state.floor, state.size, weights, state.budget);
      out.greedy = greedy(R, state.count, state.floor, state.size, weights, state.budget);
      out.best = coverage(R, out.greedy.sensors, state.floor, state.size, weights, state.budget);
      let missed = 0;
      for (let s = 0; s < R.nSpots; s++) if (!out.coverage.detected[s]) missed++;
      const within = state.budget == null ? "" : ` within ${Math.round(state.budget)} s`;
      const weighted = weights.some((w) => w !== weights[0]);
      const by = weighted ? ", weighted by region" : "";
      const n = state.sensors.length;
      const best = percent(out.greedy.shares[state.count - 1]);
      const held = heldOutShare(R, state, weighted);
      out.sentences.placement =
        held === null
          ? `The best ${state.count} places for sensors, marked on the map, detect ` +
            `${best} of simulated releases${within}${by}, ${IN_SAMPLE}.`
          : `Layouts of ${state.count} sensors chosen this way detect ${percent(held)} of simulated ` +
            `releases kept out of the choice. The best ${state.count} places, marked on the map, ` +
            `detect ${best} of the releases they were chosen on.`;
      const given = [out.greedy.sensors, state.chosen || []];
      const own = given.some((layout) => sameSensors(state.sensors, layout)) ? `, ${IN_SAMPLE}` : "";
      out.sentences.coverage =
        `These ${n} sensor${n === 1 ? "" : "s"} detect ${percent(out.coverage.share)} ` +
        `of simulated releases${within}${by}${own}; ${missed} of ${R.nSpots} release spots go unseen.`;
    }
    out.sentences.backtrack = tracingWords(R, state, out, sized, level);
    if (!sized) {
      // No clean time is computed: above the range the run may have stopped
      // before the level asked, and "longer than" would claim past its end.
      refused.clean = true;
      out.sentences.clean = `${release}, how long the room takes to clean is ${outsideSizes(R)}.`;
      return out;
    }
    out.clean = cleanTimes(R, state.size);
    // The spots no run shows clean, and the least time any of them confirms:
    // the bound the sentence states for them together.
    let capped = 0;
    let least = Infinity;
    for (let s = 0; s < R.nSpots; s++) {
      if (Number.isFinite(out.clean[s])) continue;
      capped++;
      least = Math.min(least, confirmedUpTo(R, s));
    }
    const spot = state.cleanSpot;
    const middle = median(out.clean);
    // Prompt 122 (AUD-12): the tail beside the median, the ninetieth
    // percentile by the nearest rank, and the spots no run shows clean.
    const ninety = percentile(out.clean, 90);
    out.cleanTail = { median: middle, p90: ninety, capped };
    let spread;
    if (!Number.isFinite(middle)) spread = `are ${notShownWords(least)}`;
    else if (Number.isFinite(ninety)) {
      spread = `clear within ${duration(middle)} and nine in ten within ${duration(ninety)}`;
    } else spread = `clear within ${duration(middle)}, but fewer than nine in ten within the run`;
    out.sentences.clean =
      `After a release at ${spotWords(R, spot)}, the whole room is ` +
      `${cleanWords(R, spot, out.clean[spot])}; half of all release spots ${spread}; ` +
      `${capped} of ${R.nSpots} ${capped === 1 ? "is" : "are"} not shown clean within the run` +
      (capped ? `, at least ${atLeast(least)}.` : ".");
    return out;
  }

  /**
   * The tracing sentence, or its refusal, in this order:
   * - the demonstration rests on the release size, so a size the records do
   *   not cover refuses it;
   * - either mode rests on the traced range, which must lie within the
   *   records' range;
   * - a size the records cover whose level is below the ladder refuses
   *   either mode (prompt 113c);
   * - entered detections are traced whatever the release size, since they
   *   rest on the floor and the traced range alone, but where no ladder size
   *   lies in the traced range at this floor nothing is searched, and a
   *   count of spots would claim a search that was not made (prompt 113c);
   * - a sensor marked as fired with no time it fired is not a detection the
   *   tracing can use, and none is assumed for it (prompt 114).
   * A refusal states no count, leaves the detail line empty and draws no
   * spot as fitting or ruled out.
   */
  function tracingWords(R, state, out, sized, level) {
    const [low, high] = state.sizeRange;
    const demonstration = state.mode === "spot";
    let words = null;
    if (demonstration && !sized) {
      words = `For a release of ${state.size} units, where it came from is ${outsideSizes(R)}.`;
    } else if (!(insideSizes(R, low) && insideSizes(R, high))) {
      words = `Release sizes traced from ${low} to ${high} units reach ${outsideSizes(R)}.`;
    } else if (sized && level < R.levels[0]) {
      words = `For a release of this size at this noise floor, where it came from is ${OUTSIDE}.`;
    } else if (!demonstration && ladderSizes(R, state.floor, state.sizeRange).length === 0) {
      words =
        `No release size from ${low} to ${high} units is held by the records at this noise floor, ` +
        `so these detections cannot be traced.`;
    } else if (!demonstration && untimed(state.detections) > 0) {
      const n = untimed(state.detections);
      words =
        `${n} sensor${n === 1 ? "" : "s"} marked as fired ${n === 1 ? "has" : "have"} no time; ` +
        `give each a time it fired to trace the release.`;
    } else if (!demonstration && state.window < detectionSpan(state.detections)) {
      // Prompt 120: the sensors were watched at least until the last detection.
      words =
        `The sensors were watched ${state.window} s after the first detection, less than the ` +
        `${detectionSpan(state.detections)} s between the first and the last; give a time watched ` +
        `at least that long to trace the release.`;
    }
    if (words === null) return backtrackWords(R, state, out);
    out.refused.backtrack = true;
    return words;
  }

  /** Seconds from the first entered detection to the last; 0 for none. */
  function detectionSpan(detections) {
    let first = Infinity;
    let last = -Infinity;
    if (detections) {
      for (const t of detections.values()) {
        if (t < first) first = t;
        if (t > last) last = t;
      }
    }
    return Number.isFinite(first) ? last - first : 0;
  }

  /** How many of the entered detections hold no time: a box left empty or not a number. */
  function untimed(detections) {
    let n = 0;
    if (detections) for (const t of detections.values()) if (!Number.isFinite(t)) n++;
    return n;
  }

  function backtrackWords(R, state, out) {
    let detections = state.detections;
    let truth = null;
    let window = state.window;
    if (state.mode === "spot") {
      const pick = nearestLadderSize(R, state.floor, state.size, state.sizeRange);
      if (pick == null) return `No release size in the range sets off a sensor at this floor.`;
      detections = simulateDetections(R, state.releaseSpot, state.sensors, pick[0]);
      out.simulated = { detections, k: pick[0], size: pick[1] };
      truth = state.releaseSpot;
      // The demonstration's release is watched to its run's end: a sensor
      // silent in it stayed silent through the whole run.
      window = demonstrationWindow(R, truth, detections);
    }
    if (!detections || detections.size === 0) {
      return truth == null
        ? `Mark at least one sensor that fired to see where the release could have been.`
        : `A release at ${spotWords(R, truth)} sets off none of these sensors, so it cannot be traced.`;
    }
    out.backtrack = backtrack(
      R,
      state.sensors,
      detections,
      state.floor,
      state.sizeRange,
      state.tolerance,
      window
    );
    let fits = 0;
    for (let s = 0; s < R.nSpots; s++) fits += out.backtrack.consistent[s];
    // Prompt 122 (AUD-11): how far apart the spots are, when the release
    // came, and a warning when one sensor alone fired.
    let first = Infinity;
    for (const t of detections.values()) if (t < first) first = t;
    const apart = regionSpread(R, out.backtrack.consistent);
    const [earliest, latest] = releaseInterval(out.backtrack);
    out.tracing = { fits, spread: apart, earliest, latest, first, alone: detections.size === 1 };
    let head = `These detections fit ${fits} of ${R.nSpots} release spots`;
    if (fits > 1) head += `, up to ${trimmed(apart, 1)} m apart`;
    if (fits > 0) {
      head += `, released ${duration(first - latest)} to ${duration(first - earliest)} before the first detection`;
    }
    const warning =
      detections.size === 1
        ? " Only one sensor fired: the spots are every release its one arrival and the quiet " +
          "sensors allow, a region to search, not a located source."
        : "";
    if (truth == null) return `${head}.${warning}`;
    return (
      `${head}; the true release, at ${spotWords(R, truth)}, ` +
      (out.backtrack.consistent[truth] ? "is among them." : "is not among them.") +
      warning
    );
  }

  return {
    OUTSIDE,
    OutsideRange,
    loadRecords,
    makeRecords,
    unpack,
    bracket,
    between,
    reachAt,
    detectionTimes,
    defaultFloor,
    regionWeights,
    coverage,
    greedy,
    ladderSizes,
    backtrack,
    regionSpread,
    releaseInterval,
    nearestLadderSize,
    simulateDetections,
    demonstrationWindow,
    defaultReleaseSpot,
    cleanTimes,
    median,
    percentile,
    confirmedUpTo,
    atLeast,
    notShownWords,
    cleanWords,
    duration,
    percent,
    boxNumber,
    checkInputs,
    countLimit,
    noAnswer,
    insideSizes,
    spotWords,
    answer,
  };
});
