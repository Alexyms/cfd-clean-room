/*
 * The decision page: its controls, its maps and its sentences (prompt 113).
 *
 * Every number the page shows comes from decision.js, which holds all the
 * arithmetic; this file only reads the controls, calls `Decision.answer`
 * and draws. Nothing is fetched: the data is data/records.js, included by
 * the page as a script.
 */
(function () {
  "use strict";

  const D = globalThis.Decision;
  const VIRIDIS = [
    [68, 1, 84],
    [71, 45, 123],
    [59, 82, 139],
    [44, 114, 142],
    [33, 145, 140],
    [40, 174, 128],
    [94, 201, 98],
    [173, 220, 48],
    [253, 231, 37],
  ];
  // The maps' colours are the style sheet's, by the reader's light or dark
  // setting: `paint` reads them before each drawing.
  const colour = {};
  const COLOURS = ["air", "ink", "muted", "solid", "blue", "best", "ruled-out", "candidate"];
  const DARK = window.matchMedia("(prefers-color-scheme: dark)");
  const DETECT_SCALE = 120; // seconds at the top of the detection map's scale
  // `result` is null while an input cannot be used; `problems` then says which.
  const page = { R: null, state: null, defaults: null, result: null, problems: [], timings: [] };

  function $(id) {
    return document.getElementById(id);
  }

  function paint() {
    const style = getComputedStyle(document.documentElement);
    for (const name of COLOURS) colour[name] = style.getPropertyValue(`--map-${name}`).trim();
    colour.from = Number(style.getPropertyValue("--map-scale-from"));
    colour.to = Number(style.getPropertyValue("--map-scale-to"));
  }

  /** The scale's colour, over the part of viridis that stands clear of the theme's background. */
  function viridis(fraction) {
    const part = colour.from + (colour.to - colour.from) * Math.min(1, Math.max(0, fraction));
    const f = part * (VIRIDIS.length - 1);
    const i = Math.min(VIRIDIS.length - 2, Math.floor(f));
    const t = f - i;
    const a = VIRIDIS[i];
    const b = VIRIDIS[i + 1];
    const c = a.map((v, n) => Math.round(v + (b[n] - v) * t));
    return `rgb(${c[0]}, ${c[1]}, ${c[2]})`;
  }

  // ---------------------------------------------------------------------
  // The room, drawn to scale
  // ---------------------------------------------------------------------

  function frame(canvas) {
    const R = page.R;
    const room = R.meta.room;
    const ratio = window.devicePixelRatio || 1;
    const width = canvas.clientWidth || 960;
    const margin = width < 480 ? 22 : 28;
    const scale = (width - 2 * margin) / room.width;
    const height = Math.round(room.height * scale + 2 * margin);
    canvas.style.height = `${height}px`;
    canvas.width = Math.round(width * ratio);
    canvas.height = Math.round(height * ratio);
    const ctx = canvas.getContext("2d");
    ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
    const view = {
      ctx,
      scale,
      margin,
      width,
      height,
      x: (x) => margin + x * scale,
      y: (y) => height - margin - y * scale,
    };
    canvas._view = view;
    return view;
  }

  /** A name inside its box: on one line, on one line a word, or upright, whichever fits first. */
  function boxLabel(v, text, x0, x1, y0, y1) {
    const { ctx } = v;
    const wide = (x1 - x0) * v.scale - 4;
    const words = text.split(" ");
    const fits = (t) => ctx.measureText(t).width <= wide;
    ctx.save();
    ctx.translate(v.x((x0 + x1) / 2), v.y((y0 + y1) / 2));
    if (fits(text)) ctx.fillText(text, 0, 4);
    else if (!words.every(fits) && ctx.measureText(text).width <= (y1 - y0) * v.scale - 4) {
      ctx.rotate(-Math.PI / 2);
      ctx.fillText(text, 0, 4);
    } else words.forEach((word, n) => ctx.fillText(word, 0, 4 + 13 * (n - (words.length - 1) / 2)));
    ctx.restore();
  }

  function drawRoom(v) {
    const R = page.R;
    const room = R.meta.room;
    const { ctx } = v;
    ctx.clearRect(0, 0, v.width, v.height);
    ctx.fillStyle = colour.air;
    ctx.fillRect(v.x(0), v.y(room.height), room.width * v.scale, room.height * v.scale);
    ctx.font = "11px Outfit, system-ui, sans-serif";
    for (const o of room.obstacles) {
      const [x0, x1, y0, y1] = o.box;
      ctx.fillStyle = colour.solid;
      ctx.fillRect(v.x(x0), v.y(y1), (x1 - x0) * v.scale, (y1 - y0) * v.scale);
      ctx.fillStyle = colour.ink;
      ctx.textAlign = "center";
      boxLabel(v, o.label, x0, x1, y0, y1);
    }
    ctx.strokeStyle = colour.ink;
    ctx.lineWidth = 1;
    ctx.strokeRect(v.x(0), v.y(room.height), room.width * v.scale, room.height * v.scale);
    for (const b of room.boundaries) {
      const [a, z] = b.span;
      let p0;
      let p1;
      if (b.edge === "top") [p0, p1] = [[a, room.height], [z, room.height]];
      else if (b.edge === "bottom") [p0, p1] = [[a, 0], [z, 0]];
      else if (b.edge === "left") [p0, p1] = [[0, a], [0, z]];
      else [p0, p1] = [[room.width, a], [room.width, z]];
      ctx.save();
      ctx.lineWidth = 5;
      if (b.type === "wall") {
        ctx.strokeStyle = colour.muted;
        ctx.setLineDash([6, 4]);
      } else if (b.type === "velocity_inlet") {
        ctx.strokeStyle = colour.blue;
      } else {
        ctx.strokeStyle = colour.ink;
        ctx.setLineDash([2, 2]);
      }
      ctx.beginPath();
      ctx.moveTo(v.x(p0[0]), v.y(p0[1]));
      ctx.lineTo(v.x(p1[0]), v.y(p1[1]));
      ctx.stroke();
      ctx.restore();
      const label =
        b.type === "velocity_inlet"
          ? "HEPA supply"
          : b.type === "wall"
            ? b.name.replace(/_/g, " ")
            : b.name.startsWith("hood")
              ? "hood exhaust"
              : "return";
      ctx.fillStyle = colour.ink;
      ctx.textAlign = "center";
      const mx = v.x((p0[0] + p1[0]) / 2);
      const my = v.y((p0[1] + p1[1]) / 2);
      if (b.edge === "top") ctx.fillText(label, mx, my - 8);
      else if (b.edge === "bottom") ctx.fillText(label, mx, my + 16);
      else {
        ctx.save();
        ctx.translate(b.edge === "left" ? mx - 10 : mx + 14, my);
        ctx.rotate(-Math.PI / 2);
        ctx.fillText(label, 0, 0);
        ctx.restore();
      }
    }
    // A metre scale along the floor's margin, at the end away from the door.
    ctx.fillStyle = colour.muted;
    ctx.textAlign = "right";
    ctx.fillRect(v.x(room.width) - v.scale, v.y(0) + 13, v.scale, 2);
    ctx.fillText("1 m", v.x(room.width) - v.scale - 4, v.y(0) + 17);
  }

  function spotSquare(v, s, fill, stroke) {
    const R = page.R;
    const b = R.spotBox;
    const x0 = b[4 * s];
    const x1 = b[4 * s + 1];
    const y0 = b[4 * s + 2];
    const y1 = b[4 * s + 3];
    const { ctx } = v;
    if (fill) {
      ctx.fillStyle = fill;
      ctx.fillRect(v.x(x0), v.y(y1), (x1 - x0) * v.scale, (y1 - y0) * v.scale);
    }
    if (stroke) {
      ctx.strokeStyle = stroke;
      ctx.lineWidth = 1.2;
      ctx.strokeRect(v.x(x0) + 0.5, v.y(y1) + 0.5, (x1 - x0) * v.scale - 1, (y1 - y0) * v.scale - 1);
    }
  }

  function marker(v, p, shape, fill, stroke, size = 5, line = 2) {
    const R = page.R;
    const x = v.x(R.pointCentre[2 * p]);
    const y = v.y(R.pointCentre[2 * p + 1]);
    const { ctx } = v;
    ctx.beginPath();
    if (shape === "diamond") {
      ctx.moveTo(x, y - size - 2);
      ctx.lineTo(x + size + 2, y);
      ctx.lineTo(x, y + size + 2);
      ctx.lineTo(x - size - 2, y);
      ctx.closePath();
    } else {
      ctx.arc(x, y, size, 0, 2 * Math.PI);
    }
    if (fill) {
      ctx.fillStyle = fill;
      ctx.fill();
    }
    if (stroke) {
      ctx.strokeStyle = stroke;
      ctx.lineWidth = line;
      ctx.stroke();
    }
  }

  function candidates(v) {
    const R = page.R;
    v.ctx.fillStyle = colour.candidate;
    for (let p = 0; p < R.nPoints; p++) {
      if (R.pointConfigured[p]) continue;
      v.ctx.fillRect(v.x(R.pointCentre[2 * p]) - 0.75, v.y(R.pointCentre[2 * p + 1]) - 0.75, 1.5, 1.5);
    }
  }

  function scaleBar(id, top, label, words) {
    const canvas = $(id);
    const ctx = canvas.getContext("2d");
    const ratio = window.devicePixelRatio || 1;
    const width = 260;
    canvas.width = width * ratio;
    canvas.height = 34 * ratio;
    canvas.style.width = `${width}px`;
    canvas.style.height = "34px";
    ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
    for (let i = 0; i < 240; i++) {
      ctx.fillStyle = viridis(i / 239);
      ctx.fillRect(10 + i, 2, 1, 12);
    }
    ctx.fillStyle = colour.ink;
    ctx.font = "11px Outfit, system-ui, sans-serif";
    ctx.textAlign = "center";
    // Ticks at whole steps of a round size, at most six of them.
    const step = [10, 20, 25, 50, 100, 200, 500].find((s) => top / s <= 6) || top;
    for (let value = 0; value <= top + 1e-9; value += step) {
      ctx.fillText(`${value}`, 10 + (value / top) * 239, 28);
    }
    $(label).textContent = words;
  }

  // ---------------------------------------------------------------------
  // The three maps
  // ---------------------------------------------------------------------

  // Each map draws its results only from an answer: with no answer, or one
  // refused, it shows the room, the candidates and the reader's own choices.

  function drawPlacement() {
    const R = page.R;
    const res = page.result;
    const v = frame($("map-placement"));
    drawRoom(v);
    if (res && res.coverage) {
      for (let s = 0; s < R.nSpots; s++) {
        if (res.coverage.detected[s]) spotSquare(v, s, viridis(res.coverage.time[s] / DETECT_SCALE), null);
        else spotSquare(v, s, null, colour.ink);
      }
    }
    candidates(v);
    if (res && res.greedy) {
      for (const p of res.greedy.sensors) {
        // A wider line of the background's colour under it, clear of the squares.
        marker(v, p, "diamond", null, colour.air, 5, 5);
        marker(v, p, "diamond", null, colour.best, 5);
      }
    }
    for (const p of page.state.sensors) marker(v, p, "circle", colour.ink, colour.air, 5);
  }

  function drawBacktrack() {
    const R = page.R;
    const res = page.result;
    const v = frame($("map-backtrack"));
    drawRoom(v);
    const fit = res && res.backtrack ? res.backtrack.consistent : null;
    if (fit) {
      for (let s = 0; s < R.nSpots; s++) {
        if (fit[s]) spotSquare(v, s, colour.blue, null);
        else spotSquare(v, s, null, colour["ruled-out"]);
      }
    }
    if (res && !res.refused.backtrack) {
      const fired = page.state.mode === "spot" && res.simulated ? res.simulated.detections : page.state.detections;
      for (const p of page.state.sensors) {
        if (fired && fired.has(p)) marker(v, p, "circle", colour.ink, colour.air, 6);
        else marker(v, p, "circle", colour.air, colour.ink, 6);
      }
    } else {
      // Neither fired nor quiet: with no tracing there is nothing to say of them.
      for (const p of page.state.sensors) marker(v, p, "circle", colour.muted, null, 6);
    }
    if (page.state.mode === "spot") {
      const s = page.state.releaseSpot;
      const x = v.x(R.spotCentre[2 * s]);
      const y = v.y(R.spotCentre[2 * s + 1]);
      v.ctx.strokeStyle = colour.ink;
      v.ctx.lineWidth = 2.5;
      v.ctx.beginPath();
      v.ctx.arc(x, y, 11, 0, 2 * Math.PI);
      v.ctx.stroke();
    }
  }

  function drawClean() {
    const R = page.R;
    const res = page.result;
    const v = frame($("map-clean"));
    drawRoom(v);
    const top = cleanScaleTop();
    const clean = res && res.clean ? res.clean : [];
    for (let s = 0; s < clean.length; s++) {
      const t = clean[s];
      if (Number.isFinite(t)) {
        spotSquare(v, s, viridis(t / top), null);
      } else {
        spotSquare(v, s, colour.air, colour.ink);
        const b = R.spotBox;
        v.ctx.strokeStyle = colour.ink;
        v.ctx.lineWidth = 1;
        v.ctx.beginPath();
        v.ctx.moveTo(v.x(b[4 * s]), v.y(b[4 * s + 3]));
        v.ctx.lineTo(v.x(b[4 * s + 1]), v.y(b[4 * s + 2]));
        v.ctx.moveTo(v.x(b[4 * s]), v.y(b[4 * s + 2]));
        v.ctx.lineTo(v.x(b[4 * s + 1]), v.y(b[4 * s + 3]));
        v.ctx.stroke();
      }
    }
    const s = page.state.cleanSpot;
    v.ctx.strokeStyle = colour.ink;
    v.ctx.lineWidth = 2.5;
    v.ctx.beginPath();
    v.ctx.arc(v.x(R.spotCentre[2 * s]), v.y(R.spotCentre[2 * s + 1]), 11, 0, 2 * Math.PI);
    v.ctx.stroke();
  }

  function cleanScaleTop() {
    const R = page.R;
    // The longest clean time the run can show: its end less the hold.
    return R.cap - R.onset - R.hold;
  }

  // ---------------------------------------------------------------------
  // Words
  // ---------------------------------------------------------------------

  function setText(id, text) {
    const node = $(id);
    if (node) node.textContent = text;
  }

  const ANSWERS = ["placement", "coverage", "backtrack", "clean"];
  const DETAILS = ["placement-detail", "backtrack-detail", "clean-detail"];

  function writeSentences() {
    const res = page.result;
    if (!res) {
      // No answer: the old numbers go, every sentence says why.
      const words = D.noAnswer(page.problems);
      for (const key of ANSWERS) setText(`answer-${key}`, words);
      for (const id of DETAILS) setText(id, "");
      return;
    }
    for (const key of ANSWERS) setText(`answer-${key}`, res.sentences[key]);
    const n = page.state.sensors.length;
    setText(
      "placement-detail",
      res.greedy
        ? `Your layout: ${n} sensor${n === 1 ? "" : "s"}. The best ${page.state.count} ` +
            `detect, scored on the releases they were chosen on, as each is added: ${res.greedy.shares.map(D.percent).join(", ")}.`
        : ""
    );
    const bt = res.simulated;
    setText(
      "backtrack-detail",
      res.refused.backtrack
        ? ""
        : page.state.mode === "spot" && bt
          ? `The demonstration's release is ${trimmedSize(bt.size)} units, the size nearest your ` +
              `choice whose detections the records hold exactly; ${bt.detections.size} of ` +
              `${n} sensors fire.`
          : `Release sizes considered: ${page.state.sizeRange[0]} to ${page.state.sizeRange[1]} units; ` +
              `tolerance ${page.state.tolerance} s; watched ${page.state.window} s after the first detection.`
    );
    const s = page.state.cleanSpot;
    setText(
      "clean-detail",
      res.clean ? `Selected spot: ${D.spotWords(page.R, s)}, ${D.cleanWords(page.R, s, res.clean[s])}.` : ""
    );
  }

  /** A setting's number as the strip writes it: four figures, or that it is none. */
  function shortNumber(value) {
    return Number.isFinite(value) ? Number(value.toPrecision(4)).toString() : "not a number";
  }

  /** The regions' weights in a few words: one weight everywhere, or each region off the rest's. */
  function weightWords(regions) {
    const apart = page.R.meta.regions
      .map((region, n) => [region.name, regions[n][4]])
      .filter(([, weight]) => weight !== 1);
    if (!apart.length) return "1 everywhere";
    return `${apart.map(([name, weight]) => `${name} ${weight}`).join(", ")}, the rest 1`;
  }

  /**
   * Every input's name, its value in `state` in a few words and whether a
   * reader can change it, in the strip's order (REQ-U02).
   */
  function settingsInWords(state) {
    const R = page.R;
    const a = R.meta.source.attributes;
    const units = (value) => `${shortNumber(value)} unit${value === 1 ? "" : "s"}`;
    const [low, high] = state.sizeRange;
    return [
      ["size", "Release size", units(state.size), true],
      ["floor", "Noise floor", `${shortNumber(state.floor)} per cubic metre`, true],
      ["budget", "Time budget", state.budget === null ? "none" : `${shortNumber(state.budget)} s`, true],
      ["weights", "Region weights", weightWords(state.regions), true],
      ["tolerance", "Timing tolerance", `${shortNumber(state.tolerance)} s`, true],
      ["window", "Watch time", `${shortNumber(state.window)} s`, true],
      ["range", "Sizes traced", `${shortNumber(low)} to ${shortNumber(high)} units`, true],
      ["count", "Best layout", `${shortNumber(state.count)} sensor${state.count === 1 ? "" : "s"}`, true],
      ["flow", "Airflow", "normal operation", false],
      ["slice", "Room", `2D slice, ${R.meta.room.width} m by ${R.meta.room.height} m`, false],
      ["cap", "Each run", `at most ${a.cap / 60} minutes`, false],
    ];
  }

  /** The strip beside the map: every input's value now, and its default. */
  function writeStrip() {
    const list = $("strip-items");
    const now = settingsInWords(page.state);
    const defaults = settingsInWords(page.defaults);
    if (!list.children.length) {
      for (const [key, name] of now) {
        const term = document.createElement("dt");
        term.textContent = name;
        const value = document.createElement("dd");
        value.id = `strip-${key}`;
        list.appendChild(term);
        list.appendChild(value);
      }
    }
    now.forEach(([key, , words, changeable], n) => {
      const usual = defaults[n][2];
      const node = $(`strip-${key}`);
      if (!changeable) node.textContent = `${words} (fixed)`;
      else node.textContent = words === usual ? `${words} (default)` : `${words} (default ${usual})`;
      node.className = words === usual ? "" : "changed";
    });
    setText("count-value", shortNumber(page.state.count));
  }

  /** The identifiers of the spots the reader picked, in the technical details. */
  function writeSpotNames() {
    const names = page.R.meta.spots.names;
    setText("technical-spots", `traced: ${names[page.state.releaseSpot]}; clean time: ${names[page.state.cleanSpot]}`);
  }

  /** The message above the answers: shown, naming each input that cannot be used, or hidden. */
  function writeStatus() {
    const status = $("status");
    if (page.problems.length) {
      status.textContent = page.problems.join(" ");
      status.className = "status problem";
      status.hidden = false;
    } else {
      status.textContent = "";
      status.className = "status";
      status.hidden = true;
    }
  }

  function trimmedSize(value) {
    return Number(value.toPrecision(3)).toString();
  }

  /** Where a sensor is, in the words the sentences use for a release spot. */
  function pointWords(R, p) {
    return `${R.pointCentre[2 * p].toFixed(2)} m along, ${R.pointCentre[2 * p + 1].toFixed(2)} m up`;
  }

  function detectionTable() {
    const body = $("detections-body");
    body.textContent = "";
    const R = page.R;
    const st = page.state;
    for (const p of st.sensors) {
      const row = document.createElement("tr");
      const fired = st.detections.has(p);
      row.innerHTML =
        `<td>Sensor at ${pointWords(R, p)}</td>` +
        `<td><input type="checkbox" aria-label="Fired" data-point="${p}" class="fired"${fired ? " checked" : ""}></td>` +
        `<td><input type="number" step="any" aria-label="Time it fired, seconds" inputmode="decimal" data-point="${p}" class="fired-time" value="${fired ? st.detections.get(p).toFixed(1) : ""}"></td>`;
      body.appendChild(row);
    }
    for (const box of body.querySelectorAll("input")) {
      box.addEventListener("change", () => {
        const next = new Map();
        for (const tick of body.querySelectorAll("input.fired")) {
          if (!tick.checked) continue;
          const p = Number(tick.dataset.point);
          const time = body.querySelector(`input.fired-time[data-point="${p}"]`);
          // An empty or unreadable time stays unknown (NaN), never 0 s: the
          // tracing refuses until every sensor marked as fired has a time.
          next.set(p, D.boxNumber(time.value));
        }
        update("detections", { detections: next });
      });
    }
    $("detections").hidden = st.mode !== "detections";
  }

  // ---------------------------------------------------------------------
  // State and timing
  // ---------------------------------------------------------------------

  /**
   * The answers of the inputs in the boxes, or none: an input no answer can
   * use leaves `result` null and names itself in `problems`.
   */
  function compute() {
    page.problems = D.checkInputs(page.R, page.state);
    page.result = null;
    if (page.problems.length) return;
    try {
      page.result = D.answer(page.R, page.state);
    } catch (error) {
      // The checks above should leave no way here; if one is found, the
      // page still shows no answer rather than the last one.
      page.problems = [`The answers could not be computed: ${error.message}.`];
    }
  }

  function render() {
    paint();
    writeStatus();
    writeSentences();
    writeStrip();
    writeSpotNames();
    drawPlacement();
    drawBacktrack();
    drawClean();
  }

  function drawScales() {
    paint();
    scaleBar("scale-placement", DETECT_SCALE, "scale-placement-label", "Seconds from the release to its detection (hollow: not detected)");
    scaleBar("scale-clean", cleanScaleTop(), "scale-clean-label", "Seconds from the release until the room is clean (crossed: not shown clean within the run)");
  }

  /**
   * Apply a change of the controls, recompute every answer and redraw.
   * Resolves with the milliseconds from the change to the next frame painted.
   */
  function update(control, changes) {
    const start = performance.now();
    Object.assign(page.state, changes);
    compute();
    render();
    if (control === "sensors" || control === "mode") detectionTable();
    return new Promise((resolve) => {
      requestAnimationFrame(() => {
        const elapsed = performance.now() - start;
        page.timings.push({ control, ms: elapsed });
        setText("timing", page.result ? `Answers updated in ${Math.round(elapsed)} ms.` : "");
        resolve(elapsed);
      });
    });
  }

  function regionList() {
    return page.R.meta.regions.map((region, n) => {
      const input = $(`weight-${n}`);
      const weight = input ? Number(input.value) : region.weight;
      return [...region.box, weight];
    });
  }

  /**
   * The point a click means: a sensor the reader placed when the click is on
   * its marker (a fingertip's width of it, for a touch), so a sensor can be
   * removed where the points lie closer together than its marker; otherwise
   * the nearest point.
   */
  function nearestPoint(canvas, event, onlyCandidates) {
    const R = page.R;
    const v = canvas._view;
    const box = canvas.getBoundingClientRect();
    const px = event.clientX - box.left;
    const py = event.clientY - box.top;
    const reach = event.pointerType === "touch" ? 16 : 6;
    let held = -1;
    let near = reach * reach;
    for (const p of page.state.sensors) {
      const dx = v.x(R.pointCentre[2 * p]) - px;
      const dy = v.y(R.pointCentre[2 * p + 1]) - py;
      const d = dx * dx + dy * dy;
      if (d <= near) {
        near = d;
        held = p;
      }
    }
    if (held >= 0) return held;
    let best = -1;
    let gap = 10 * 10;
    for (let p = 0; p < R.nPoints; p++) {
      if (onlyCandidates && R.pointConfigured[p] && !page.state.sensors.includes(p)) continue;
      const dx = v.x(R.pointCentre[2 * p]) - px;
      const dy = v.y(R.pointCentre[2 * p + 1]) - py;
      const d = dx * dx + dy * dy;
      if (d < gap) {
        gap = d;
        best = p;
      }
    }
    return best;
  }

  function nearestSpot(canvas, event) {
    const R = page.R;
    const v = canvas._view;
    const box = canvas.getBoundingClientRect();
    const px = event.clientX - box.left;
    const py = event.clientY - box.top;
    let best = -1;
    let gap = 14 * 14;
    for (let s = 0; s < R.nSpots; s++) {
      const dx = v.x(R.spotCentre[2 * s]) - px;
      const dy = v.y(R.spotCentre[2 * s + 1]) - py;
      const d = dx * dx + dy * dy;
      if (d < gap) {
        gap = d;
        best = s;
      }
    }
    return best;
  }

  function configuredSensors() {
    const out = [];
    for (let p = 0; p < page.R.nPoints; p++) if (page.R.pointConfigured[p]) out.push(p);
    return out;
  }

  function wire() {
    const R = page.R;
    const st = page.state;
    // Every box's value goes into the state as it is, a bad one included:
    // the check before the answers decides, never the handler.
    const number = (id, key) =>
      $(id).addEventListener("change", (e) => update(key, { [key]: D.boxNumber(e.target.value) }));
    number("size", "size");
    number("floor", "floor");
    number("tolerance", "tolerance");
    number("window", "window");
    number("count", "count");
    const budget = () => {
      const on = $("budget-on").checked;
      $("budget").disabled = !on;
      update("budget", { budget: on ? D.boxNumber($("budget").value) : null });
    };
    $("budget-on").addEventListener("change", budget);
    $("budget").addEventListener("change", budget);
    const range = () => {
      const low = D.boxNumber($("size-low").value);
      const high = D.boxNumber($("size-high").value);
      update("sizeRange", { sizeRange: [low, high] });
    };
    $("size-low").addEventListener("change", range);
    $("size-high").addEventListener("change", range);
    R.meta.regions.forEach((region, n) => {
      $(`weight-${n}`).addEventListener("input", (e) => {
        $(`weight-${n}-value`).textContent = e.target.value;
        update("weights", { regions: regionList() });
      });
    });
    $("map-placement").addEventListener("click", (event) => {
      const p = nearestPoint($("map-placement"), event, true);
      if (p < 0) return;
      const sensors = st.sensors.includes(p) ? st.sensors.filter((q) => q !== p) : [...st.sensors, p];
      const detections = new Map([...st.detections].filter(([q]) => sensors.includes(q)));
      update("sensors", { sensors, detections });
    });
    $("use-configured").addEventListener("click", () =>
      update("sensors", { sensors: configuredSensors(), detections: new Map() })
    );
    $("use-best").addEventListener("click", () => {
      if (page.result && page.result.greedy) {
        const best = page.result.greedy.sensors;
        update("sensors", { sensors: [...best], chosen: [...best], detections: new Map() });
      }
    });
    $("clear-sensors").addEventListener("click", () => update("sensors", { sensors: [], detections: new Map() }));
    for (const radio of document.querySelectorAll("input[name=mode]")) {
      radio.addEventListener("change", (e) => {
        const changes = { mode: e.target.value };
        if (e.target.value === "detections" && page.result && page.result.simulated) {
          changes.detections = new Map(page.result.simulated.detections);
        }
        update("mode", changes);
      });
    }
    $("map-backtrack").addEventListener("click", (event) => {
      const s = nearestSpot($("map-backtrack"), event);
      if (s >= 0) update("releaseSpot", { releaseSpot: s, mode: "spot" }).then(() => {
        $("mode-spot").checked = true;
        detectionTable();
      });
    });
    $("map-clean").addEventListener("click", (event) => {
      const s = nearestSpot($("map-clean"), event);
      if (s >= 0) update("cleanSpot", { cleanSpot: s });
    });
    window.addEventListener("resize", () => render());
    DARK.addEventListener("change", () => {
      drawScales();
      render();
    });
  }

  // ---------------------------------------------------------------------
  // The settings, with their defaults and where each comes from (REQ-U02)
  // ---------------------------------------------------------------------

  /** Where a candidate rule's points are, in words, by the rule's name (prompt 120). */
  function ruleWords(rule) {
    const t = page.R.meta.thinning;
    return {
      below_height: `below ${t.lowest} m`,
      on_floor_returns: "on stands over a floor return",
      on_door_leaves: "on a door's leaf",
      in_narrow_gaps: `in a gap narrower than ${t.narrowest} m`,
      stands_near_doors: `on stands within ${t.door_clearance} m of a door`,
      on_machine_vents: "on a machine's vent",
    }[rule.name];
  }

  function assumptions() {
    const R = page.R;
    const a = R.meta.source.attributes;
    const room = R.meta.room;
    // The scope block's one number: the room's air changes an hour (prompt 122).
    setText("scope-ach", `${Math.round(room.air_changes_per_hour)}`);
    setText("spot-count", String(R.nSpots));
    $("back-link").setAttribute("href", R.meta.page.back_link);
    const litres = (a.counter_flow_rate * 60000).toFixed(1);
    // This room's own floor returns: a room with one blocked or missing has fewer.
    const returns = room.boundaries.filter((b) => b.edge === "bottom" && b.type.endsWith("_outlet")).length;
    const fixed = [
      [
        "Airflow",
        `normal operation: the ceiling's HEPA supply, the ${returns} floor ` +
          `${returns === 1 ? "return" : "returns"} and the hood exhaust running`,
        "fixed: the one airflow every release was simulated in",
      ],
      [
        "2D slice",
        `a vertical section of the room, ${room.width} m by ${room.height} m, per metre of depth, ` +
          `on ${room.grid[0]} by ${room.grid[1]} cells`,
        "fixed: how the room was simulated",
      ],
      [
        "Length of each run",
        `each run ends ${a.cap / 60} minutes after its start (${a.cap - a.release_onset} s after ` +
          `the release); a room must stay clean for the ${a.hold} s hold before the run ends, so ` +
          `a run shows a room clean only up to ${a.cap - a.release_onset - a.hold} s after the ` +
          `release, and beyond it the page says "${D.notShownWords(a.cap - a.release_onset - a.hold)}"`,
        "fixed: chosen before the releases were simulated",
      ],
      [
        "Where a sensor may go",
        `every point the runs read on a wall, the ceiling, furniture or a stand, but the ` +
          `${R.meta.thinning.left_out} a rule leaves out: ` +
          R.meta.thinning.rules.map((rule) => `${rule.count} ${ruleWords(rule)} (${rule.reason})`).join("; "),
        "fixed: what is practical to install, to service and to walk past",
      ],
      [
        "What is counted",
        `particles of ${a.channel_diameter * 1e6} micrometres and larger, counted together; the ` +
          `class limit is ${a.class_limit.toLocaleString("en-GB")} per cubic metre (ISO 14644-1 class 5)`,
        "fixed: ISO 14644-1, the clean room standard",
      ],
    ];
    const body = $("fixed-body");
    for (const [name, value, source] of fixed) {
      const row = document.createElement("tr");
      for (const text of [name, value, source]) {
        const cell = document.createElement("td");
        cell.textContent = text;
        row.appendChild(cell);
      }
      body.appendChild(row);
    }
    setText("size-default", `1 unit: ${R.meta.release.unit}`);
    setText(
      "floor-default",
      `${R.defaultFloor.toFixed(1)} per cubic metre: ISO 14644-1 Annex A.4.4, ${a.counter_count} ` +
        `particles in one sample of a counter drawing ${litres} litres a minute for ` +
        `${a.counter_sample_time} s`
    );
    setText("tolerance-default", `${R.tolerance} s: one counting window`);
    setText(
      "window-default",
      `${R.window} s, for entered detections; a demonstration is watched to its run's end`
    );
    setText("range-default", `${R.sizeRange[0]} to ${R.sizeRange[1]} units: the sizes the records cover`);
    const weights = $("weights");
    R.meta.regions.forEach((region, n) => {
      const row = document.createElement("div");
      row.className = "weight";
      row.innerHTML =
        `<label for="weight-${n}">${region.name}</label>` +
        `<input type="range" id="weight-${n}" min="0" max="10" step="1" value="${region.weight}">` +
        `<span id="weight-${n}-value">${region.weight}</span>`;
      weights.appendChild(row);
    });
    $("size").value = "1";
    $("floor").value = R.defaultFloor.toFixed(1);
    $("floor").setAttribute("min", String(R.lowestFloor));
    $("count").setAttribute("max", String(D.countLimit(R)));
    $("tolerance").value = String(R.tolerance);
    $("window").value = String(R.window);
    $("size-low").value = String(R.sizeRange[0]);
    $("size-high").value = String(R.sizeRange[1]);
    technical();
  }

  /** The identifiers behind the page, all in the one block that is closed at load. */
  function technical() {
    const R = page.R;
    const a = R.meta.source.attributes;
    const sensors = configuredSensors().map((p) => `${R.meta.points.names[p]} (${pointWords(R, p)})`);
    const rows = [
      ["Records", `${R.meta.source.file}, sha256 ${R.meta.source.sha256}`],
      ["Made at commit", a.commit],
      ["Airflow", `the batch's stored flow, fingerprint ${a.flow_fingerprint}`],
      [
        "Configuration",
        `room: configs/clean_room_default.yaml, sha256 ${a.base_sha256.slice(0, 12)}; releases: ` +
          `configs/decision/release_batch.yaml, sha256 ${a.batch_sha256.slice(0, 12)}; page: ` +
          "configs/decision/page.yaml",
      ],
      [
        "Release spots and sensor points",
        `${R.nSpots} spots and ${R.nPoints} points; candidates kept: ` +
          `${R.meta.thinning.candidates_kept} of ${R.meta.thinning.candidates}`,
      ],
      ["Original sensors", sensors.join("; ")],
      ["Spots picked", "", "technical-spots"],
      [
        "Checks behind the limits",
        "turbulence at a jet's impingement VAL-020 and behind a step VAL-019; particles in a room " +
          "VAL-021, closed as a documented gap; deposition Lai and Nazaroff's model, VAL-025; the " +
          "held-out share docs/reports/audit_round3.md",
      ],
      [
        "Choices on record",
        "the runs' length: Alex, 2026-12-11; where a sensor may go: Alex, 2026-12-15 and " +
          "2026-12-19 (prompts 114, 120 and 121)",
      ],
    ];
    const body = $("technical-body");
    for (const [name, value, id] of rows) {
      const row = document.createElement("tr");
      const head = document.createElement("td");
      head.textContent = name;
      const cell = document.createElement("td");
      cell.textContent = value;
      if (id) cell.id = id;
      row.appendChild(head);
      row.appendChild(cell);
      body.appendChild(row);
    }
  }

  function defaultState() {
    const R = page.R;
    const sensors = configuredSensors();
    const spot = D.defaultReleaseSpot(R, sensors, R.defaultFloor, 1, R.sizeRange);
    return {
      sensors,
      count: 4,
      floor: R.defaultFloor,
      size: 1,
      budget: null,
      regions: R.meta.regions.map((region) => [...region.box, region.weight]),
      tolerance: R.tolerance,
      window: R.window,
      sizeRange: [...R.sizeRange],
      mode: "spot",
      releaseSpot: spot,
      detections: new Map(),
      cleanSpot: spot,
    };
  }

  async function start() {
    if (!globalThis.DECISION_DATA) {
      setText("status", "The simulation's records are missing from this copy of the page, so it has no answers.");
      setText("timing", "The data file data/records.js is missing: run scripts/page_data.py.");
      return;
    }
    setText("status", "Reading the records...");
    page.R = await D.loadRecords(globalThis.DECISION_DATA);
    page.state = defaultState();
    page.defaults = defaultState();
    assumptions();
    drawScales();
    wire();
    await update("load", {});
    detectionTable();
    document.body.dataset.ready = "true";
    if (location.hash === "#time-controls") {
      // REQ-U04's timing, written into the page for a browser run without a person.
      const result = await timeControls(3);
      const out = document.createElement("pre");
      out.id = "timing-result";
      out.textContent = JSON.stringify(result);
      document.body.appendChild(out);
    }
  }

  /**
   * Time every control of the page (REQ-U04): each change and its undoing,
   * `rounds` times, from the change to the next frame painted. Resolves with
   * every timing and the slowest per control.
   */
  async function timeControls(rounds = 3) {
    const R = page.R;
    const base = defaultState();
    let extra = -1;
    for (let p = 0; p < R.nPoints && extra < 0; p++) {
      if (!R.pointConfigured[p] && !base.sensors.includes(p)) extra = p;
    }
    const other = (base.releaseSpot + 1) % R.nSpots;
    const heavier = base.regions.map((r) => [...r.slice(0, 4), 3]);
    const plans = [
      ["size", { size: 2 }, { size: base.size }],
      ["floor", { floor: 100 }, { floor: base.floor }],
      ["budget", { budget: 60 }, { budget: base.budget }],
      ["weights", { regions: heavier }, { regions: base.regions }],
      ["tolerance", { tolerance: 30 }, { tolerance: base.tolerance }],
      ["window", { window: 300 }, { window: base.window }],
      ["sizeRange", { sizeRange: [0.1, 10] }, { sizeRange: base.sizeRange }],
      ["count", { count: 8 }, { count: base.count }],
      ["sensors", { sensors: [...base.sensors, extra] }, { sensors: base.sensors }],
      ["mode", { mode: "detections", detections: new Map([[base.sensors[0], 10]]) }, { mode: "spot", detections: new Map() }],
      ["releaseSpot", { releaseSpot: other }, { releaseSpot: base.releaseSpot }],
      ["cleanSpot", { cleanSpot: other }, { cleanSpot: base.cleanSpot }],
    ];
    const all = [];
    for (let round = 0; round < rounds; round++) {
      for (const [control, change, undo] of plans) {
        all.push({ control, round, ms: await update(control, change) });
        all.push({ control, round, ms: await update(control, undo) });
      }
    }
    const slowest = {};
    for (const { control, ms } of all) slowest[control] = Math.max(slowest[control] || 0, ms);
    return { all, slowest, userAgent: navigator.userAgent };
  }

  /** For timing each control in a real browser: the page's state and its update. */
  globalThis.decisionPage = { page, update, defaultState, timeControls };

  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", start);
  else start();
})();
