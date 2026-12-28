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
  const INK = "#1A1A18";
  const MUTED = "#8A8A82";
  const SOLID = "#C9C7BF";
  const BLUE = "#0072B2";
  const ACCENT = "#2B5C3A";
  const DETECT_SCALE = 120; // seconds at the top of the detection map's scale
  // `result` is null while an input cannot be used; `problems` then says which.
  const page = { R: null, state: null, result: null, problems: [], timings: [] };

  function $(id) {
    return document.getElementById(id);
  }

  function viridis(fraction) {
    const f = Math.min(1, Math.max(0, fraction)) * (VIRIDIS.length - 1);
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
    const margin = 28;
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

  function drawRoom(v) {
    const R = page.R;
    const room = R.meta.room;
    const { ctx } = v;
    ctx.clearRect(0, 0, v.width, v.height);
    ctx.fillStyle = "#FFFFFF";
    ctx.fillRect(v.x(0), v.y(room.height), room.width * v.scale, room.height * v.scale);
    ctx.font = "11px Outfit, system-ui, sans-serif";
    for (const o of room.obstacles) {
      const [x0, x1, y0, y1] = o.box;
      ctx.fillStyle = SOLID;
      ctx.fillRect(v.x(x0), v.y(y1), (x1 - x0) * v.scale, (y1 - y0) * v.scale);
      ctx.fillStyle = INK;
      ctx.textAlign = "center";
      ctx.fillText(o.name.replace(/_/g, " "), v.x((x0 + x1) / 2), v.y((y0 + y1) / 2));
    }
    ctx.strokeStyle = INK;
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
        ctx.strokeStyle = MUTED;
        ctx.setLineDash([6, 4]);
      } else if (b.type === "velocity_inlet") {
        ctx.strokeStyle = BLUE;
      } else {
        ctx.strokeStyle = INK;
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
            ? b.name
            : b.name.startsWith("hood")
              ? "hood exhaust"
              : "return";
      ctx.fillStyle = INK;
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
    // A metre scale along the floor's margin.
    ctx.fillStyle = MUTED;
    ctx.textAlign = "left";
    ctx.fillRect(v.x(0), v.y(0) + 20, v.scale, 2);
    ctx.fillText("1 m", v.x(0) + v.scale + 4, v.y(0) + 25);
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

  function marker(v, p, shape, fill, stroke, size = 5) {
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
      ctx.lineWidth = 2;
      ctx.stroke();
    }
  }

  function candidates(v) {
    const R = page.R;
    v.ctx.fillStyle = "rgba(138, 138, 130, 0.35)";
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
    ctx.fillStyle = INK;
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
        else spotSquare(v, s, null, INK);
      }
    }
    candidates(v);
    if (res && res.greedy) for (const p of res.greedy.sensors) marker(v, p, "diamond", null, ACCENT, 5);
    for (const p of page.state.sensors) marker(v, p, "circle", INK, "#FFFFFF", 5);
  }

  function drawBacktrack() {
    const R = page.R;
    const res = page.result;
    const v = frame($("map-backtrack"));
    drawRoom(v);
    const fit = res && res.backtrack ? res.backtrack.consistent : null;
    if (fit) {
      for (let s = 0; s < R.nSpots; s++) {
        if (fit[s]) spotSquare(v, s, BLUE, null);
        else spotSquare(v, s, null, "#D8D6CF");
      }
    }
    if (res && !res.refused.backtrack) {
      const fired = page.state.mode === "spot" && res.simulated ? res.simulated.detections : page.state.detections;
      for (const p of page.state.sensors) {
        if (fired && fired.has(p)) marker(v, p, "circle", INK, "#FFFFFF", 6);
        else marker(v, p, "circle", "#FFFFFF", INK, 6);
      }
    } else {
      // Neither fired nor quiet: with no tracing there is nothing to say of them.
      for (const p of page.state.sensors) marker(v, p, "circle", MUTED, null, 6);
    }
    if (page.state.mode === "spot") {
      const s = page.state.releaseSpot;
      const x = v.x(R.spotCentre[2 * s]);
      const y = v.y(R.spotCentre[2 * s + 1]);
      v.ctx.strokeStyle = INK;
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
        spotSquare(v, s, "#FFFFFF", INK);
        const b = R.spotBox;
        v.ctx.strokeStyle = INK;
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
    v.ctx.strokeStyle = INK;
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
      for (const key of ANSWERS) {
        setText(`answer-${key}`, words);
        setText(`lead-${key}`, words);
      }
      for (const id of DETAILS) setText(id, "");
      return;
    }
    for (const key of ANSWERS) {
      setText(`answer-${key}`, res.sentences[key]);
      setText(`lead-${key}`, res.sentences[key]);
    }
    const n = page.state.sensors.length;
    setText(
      "placement-detail",
      res.greedy
        ? `Your layout: ${n} sensor${n === 1 ? "" : "s"}. The best ${page.state.count} ` +
            `detect, as each is added: ${res.greedy.shares.map(D.percent).join(", ")}.`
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
      res.clean ? `Selected spot: ${page.R.meta.spots.names[s]}, ${D.cleanWords(page.R, s, res.clean[s])}.` : ""
    );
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

  function detectionTable() {
    const body = $("detections-body");
    body.textContent = "";
    const R = page.R;
    const st = page.state;
    for (const p of st.sensors) {
      const row = document.createElement("tr");
      const name = R.meta.points.names[p] || `point ${p}`;
      const fired = st.detections.has(p);
      row.innerHTML =
        `<td>${name} (${R.pointCentre[2 * p].toFixed(2)} m, ${R.pointCentre[2 * p + 1].toFixed(2)} m)</td>` +
        `<td><input type="checkbox" data-point="${p}" class="fired"${fired ? " checked" : ""}></td>` +
        `<td><input type="number" step="any" data-point="${p}" class="fired-time" value="${fired ? st.detections.get(p).toFixed(1) : ""}"></td>`;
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
    writeStatus();
    writeSentences();
    drawPlacement();
    drawBacktrack();
    drawClean();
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

  function nearestPoint(canvas, event, onlyCandidates) {
    const R = page.R;
    const v = canvas._view;
    const box = canvas.getBoundingClientRect();
    const px = event.clientX - box.left;
    const py = event.clientY - box.top;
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
        update("sensors", { sensors: [...page.result.greedy.sensors], detections: new Map() });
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
  }

  // ---------------------------------------------------------------------
  // The assumptions, with their defaults and where each comes from (REQ-U02)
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
    }[rule.name];
  }

  function assumptions() {
    const R = page.R;
    const a = R.meta.source.attributes;
    const room = R.meta.room;
    // The scope block's one number: the room's air changes an hour (prompt 122).
    setText("scope-ach", `${Math.round(room.air_changes_per_hour)}`);
    const litres = (a.counter_flow_rate * 60000).toFixed(1);
    const fixed = [
      [
        "Flow state",
        "normal operation: the ceiling's HEPA supply, the four floor returns and the hood exhaust running",
        `the batch's stored flow, fingerprint ${a.flow_fingerprint.slice(0, 12)}`,
      ],
      [
        "2D slice",
        `a vertical section of the room, ${room.width} m by ${room.height} m, per metre of depth, ` +
          `on ${room.grid[0]} by ${room.grid[1]} cells`,
        "configs/clean_room_default.yaml",
      ],
      [
        "Cap",
        `each run ends ${a.cap / 60} minutes after its start (${a.cap - a.release_onset} s after ` +
          `the release); a room must stay clean for the ${a.hold} s hold before the run ends, so ` +
          `a run shows a room clean only up to ${a.cap - a.release_onset - a.hold} s after the ` +
          `release, and beyond it the page says "${D.notShownWords(a.cap - a.release_onset - a.hold)}"`,
        "configs/decision/release_batch.yaml (Alex, 2026-12-11)",
      ],
      [
        "Sensor candidates",
        `every point the runs read on a wall, the ceiling, furniture or a stand, but the ` +
          `${R.meta.thinning.left_out} a rule leaves out: ` +
          R.meta.thinning.rules.map((rule) => `${rule.count} ${ruleWords(rule)} (${rule.reason})`).join("; "),
        "configs/decision/page.yaml (Alex, 2026-12-15; prompt 120)",
      ],
      [
        "What is counted",
        `particles of ${a.channel_diameter * 1e6} um and larger, counted cumulatively; the class ` +
          `limit is ${a.class_limit.toLocaleString("en-GB")} per m3 (ISO 14644-1 class 5)`,
        "ISO 14644-1; configs/clean_room_default.yaml",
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
      `${R.defaultFloor.toFixed(1)} per m3: ISO 14644-1 Annex A.4.4, ${a.counter_count} particles ` +
        `in one sample of a counter drawing ${litres} L/min for ${a.counter_sample_time} s`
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
    setText(
      "provenance",
      `Records: ${R.nSpots} release spots and ${R.nPoints} sensor points from the batch at commit ` +
        `${a.commit} (records sha256 ${R.meta.source.sha256.slice(0, 12)}, batch configuration ` +
        `${a.batch_sha256.slice(0, 12)}). Candidates kept: ${R.meta.thinning.candidates_kept} of ` +
        `${R.meta.thinning.candidates}.`
    );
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
      setText("status", "The data file data/records.js is missing: run scripts/page_data.py.");
      return;
    }
    setText("status", "Reading the records...");
    page.R = await D.loadRecords(globalThis.DECISION_DATA);
    page.state = defaultState();
    assumptions();
    scaleBar("scale-placement", DETECT_SCALE, "scale-placement-label", "Detection time, s after the release (hollow: not detected)");
    scaleBar("scale-clean", cleanScaleTop(), "scale-clean-label", "Clean time, s after the release (crossed: not shown clean within the run)");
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
