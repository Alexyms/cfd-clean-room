/*
 * The decision page: its controls, its maps and its sentences (prompts 113, 114).
 *
 * Every number the page shows comes from decision.js, which holds all the
 * arithmetic; this file only reads the controls, calls `Decision.answer`
 * and draws. Nothing is fetched: each room's data is data/room_<name>.js,
 * included by the page as a script. The reader switches between the rooms;
 * each keeps its own state and boxes, and every answer, map, assumption and
 * default is the room's shown. With two rooms the comparison shows them side
 * by side on measures that mean the same in both (REQ-D08).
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
  // `R` and `state` are the room shown's; each room keeps its own in `rooms`.
  const page = {
    rooms: [],
    current: -1,
    R: null,
    state: null,
    result: null,
    problems: [],
    timings: [],
    comparison: null,
    compareProblems: [],
  };
  // The boxes each room keeps the reader's text in, and the budget's tick.
  const BOXES = ["size", "floor", "tolerance", "count", "budget", "size-low", "size-high"];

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
    const R = page.R;
    const a = R.meta.source.attributes;
    setText(
      "answers-room",
      `Answers for the ${R.room.title}, judged against ISO 14644-1 class ${R.room.iso_class}: ` +
        `${a.class_limit.toLocaleString("en-GB")} particles of ${a.channel_diameter * 1e6} um and ` +
        `larger per m3.`
    );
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
              `tolerance ${page.state.tolerance} s.`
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
    if (!page.R.meta.regions.every((_, n) => $(`weight-${n}`))) return page.state.regions;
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

  /**
   * The layout a room starts with: its configured sensors, or, in a room with
   * none installed, the best layout of the room's placement count at the
   * default floor and one unit, every spot equally likely.
   */
  function defaultSensors() {
    const R = page.R;
    const configured = configuredSensors();
    if (configured.length) return configured;
    return [...D.greedy(R, R.room.placement_count, R.defaultFloor, 1).sensors];
  }

  function wire() {
    // Wired once for every room: each handler reads the room shown's state
    // when it runs, never one captured here.
    // Every box's value goes into the state as it is, a bad one included:
    // the check before the answers decides, never the handler.
    const number = (id, key) =>
      $(id).addEventListener("change", (e) => update(key, { [key]: D.boxNumber(e.target.value) }));
    number("size", "size");
    number("floor", "floor");
    number("tolerance", "tolerance");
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
    $("map-placement").addEventListener("click", (event) => {
      const p = nearestPoint($("map-placement"), event, true);
      if (p < 0) return;
      const st = page.state;
      const sensors = st.sensors.includes(p) ? st.sensors.filter((q) => q !== p) : [...st.sensors, p];
      const detections = new Map([...st.detections].filter(([q]) => sensors.includes(q)));
      update("sensors", { sensors, detections });
    });
    $("use-configured").addEventListener("click", () =>
      update("sensors", { sensors: defaultSensors(), detections: new Map() })
    );
    for (const radio of document.querySelectorAll("input[name=room]")) {
      radio.addEventListener("change", (e) => showRoom(Number(e.target.value), "room"));
    }
    for (const id of ["compare-size", "compare-floor"]) {
      if ($(id)) $(id).addEventListener("change", () => compare());
    }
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

  /** The room shown's assumptions, defaults and region sliders, written afresh. */
  function assumptions() {
    const R = page.R;
    const a = R.meta.source.attributes;
    const room = R.meta.room;
    const litres = (a.counter_flow_rate * 60000).toFixed(1);
    const fixed = [
      [
        "Flow state",
        room.flow,
        `the batch's stored flow, fingerprint ${a.flow_fingerprint.slice(0, 12)}`,
      ],
      [
        "2D slice",
        `a vertical section of the room, ${room.width} m by ${room.height} m, per metre of depth, ` +
          `on ${room.grid[0]} by ${room.grid[1]} cells`,
        room.base,
      ],
      [
        "Cap",
        `each run ends ${a.cap / 60} minutes after its start (${a.cap - a.release_onset} s after ` +
          `the release); a room must stay clean for the ${a.hold} s hold before the run ends, so ` +
          `a run shows a room clean only up to ${a.cap - a.release_onset - a.hold} s after the ` +
          `release, and beyond it the page says "${D.notShownWords(a.cap - a.release_onset - a.hold)}"`,
        `${room.batch} (${room.decided})`,
      ],
      [
        "Sensor candidates",
        `every point the runs read on a wall, the ceiling or furniture, and on a stand from ` +
          `${R.meta.thinning.lowest_stand} m up: the ${R.meta.thinning.low_stands} stand points ` +
          `below ${R.meta.thinning.lowest_stand} m are left out, a counter at floor level being ` +
          `impractical`,
        "configs/decision/page.yaml (Alex, 2026-12-15)",
      ],
      [
        "What is counted",
        `particles of ${a.channel_diameter * 1e6} um and larger, counted cumulatively; the class ` +
          `limit is ${a.class_limit.toLocaleString("en-GB")} per m3 (ISO 14644-1 class ${room.iso_class})`,
        `ISO 14644-1; ${room.base}`,
      ],
    ];
    const body = $("fixed-body");
    body.textContent = "";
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
    setText("range-default", `${R.sizeRange[0]} to ${R.sizeRange[1]} units: the sizes the records cover`);
    const configured = configuredSensors().length;
    const count = room.placement_count;
    setText(
      "count-default",
      configured
        ? `${count}: the room's configured layout has ${configured}`
        : `${count}: the room's placement count; no sensor is installed, so your layout starts ` +
            `as the best ${count}`
    );
    setText(
      "use-configured",
      configured ? `The room's configured ${configured}` : `The best ${count} at the defaults`
    );
    // The sliders: one a region of this room, each set to the room's state.
    const weights = $("weights");
    weights.textContent = "";
    R.meta.regions.forEach((region, n) => {
      const weight = page.state.regions[n][4];
      const row = document.createElement("div");
      row.className = "weight";
      row.innerHTML =
        `<label for="weight-${n}">${region.name}</label>` +
        `<input type="range" id="weight-${n}" min="0" max="10" step="1" value="${weight}">` +
        `<span id="weight-${n}-value">${weight}</span>`;
      weights.appendChild(row);
      $(`weight-${n}`).addEventListener("input", (e) => {
        $(`weight-${n}-value`).textContent = e.target.value;
        update("weights", { regions: regionList() });
      });
    });
    const boxes = page.rooms[page.current].boxes || {
      size: "1",
      floor: R.defaultFloor.toFixed(1),
      tolerance: String(R.tolerance),
      count: String(count),
      budget: "60",
      "size-low": String(R.sizeRange[0]),
      "size-high": String(R.sizeRange[1]),
      "budget-on": false,
    };
    for (const id of BOXES) $(id).value = boxes[id];
    $("budget-on").checked = boxes["budget-on"];
    $("budget").disabled = !boxes["budget-on"];
    $("floor").setAttribute("min", String(R.lowestFloor));
    $("count").setAttribute("max", String(D.countLimit(R)));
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
    const sensors = defaultSensors();
    const spot = D.defaultReleaseSpot(R, sensors, R.defaultFloor, 1, R.sizeRange);
    return {
      sensors,
      count: R.room.placement_count,
      floor: R.defaultFloor,
      size: 1,
      budget: null,
      regions: R.meta.regions.map((region) => [...region.box, region.weight]),
      tolerance: R.tolerance,
      sizeRange: [...R.sizeRange],
      mode: "spot",
      releaseSpot: spot,
      detections: new Map(),
      cleanSpot: spot,
    };
  }

  // ---------------------------------------------------------------------
  // The rooms (prompt 114)
  // ---------------------------------------------------------------------

  /** The switcher: one radio a room, its class beside its name. */
  function roomSwitcher() {
    const holder = $("rooms");
    holder.innerHTML =
      `<legend>Room</legend>` +
      page.rooms
        .map(
          ({ R }, n) =>
            `<label><input type="radio" name="room" id="room-${R.room.name}" value="${n}"> ` +
            `The ${R.room.title} (ISO 14644-1 class ${R.room.iso_class})</label>`
        )
        .join("");
    holder.hidden = page.rooms.length < 2;
  }

  /**
   * Show room n: the room left keeps its state and its boxes' text, and the
   * room shown gets its own back, or its defaults the first time.
   */
  function showRoom(n, control) {
    if (page.current >= 0) {
      const left = page.rooms[page.current];
      left.state = page.state;
      left.boxes = {};
      for (const id of BOXES) left.boxes[id] = $(id).value;
      left.boxes["budget-on"] = $("budget-on").checked;
    }
    page.current = n;
    page.R = page.rooms[n].R;
    page.state = page.rooms[n].state || defaultState();
    for (const radio of document.querySelectorAll("input[name=room]")) {
      radio.checked = Number(radio.value) === n;
    }
    $(`mode-${page.state.mode}`).checked = true;
    assumptions();
    scaleBar("scale-clean", cleanScaleTop(), "scale-clean-label", "Clean time, s after the release (crossed: not shown clean within the run)");
    const done = update(control, {});
    detectionTable();
    return done;
  }

  // ---------------------------------------------------------------------
  // The comparison of two rooms (REQ-D08)
  // ---------------------------------------------------------------------

  const COLOURS = [INK, BLUE];

  /** Recompute and redraw the comparison from its two boxes. */
  function compare() {
    if (page.rooms.length < 2) return;
    const rooms = page.rooms.slice(0, 2).map(({ R }) => R);
    const size = D.boxNumber($("compare-size").value);
    const floor = D.boxNumber($("compare-floor").value);
    page.compareProblems = D.checkComparison(rooms, size, floor);
    page.comparison = null;
    if (!page.compareProblems.length) {
      const { compare_counts: counts, compare_within: within } = rooms[0].meta.page;
      page.comparison = {
        size,
        floor,
        within,
        measures: rooms.map((R) => D.roomMeasures(R, floor, size, counts, within)),
      };
    }
    renderComparison(rooms);
  }

  /** The comparison's half time in words: a duration, or not shown clean and its bound. */
  function halfWords(m) {
    return Number.isFinite(m.median)
      ? D.duration(m.median)
      : D.notShownWords(m.notShownBound);
  }

  function renderComparison(rooms) {
    const status = $("compare-status");
    for (const [n, R] of rooms.entries()) {
      const head = `The ${R.room.title} (ISO 14644-1 class ${R.room.iso_class})`;
      setText(`compare-head-${n}`, head);
      setText(`compare-head-clean-${n}`, head);
    }
    const coverage = $("compare-coverage-body");
    const clean = $("compare-clean-body");
    coverage.textContent = "";
    clean.textContent = "";
    const c = page.comparison;
    if (!c) {
      status.textContent = page.compareProblems.join(" ");
      status.hidden = false;
      setText("compare-words", `No comparison: ${page.compareProblems.join(" ")}`);
      drawComparison(rooms);
      return;
    }
    status.textContent = "";
    status.hidden = true;
    const row = (body, cells) => {
      const tr = document.createElement("tr");
      for (const text of cells) {
        const td = document.createElement("td");
        td.textContent = text;
        tr.appendChild(td);
      }
      body.appendChild(tr);
    };
    const [a, b] = c.measures;
    a.shares.forEach((share, i) => {
      row(coverage, [`${i + 1} sensor${i === 0 ? "" : "s"}`, D.percent(share), D.percent(b.shares[i])]);
    });
    row(clean, ["Never above its class limit", D.percent(a.neverShare), D.percent(b.neverShare)]);
    c.within.forEach((t, i) => {
      row(clean, [`Clean within ${D.duration(t)}`, D.percent(a.within[i]), D.percent(b.within[i])]);
    });
    row(clean, ["Half of the releases clean within", halfWords(a), halfWords(b)]);
    const notShown = (m) =>
      D.percent(m.notShownShare) + (m.notShownShare > 0 ? `, at least ${D.atLeast(m.notShownBound)}` : "");
    row(clean, ["Not shown clean within the run", notShown(a), notShown(b)]);
    const count = Math.min(rooms[0].room.placement_count, a.shares.length);
    const [ta, tb] = rooms.map((R) => R.room.title);
    setText(
      "compare-words",
      `For a release of ${c.size} unit${c.size === 1 ? "" : "s"} at a noise floor of ${c.floor} per m3, the best ${count} ` +
        `sensors detect ${D.percent(a.shares[count - 1])} of likely releases in the ${ta} and ` +
        `${D.percent(b.shares[count - 1])} in the ${tb}; ${D.percent(a.neverShare)} and ` +
        `${D.percent(b.neverShare)} of releases never exceed the room's own class limit, and half ` +
        `leave the room clean within ${halfWords(a)} and ${halfWords(b)}.`
    );
    drawComparison(rooms);
  }

  /** The clean time's distribution: the share of releases clean within each time, a line a room. */
  function drawComparison(rooms) {
    const canvas = $("compare-chart");
    const ratio = window.devicePixelRatio || 1;
    const width = canvas.clientWidth || 960;
    const height = 260;
    const margin = { left: 52, right: 16, top: 14, bottom: 40 };
    canvas.style.height = `${height}px`;
    canvas.width = Math.round(width * ratio);
    canvas.height = Math.round(height * ratio);
    const ctx = canvas.getContext("2d");
    ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
    ctx.clearRect(0, 0, width, height);
    const c = page.comparison;
    if (!c) return;
    // Up to the longer room's confirmed time: past a room's own, its line stops.
    const ends = rooms.map((R) => R.cap - R.onset - R.hold);
    const top = Math.max(...ends);
    const x = (t) => margin.left + (t / top) * (width - margin.left - margin.right);
    const y = (share) => height - margin.bottom - share * (height - margin.top - margin.bottom);
    ctx.strokeStyle = MUTED;
    ctx.lineWidth = 1;
    ctx.strokeRect(x(0), y(1), x(top) - x(0), y(0) - y(1));
    ctx.fillStyle = INK;
    ctx.font = "11px Outfit, system-ui, sans-serif";
    ctx.textAlign = "center";
    const step = [60, 120, 300, 600].find((s) => top / s <= 7) || 600;
    for (let t = 0; t <= top + 1e-9; t += step) ctx.fillText(`${t / 60}`, x(t), y(0) + 16);
    ctx.fillText("minutes after the release", (x(0) + x(top)) / 2, y(0) + 32);
    ctx.textAlign = "right";
    for (const share of [0, 0.5, 1]) ctx.fillText(`${share * 100}%`, x(0) - 6, y(share) + 4);
    c.measures.forEach((m, n) => {
      const times = Array.from(m.clean).filter(Number.isFinite).sort((p, q) => p - q);
      const total = m.clean.length;
      ctx.strokeStyle = COLOURS[n];
      ctx.lineWidth = 2;
      ctx.setLineDash(n === 0 ? [] : [6, 3]);
      ctx.beginPath();
      ctx.moveTo(x(0), y(0));
      let shown = 0;
      for (const t of times) {
        ctx.lineTo(x(t), y(shown / total));
        shown++;
        ctx.lineTo(x(t), y(shown / total));
      }
      ctx.lineTo(x(ends[n]), y(shown / total));
      ctx.stroke();
      ctx.setLineDash([]);
    });
    setText(
      "compare-chart-note",
      `Share of release spots after which the whole room is clean against its own class limit, ` +
        `by the time from the release's start. Solid: the ${rooms[0].room.title}; dashed: the ` +
        `${rooms[1].room.title}. Each line ends where its room's runs stop confirming, ` +
        `${D.atLeast(ends[0])} and ${D.atLeast(ends[1])}.`
    );
  }

  async function start() {
    const list = globalThis.DECISION_ROOMS;
    if (!list || !list.length) {
      setText("status", "No room's data is in data/: run scripts/page_data.py for each room.");
      return;
    }
    setText("status", "Reading the records...");
    for (const data of list) page.rooms.push({ R: await D.loadRecords(data), state: null, boxes: null });
    roomSwitcher();
    scaleBar("scale-placement", DETECT_SCALE, "scale-placement-label", "Detection time, s after the release (hollow: not detected)");
    wire();
    if (page.rooms.length >= 2) {
      $("compare").hidden = false;
      $("compare-size").value = "1";
      $("compare-floor").value = page.rooms[0].R.defaultFloor.toFixed(1);
      compare();
    }
    await showRoom(0, "load");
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
  globalThis.decisionPage = { page, update, defaultState, timeControls, showRoom, compare };

  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", start);
  else start();
})();
