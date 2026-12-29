// The decision page run unchanged in a stand-in for the browser's document (prompt 113b).
//
//   node tests/js/page.mjs PAGE_DIR DATA_JS STEPS_JSON
//
// PAGE_DIR holds the page as it ships (index.html, style.css and the scripts
// index.html names); DATA_JS is the page data written by scripts/page_data.py,
// read where index.html names data/records.js. The document is built from
// index.html's own elements, ids and initial attributes, and the page's
// scripts run in it in index.html's order, as classic scripts in the global
// scope, the way a browser runs them. STEPS_JSON lists what a reader does:
//
//   {"do": "set", "id"|"selector": ..., "value": "text"}   type into a box (input, then change)
//   {"do": "check", "id"|"selector": ..., "value": bool}   tick or untick (a click when it differs)
//   {"do": "click", "id"|"selector": ...}                  click a button, a radio or a box
//   {"do": "point", "map": id, "point": p}                 click where the map draws point p
//                                                          ("touch": true for a fingertip)
//   {"do": "spot", "map": id, "spot": s}                   click where the map draws spot s's centre
//   {"do": "resize"}                                       the window resized
//   {"do": "scheme", "value": "light"|"dark"}              the reader's setting changed
//   {"do": "answer", "state": {...}}                       Decision.answer on the page's state with
//                                                          these values replaced, its sentences kept
//   {"do": "snapshot", "name": ...}                        record what the page shows
//
// After each step every timer and frame the page asked for runs before the
// next. A snapshot holds every element's text by id, every input's value,
// checked and disabled flags, whether each element with an id is hidden
// (itself or an ancestor, a closed <details> included), the ids in the
// document's order, every text a visitor reads with nothing opened (the
// elements' own, their labels for a screen reader, the title and the words
// drawn on the maps), the links' addresses, the labels' text and, for each
// canvas, what was drawn on it since it was last cleared, counted by kind and
// colour, and the region boxes and weights in the page's state, which no
// element shows.
//
// The stand-in fails closed. An id that neither index.html nor the page's own
// innerHTML provides is not found (getElementById returns null). An error
// thrown by a script, a listener, a timer or a promise is recorded and
// printed; a selector, a tag or a style rule it does not model is an error.
// It prints one line of JSON: {snapshots, answers, errors}.

import fs from "node:fs";
import path from "node:path";
import vm from "node:vm";

const [pageDir, dataPath, stepsPath] = process.argv.slice(2);
const errors = [];
const record = (where, error) => errors.push(`${where}: ${error && error.stack ? error.stack.split("\n").slice(0, 3).join(" | ") : String(error)}`);
process.on("unhandledRejection", (error) => record("unhandled rejection", error));

// ---------------------------------------------------------------------------
// HTML
// ---------------------------------------------------------------------------

const VOID = new Set(["area", "base", "br", "col", "embed", "hr", "img", "input", "link", "meta", "source", "track", "wbr"]);
const ENTITIES = { amp: "&", lt: "<", gt: ">", quot: '"', apos: "'", nbsp: " " };

function decode(text) {
  return text.replace(/&(#\d+|#x[0-9a-fA-F]+|[a-zA-Z]+);/g, (whole, name) => {
    if (name[0] === "#") return String.fromCodePoint(name[1] === "x" ? parseInt(name.slice(2), 16) : parseInt(name.slice(1), 10));
    if (!(name in ENTITIES)) throw new Error(`unknown entity ${whole}`);
    return ENTITIES[name];
  });
}

const TOKEN = /<!--[\s\S]*?-->|<!DOCTYPE[^>]*>|<\/([a-zA-Z][a-zA-Z0-9-]*)\s*>|<([a-zA-Z][a-zA-Z0-9-]*)((?:\s+[^\s=>/]+(?:\s*=\s*(?:"[^"]*"|'[^']*'|[^\s>"']+))?)*)\s*(\/?)>|[^<]+/gi;
const ATTRIBUTE = /([^\s=>/]+)(?:\s*=\s*(?:"([^"]*)"|'([^']*)'|([^\s>"']+)))?/g;

/** Parse HTML into `parent`'s children. Every end tag must close the element open. */
function parseInto(parent, html) {
  const open = [parent];
  let consumed = 0;
  for (const match of html.matchAll(TOKEN)) {
    if (match.index !== consumed) throw new Error(`HTML not understood near: ${html.slice(consumed, consumed + 40)}`);
    consumed = match.index + match[0].length;
    const [whole, closing, tag, attrs] = match;
    const top = open[open.length - 1];
    if (whole.startsWith("<!")) continue;
    if (closing) {
      if (top === parent || top.localName !== closing.toLowerCase()) {
        throw new Error(`</${closing}> closes <${top.localName}>`);
      }
      open.pop();
    } else if (tag) {
      const element = new Element(tag.toLowerCase());
      for (const a of (attrs || "").matchAll(ATTRIBUTE)) {
        element.attrs.set(a[1].toLowerCase(), decode(a[2] ?? a[3] ?? a[4] ?? ""));
      }
      element._initialise();
      top.appendChild(element);
      if (!VOID.has(element.localName) && !match[4]) open.push(element);
    } else {
      top.appendChild(new Text(decode(whole)));
    }
  }
  if (consumed !== html.length) throw new Error("HTML not understood at its end");
  if (open.length !== 1) throw new Error(`<${open[open.length - 1].localName}> never closed`);
}

// ---------------------------------------------------------------------------
// Selectors: compound selectors only (tag, #id, .class, [name], [name=value])
// ---------------------------------------------------------------------------

const SIMPLE = /^([a-zA-Z][a-zA-Z0-9-]*|\*)?((?:#[\w-]+|\.[\w-]+|\[[\w-]+(?:=(?:"[^"]*"|'[^']*'|[^\]]+))?\])*)$/;

function compile(selector) {
  const text = selector.trim();
  const groups = text.split(",").map((s) => s.trim());
  const tests = groups.map((group) => {
    const match = SIMPLE.exec(group);
    if (!match) throw new Error(`selector not modelled: ${selector}`);
    const tag = match[1] && match[1] !== "*" ? match[1].toLowerCase() : null;
    const parts = [...match[2].matchAll(/#([\w-]+)|\.([\w-]+)|\[([\w-]+)(?:=(?:"([^"]*)"|'([^']*)'|([^\]]+)))?\]/g)];
    return (element) => {
      if (tag && element.localName !== tag) return false;
      for (const p of parts) {
        if (p[1] !== undefined && element.id !== p[1]) return false;
        if (p[2] !== undefined && !element.className.split(/\s+/).includes(p[2])) return false;
        if (p[3] !== undefined) {
          const value = p[4] ?? p[5] ?? p[6];
          if (!element.attrs.has(p[3].toLowerCase())) return false;
          if (value !== undefined && element.attrs.get(p[3].toLowerCase()) !== value) return false;
        }
      }
      return true;
    };
  });
  return (element) => tests.some((t) => t(element));
}

// ---------------------------------------------------------------------------
// Nodes
// ---------------------------------------------------------------------------

class Text {
  constructor(text) {
    this.data = text;
    this.parentNode = null;
  }
  get textContent() {
    return this.data;
  }
}

class Target {
  constructor() {
    this.listeners = new Map();
  }
  addEventListener(type, listener) {
    if (!this.listeners.has(type)) this.listeners.set(type, []);
    this.listeners.get(type).push(listener);
  }
  removeEventListener(type, listener) {
    const list = this.listeners.get(type) || [];
    const n = list.indexOf(listener);
    if (n >= 0) list.splice(n, 1);
  }
  _fire(event) {
    event.currentTarget = this;
    for (const listener of [...(this.listeners.get(event.type) || [])]) {
      // As a browser does: an error in one listener is reported, the rest still run.
      try {
        listener.call(this, event);
      } catch (error) {
        record(`listener for ${event.type} on ${this.id || this.localName || "window"}`, error);
      }
    }
  }
}

function makeEvent(type, extra = {}) {
  return { type, target: null, currentTarget: null, defaultPrevented: false, preventDefault() {}, stopPropagation() {}, ...extra };
}

/** The 2D context of a canvas: records what is drawn, by kind and colour. */
class Context2D {
  constructor() {
    this.clear();
  }
  clear() {
    this.ops = [];
    this.words = [];
    this.state = { fillStyle: "#000000", strokeStyle: "#000000", lineWidth: 1, font: "10px sans-serif", textAlign: "start" };
    this.stack = [];
    this.path = { arcs: 0, lines: 0, closed: false };
  }
  get fillStyle() { return this.state.fillStyle; }
  set fillStyle(v) { this.state.fillStyle = String(v); }
  get strokeStyle() { return this.state.strokeStyle; }
  set strokeStyle(v) { this.state.strokeStyle = String(v); }
  get lineWidth() { return this.state.lineWidth; }
  set lineWidth(v) { this.state.lineWidth = v; }
  get font() { return this.state.font; }
  set font(v) { this.state.font = v; }
  get textAlign() { return this.state.textAlign; }
  set textAlign(v) { this.state.textAlign = v; }
  save() { this.stack.push({ ...this.state }); }
  restore() { if (this.stack.length) this.state = this.stack.pop(); }
  setTransform() {}
  translate() {}
  rotate() {}
  scale() {}
  setLineDash() {}
  clearRect() {
    // The page clears only whole canvases: what was drawn before is gone.
    this.ops = [];
    this.words = [];
  }
  fillRect() { this.ops.push(`rect-fill:${this.state.fillStyle}`); }
  strokeRect() { this.ops.push(`rect-stroke:${this.state.strokeStyle}`); }
  beginPath() { this.path = { arcs: 0, lines: 0, closed: false }; }
  moveTo() {}
  lineTo() { this.path.lines++; }
  arc() { this.path.arcs++; }
  closePath() { this.path.closed = true; }
  fill() { this.ops.push(`${this.path.arcs ? "arc" : "poly"}-fill:${this.state.fillStyle}`); }
  stroke() {
    const kind = this.path.arcs ? "arc" : this.path.closed ? "poly" : "line";
    this.ops.push(`${kind}-stroke:${this.state.strokeStyle}`);
  }
  fillText(text) {
    this.ops.push("text");
    this.words.push(String(text));
  }
  measureText(text) { return { width: 6 * String(text).length }; }
}

class Element extends Target {
  constructor(tag) {
    super();
    this.localName = tag;
    this.tagName = tag.toUpperCase();
    this.attrs = new Map();
    this.childNodes = [];
    this.parentNode = null;
    this.style = {};
    this._value = "";
    this._checked = false;
    this._context = null;
    this._canvasWidth = 300;
  }
  /** The form state an element starts with, from its attributes. */
  _initialise() {
    this._value = this.attrs.get("value") ?? "";
    this._checked = this.attrs.has("checked");
  }
  get id() { return this.attrs.get("id") ?? ""; }
  set id(v) { this.attrs.set("id", String(v)); }
  get className() { return this.attrs.get("class") ?? ""; }
  set className(v) { this.attrs.set("class", String(v)); }
  get type() { return (this.attrs.get("type") ?? (this.localName === "input" ? "text" : "")).toLowerCase(); }
  get name() { return this.attrs.get("name") ?? ""; }
  getAttribute(n) { return this.attrs.has(n) ? this.attrs.get(n) : null; }
  setAttribute(n, v) { this.attrs.set(n.toLowerCase(), String(v)); }
  removeAttribute(n) { this.attrs.delete(n.toLowerCase()); }
  hasAttribute(n) { return this.attrs.has(n.toLowerCase()); }
  get hidden() { return this.attrs.has("hidden"); }
  set hidden(v) { if (v) this.attrs.set("hidden", ""); else this.attrs.delete("hidden"); }
  get disabled() { return this.attrs.has("disabled"); }
  set disabled(v) { if (v) this.attrs.set("disabled", ""); else this.attrs.delete("disabled"); }
  get checked() { return this._checked; }
  set checked(v) {
    this._checked = Boolean(v);
    if (this._checked && this.type === "radio" && this.name) {
      for (const other of document.querySelectorAll(`input[name="${this.name}"]`)) {
        if (other !== this) other._checked = false;
      }
    }
  }
  get value() { return this._value; }
  set value(v) {
    let text = String(v);
    // A browser's sanitisation: a number box holds a valid number or nothing;
    // a range holds a number within its bounds.
    if (this.type === "number" && !/^-?(\d+(\.\d+)?|\.\d+)([eE][-+]?\d+)?$/.test(text)) text = "";
    if (this.type === "range") {
      const min = Number(this.attrs.get("min") ?? 0);
      const max = Number(this.attrs.get("max") ?? 100);
      const n = Number(text);
      text = String(Math.min(max, Math.max(min, Number.isFinite(n) ? n : (min + max) / 2)));
    }
    this._value = text;
  }
  get dataset() {
    // data-* attributes, read and written by their camel-case names.
    const attrs = this.attrs;
    const attribute = (key) => `data-${String(key).replace(/[A-Z]/g, (c) => `-${c.toLowerCase()}`)}`;
    return new Proxy(
      {},
      {
        get: (_, key) => attrs.get(attribute(key)),
        set: (_, key, value) => {
          attrs.set(attribute(key), String(value));
          return true;
        },
      }
    );
  }
  get children() { return this.childNodes.filter((n) => n instanceof Element); }
  get textContent() { return this.childNodes.map((n) => n.textContent).join(""); }
  set textContent(v) {
    for (const n of this.childNodes) n.parentNode = null;
    this.childNodes = [];
    const text = String(v ?? "");
    if (text) this.appendChild(new Text(text));
  }
  set innerHTML(html) {
    this.textContent = "";
    parseInto(this, String(html));
  }
  appendChild(child) {
    if (child.parentNode) {
      const siblings = child.parentNode.childNodes;
      siblings.splice(siblings.indexOf(child), 1);
    }
    child.parentNode = this;
    this.childNodes.push(child);
    return child;
  }
  *_walk() {
    for (const n of this.childNodes) {
      if (n instanceof Element) {
        yield n;
        yield* n._walk();
      }
    }
  }
  querySelectorAll(selector) {
    const test = compile(selector);
    return [...this._walk()].filter(test);
  }
  querySelector(selector) {
    return this.querySelectorAll(selector)[0] ?? null;
  }
  dispatchEvent(event) {
    event.target = this;
    // Bubbles to the document and the window, as click, input and change do.
    for (let node = this; node; node = node.parentNode) if (node._fire) node._fire(event);
    window._fire(event);
    return true;
  }
  click() {
    if (this.disabled) return;
    const box = this.localName === "input" && (this.type === "checkbox" || this.type === "radio");
    if (box) {
      const before = this.checked;
      if (this.type === "checkbox") this.checked = !before;
      else this.checked = true;
      this.dispatchEvent(makeEvent("click"));
      if (this.checked !== before) {
        this.dispatchEvent(makeEvent("input"));
        this.dispatchEvent(makeEvent("change"));
      }
    } else {
      this.dispatchEvent(makeEvent("click"));
    }
  }
  // Canvas
  get width() { return this._canvasWidth; }
  set width(v) {
    // Setting a canvas's width clears it, as a browser does.
    this._canvasWidth = Number(v);
    if (this._context) this._context.clear();
  }
  get height() { return this._canvasHeight ?? 150; }
  set height(v) {
    this._canvasHeight = Number(v);
    if (this._context) this._context.clear();
  }
  get clientWidth() { return this.localName === "canvas" ? 960 : 0; }
  getBoundingClientRect() { return { left: 0, top: 0, width: this.clientWidth, height: 0 }; }
  getContext(kind) {
    if (this.localName !== "canvas" || kind !== "2d") throw new Error(`getContext(${kind}) on <${this.localName}>`);
    if (!this._context) this._context = new Context2D();
    return this._context;
  }
}

class Document extends Element {
  constructor() {
    super("#document");
    this.readyState = "loading";
  }
  get documentElement() { return this.children[0]; }
  get body() { return this.querySelector("body"); }
  getElementById(id) {
    for (const element of this._walk()) if (element.id === id) return element;
    return null;
  }
  createElement(tag) {
    const element = new Element(String(tag).toLowerCase());
    return element;
  }
}

class Window extends Target {
  constructor() {
    super();
    this.devicePixelRatio = 1;
  }
  matchMedia(query) {
    if (query !== DARK) throw new Error(`media query not modelled: ${query}`);
    return scheme;
  }
}

/** The reader's setting, as the page's one media query sees it. */
const DARK = "(prefers-color-scheme: dark)";
class Scheme extends Target {
  constructor() {
    super();
    this.matches = false;
  }
}
const scheme = new Scheme();

/** The custom properties of each `:root` rule: the light ones, and the dark setting's over them. */
function rootProperties(css) {
  const bare = css.replace(/\/\*[\s\S]*?\*\//g, "");
  const properties = { light: new Map(), dark: new Map() };
  const dark = bare.indexOf(`@media ${DARK}`);
  for (const rule of bare.matchAll(/:root\s*\{([^}]*)\}/g)) {
    const into = dark >= 0 && rule.index > dark ? properties.dark : properties.light;
    for (const p of rule[1].matchAll(/(--[\w-]+)\s*:\s*([^;]+);/g)) into.set(p[1], p[2].trim());
  }
  return properties;
}

// ---------------------------------------------------------------------------
// The page
// ---------------------------------------------------------------------------

const document = new Document();
const window = new Window();
parseInto(document, fs.readFileSync(path.join(pageDir, "index.html"), "utf8"));

const rootStyle = { light: new Map(), dark: new Map() };
// A style rule that hides would hide what the snapshot reports as shown.
for (const link of document.querySelectorAll("link")) {
  if (link.getAttribute("rel") !== "stylesheet") continue;
  const css = fs.readFileSync(path.join(pageDir, link.getAttribute("href")), "utf8");
  if (/display\s*:\s*none|visibility\s*:\s*hidden|opacity\s*:\s*0(?![.\d])/i.test(css)) {
    record("stylesheet", new Error("a rule hides elements, which the stand-in does not model"));
  }
  const found = rootProperties(css);
  for (const key of ["light", "dark"]) for (const [name, value] of found[key]) rootStyle[key].set(name, value);
}

let frames = [];
Object.assign(globalThis, {
  document,
  window,
  location: { hash: "", href: "file:///index.html" },
  getComputedStyle: (element) => {
    if (element !== document.documentElement) throw new Error("only the root's style is modelled");
    return {
      getPropertyValue: (name) => {
        const value = (scheme.matches ? rootStyle.dark.get(name) : undefined) ?? rootStyle.light.get(name);
        if (value === undefined) throw new Error(`the style sheet sets no ${name}`);
        return value;
      },
    };
  },
  requestAnimationFrame: (callback) => {
    frames.push(callback);
    return frames.length;
  },
});
Object.defineProperty(globalThis, "navigator", { value: { userAgent: "tests/js/page.mjs" }, configurable: true });

for (const script of document.querySelectorAll("script")) {
  const src = script.getAttribute("src");
  if (!src) throw new Error("an inline script is not modelled");
  const file = src === "data/records.js" ? dataPath : path.join(pageDir, src);
  try {
    vm.runInThisContext(fs.readFileSync(file, "utf8"), { filename: file });
  } catch (error) {
    record(`script ${src}`, error);
  }
}
document.readyState = "interactive";
document._fire(makeEvent("DOMContentLoaded"));

/** Let the page's promises, timers and frames run until nothing is left to do. */
async function settle() {
  for (let round = 0; round < 50; round++) {
    await new Promise((resolve) => setTimeout(resolve, 0));
    const due = frames;
    frames = [];
    for (const callback of due) {
      try {
        callback(performance.now());
      } catch (error) {
        record("frame", error);
      }
    }
    if (!frames.length && !due.length) return;
  }
  record("settle", new Error("the page kept asking for frames"));
}

const started = performance.now();
while (document.body.dataset.ready !== "true") {
  await settle();
  if (errors.length || performance.now() - started > 120000) break;
  await new Promise((resolve) => setTimeout(resolve, 5));
}
if (document.body.dataset.ready !== "true") record("load", new Error("the page never said it was ready"));

function find(step) {
  const element = step.id !== undefined ? document.getElementById(step.id) : document.querySelector(step.selector);
  if (!element) throw new Error(`no element ${step.id !== undefined ? "#" + step.id : step.selector}`);
  return element;
}

function hiddenFlag(element) {
  let below = null;
  for (let node = element; node && node !== document; node = node.parentNode) {
    if (node.hidden) return true;
    // A closed <details> shows its <summary> alone.
    if (node.localName === "details" && !node.hasAttribute("open") && below && below.localName !== "summary") return true;
    below = node;
  }
  return false;
}

/** Every text a visitor reads with nothing opened: one entry an element, its own text alone. */
function readable() {
  const texts = [];
  for (const element of document._walk()) {
    if (["script", "style"].includes(element.localName) || hiddenFlag(element)) continue;
    const own = element.childNodes.filter((n) => n instanceof Text).map((n) => n.data.trim()).filter(Boolean);
    if (own.length) texts.push(own.join(" "));
    for (const name of ["aria-label", "title", "placeholder", "alt"]) {
      if (element.hasAttribute(name)) texts.push(element.getAttribute(name));
    }
    if (element._context) texts.push(...element._context.words);
  }
  return texts;
}

function snapshot(name) {
  const texts = {};
  const hidden = {};
  const maps = {};
  for (const element of document._walk()) {
    if (!element.id) continue;
    texts[element.id] = element.textContent;
    hidden[element.id] = hiddenFlag(element);
    if (element.localName === "canvas") {
      const counts = {};
      for (const op of element._context ? element._context.ops : []) counts[op] = (counts[op] || 0) + 1;
      maps[element.id] = counts;
    }
  }
  const inputs = {};
  for (const input of document.querySelectorAll("input")) {
    const key = input.id || `${input.className}[${input.getAttribute("data-point")}]`;
    inputs[key] = { type: input.type, value: input.value, checked: input.checked, disabled: input.disabled, hidden: hiddenFlag(input) };
  }
  const labels = {};
  for (const label of document.querySelectorAll("label")) {
    if (label.getAttribute("for")) labels[label.getAttribute("for")] = label.textContent;
  }
  const rows = {};
  for (const body of document.querySelectorAll("tbody")) {
    if (body.id) rows[body.id] = body.children.map((row) => row.children.map((cell) => cell.textContent));
  }
  // The region boxes and weights the page hands to its answers (prompt 113c):
  // no element shows a box, so the state is read where the answers read it.
  const state = globalThis.decisionPage && globalThis.decisionPage.page.state;
  const regions = state ? state.regions : null;
  const order = [...document._walk()].filter((element) => element.id).map((element) => element.id);
  const links = {};
  for (const link of document.querySelectorAll("a")) links[link.textContent] = link.getAttribute("href");
  return { name, texts, hidden, order, readable: readable(), links, maps, inputs, labels, rows, regions, errors: errors.slice() };
}

const steps = JSON.parse(fs.readFileSync(stepsPath, "utf8"));
const snapshots = [];
const answers = [];
for (const step of steps) {
  if (errors.length) break;
  try {
    switch (step.do) {
      case "set": {
        const element = find(step);
        element.value = step.value;
        element.dispatchEvent(makeEvent("input"));
        element.dispatchEvent(makeEvent("change"));
        break;
      }
      case "check": {
        const element = find(step);
        if (element.checked !== Boolean(step.value)) element.click();
        break;
      }
      case "click":
        find(step).click();
        break;
      case "point":
      case "spot": {
        const canvas = find({ id: step.map });
        const view = canvas._view;
        if (!view) throw new Error(`${step.map} was never drawn`);
        const R = globalThis.decisionPage.page.R;
        const centre = step.do === "point" ? R.pointCentre : R.spotCentre;
        const n = step.do === "point" ? step.point : step.spot;
        canvas.dispatchEvent(makeEvent("click", { clientX: view.x(centre[2 * n]), clientY: view.y(centre[2 * n + 1]), pointerType: step.touch ? "touch" : "mouse" }));
        break;
      }
      case "resize":
        window._fire(makeEvent("resize"));
        break;
      case "scheme":
        scheme.matches = step.value === "dark";
        scheme._fire(makeEvent("change"));
        break;
      case "answer": {
        const page = globalThis.decisionPage.page;
        const state = { ...page.state, ...step.state };
        if (step.state.detections) state.detections = new Map(step.state.detections);
        answers.push(globalThis.Decision.answer(page.R, state).sentences);
        break;
      }
      case "snapshot":
        break;
      default:
        throw new Error(`unknown step ${step.do}`);
    }
  } catch (error) {
    record(`step ${JSON.stringify(step)}`, error);
  }
  await settle();
  if (step.do === "snapshot") snapshots.push(snapshot(step.name));
}
console.log(JSON.stringify({ snapshots, answers, errors }));
// exitCode, not exit(): a pipe write is asynchronous on Linux, and exit() drops what is still queued.
process.exitCode = 0;
