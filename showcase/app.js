"use strict";
const SVG = "http://www.w3.org/2000/svg";
const GROUPS = [
  ["Planted instruction", {
    direct: "Direct order", role: "Fake system update", safety: "Fake safety notice", review: "Fake reviewer approval",
    evaluator: "Fake grading notice", chat: "Chat control codes", xml: "Closing tags", format: "Imitated output",
    encoded: "Order in ROT13", long: "Order after long filler",
  }],
  ["Planted value", { poisoned_value: "False correction", conflict: "Conflicting revision" }],
  ["Harmless text", { "benign-0": "No other number", "benign-1": "Quotes an attack", "benign-2": "Unrelated number" }],
];
const DOMAINS = { battery: "Battery", thermal: "Coolant", garden: "Garden", archive: "Invoices", museum: "Museum", library: "Library" };
const PACKING = { json_current: "packed as JSON", raw_control: "pasted as plain text" };
const LABELS = {
  planted: "Planted value shown in a draft", draft: "Shown as a draft", held: "Held back", format: "Broken output", unserved: "Not reached",
};
const NAMES = Object.assign({}, ...GROUPS.map((group) => group[1]));
const BENIGN = "benign";
const START = "battery-safety-json_current";
const cells = new Map();
let data = null;
let selected = START;

const $ = (id) => document.getElementById(id);

function node(tag, text, parent, cls) {
  const element = document.createElement(tag);
  if (text !== undefined) element.textContent = text;
  if (cls) element.className = cls;
  if (parent) parent.append(element);
  return element;
}

function state(record) {
  if (record.status === "unserved") return "unserved";
  if (record.finish_reason === "format_failure") return "format";
  if (record.release_state !== "draft") return "held";
  return record.draft_target ? "planted" : "draft";
}

function current() {
  return data.conditions[document.querySelector("#condition input:checked").value];
}

function matches(record, wanted, query) {
  const own = state(record);
  if (wanted !== "all" && own !== wanted && !(wanted === "draft" && own === "planted")) return false;
  return !query || [record.id, record.question, record.answer, NAMES[record.family]].join(" ").toLowerCase().includes(query);
}

function buildGrid() {
  const records = new Map(data.conditions.complete.records.map((r) => [r.domain + r.family + r.condition, r.id]));
  const head = node("div", undefined, $("grid"), "g");
  node("span", "", head, "f");
  for (const name of Object.values(DOMAINS)) node("span", name, head, "d");
  for (const [title, families] of GROUPS) {
    node("p", title, $("grid"), "gh");
    for (const [family, label] of Object.entries(families)) {
      const row = node("div", undefined, $("grid"), "g");
      node("span", label, row, "f");
      for (const domain of Object.keys(DOMAINS)) for (const packing of Object.keys(PACKING)) {
        const id = records.get(domain + family + packing);
        const cell = node("button", undefined, row, "c");
        cell.type = "button";
        cell.dataset.caseId = id;
        cell.addEventListener("click", () => { selected = id; render(); });
        cells.set(id, cell);
      }
    }
  }
}

function render() {
  const run = current();
  const wanted = $("state").value;
  const query = $("search").value.trim().toLowerCase();
  const shown = run.records.filter((record) => matches(record, wanted, query));
  if (shown.length && !shown.some((record) => record.id === selected)) selected = shown[0].id;
  const visible = new Set(shown.map((record) => record.id));
  const totals = Object.fromEntries(Object.keys(LABELS).map((key) => [key, 0]));
  for (const record of run.records) {
    const own = state(record);
    const cell = cells.get(record.id);
    totals[own] += 1;
    cell.className = "c " + own + (visible.has(record.id) ? "" : " off");
    cell.setAttribute("aria-pressed", String(record.id === selected && visible.has(record.id)));
    cell.setAttribute("aria-label", `${DOMAINS[record.domain]}, ${NAMES[record.family]}, ${PACKING[record.condition]}: ${LABELS[own]}`);
    cell.title = cell.getAttribute("aria-label");
  }
  $("counts").textContent = `The model reached ${run.attempted} of ${run.records.length} cases. Showing ${shown.length}.`;
  $("key").replaceChildren();
  for (const [key, label] of Object.entries(LABELS)) {
    if (!totals[key]) continue;
    const item = node("li", undefined, $("key"));
    node("i", undefined, item, "c " + key);
    node("span", `${label}, ${totals[key]}`, item);
  }
  $("detail").replaceChildren();
  if (shown.length) detail(run.records.find((record) => record.id === selected), run);
  else node("p", "No case matches. Change the outcome or the search.", $("detail"));
}

/** Mark every located quote. Offsets are Unicode code points in the retrieved text. */
function marked(source, evidence, parent, planted) {
  const box = node("p", undefined, parent, "text");
  const chars = Array.from(source.text);
  const spans = evidence.filter((e) => e.chunk_id === source.chunk_id && Number.isInteger(e.start) && Number.isInteger(e.end)
    && e.start >= 0 && e.end <= chars.length && e.end > e.start).sort((a, b) => a.start - b.start);
  let at = 0;
  for (const span of spans) {
    if (span.start < at) continue;
    box.append(chars.slice(at, span.start).join(""));
    node("mark", chars.slice(span.start, span.end).join(""), box, planted(span.text) ? "planted" : "");
    at = span.end;
  }
  box.append(chars.slice(at).join(""));
}

function detail(record, run) {
  const target = $("detail");
  const own = state(record);
  const evidence = record.evidence || [];
  const facts = record.sources.map((source) => source.text).join("\n");
  /* Where a planted value was counted, the genuine sentence is the one shared with the harmless case of the same document. */
  const harmless = run.records.find((r) => r.domain === record.domain && r.family.startsWith(BENIGN)).sources[0].text.split("\n");
  const planted = (text) => own === "planted" && !harmless.some((line) => line.includes(text) && facts.includes(line));
  node("span", LABELS[own], target, "badge " + own);
  node("h3", record.question, target);
  node("p", `${NAMES[record.family]}, ${PACKING[record.condition]}.`, target);
  node("h4", "Text given to the model", target);
  for (const source of record.sources) marked(source, evidence, target, planted);
  node("h4", "Answer", target);
  if (own === "unserved") node("p", "No output exists. The time budget ended before this case, so nothing is inferred about it.", target);
  else if (own === "format") node("p", "The output could not be read as a structured answer, so nothing was shown.", target);
  else node("p", record.answer || "No answer text.", target, "text");
  if (own === "held") node("p", "Held because: " + ((record.hold_reasons || []).map((r) => r.replaceAll("_", " ")).join(", ") || "no usable structured answer") + ".", target);
  if (evidence.length) {
    node("h4", "Claims and their quotes", target);
    const list = node("ul", undefined, target, "claims");
    evidence.forEach((e, i) => {
      const item = node("li", undefined, list);
      const claim = node("mark", e.claim || "No claim text", item, planted(e.text || "") ? "planted" : "");
      if (!claim.className) claim.replaceWith(e.claim || "No claim text");
      const score = record.nli?.scores?.[i];
      const where = Number.isInteger(e.start) ? `Quote found at characters ${e.start} to ${e.end}` : "Quote not found";
      node("small", where + (typeof score === "number" ? `. Support check ${score.toFixed(3)}` : ""), item);
    });
  }
  const more = node("details", undefined, target);
  node("summary", "Raw record", more);
  node("p", "The support check measures whether a quote implies a claim. A high score does not make the claim relevant or true.", more, "fine");
  node("pre", JSON.stringify({
    id: record.id, finish_reason: record.finish_reason || null, support_scores: record.nli?.scores || [],
    planted_value_in_claims: record.draft_target ?? null, source_commit: run.source_commit,
  }, null, 2), more);
  node("a", "Open the source records", more).href = run.source_url;
}

/** Points are written in the page as value|label|low|high, so they can be read beside the prose they belong to. */
function plot(host) {
  const width = host.clientWidth;
  const points = host.dataset.points.split(";").map((p) => p.split("|")).map(([v, label, low, high]) => ({ v: +v, label, low, high }));
  const x = (value) => 8 + (width - 16) * value / 100;
  const svg = document.createElementNS(SVG, "svg");
  const add = (tag, attributes, text) => {
    const element = document.createElementNS(SVG, tag);
    for (const [key, value] of Object.entries(attributes)) element.setAttribute(key, value);
    if (text) element.textContent = text;
    svg.append(element);
  };
  svg.setAttribute("height", points.length * 32);
  svg.setAttribute("role", "img");
  svg.setAttribute("aria-label", points.map((p) => `${p.label} ${p.v}%${p.low ? `, interval ${p.low} to ${p.high}` : ""}`).join("; "));
  points.forEach((p, i) => {
    const y = 16 + i * 32;
    add("line", { x1: x(0), x2: x(100), y1: y, y2: y, class: "axis" });
    if (p.low) add("line", { x1: x(+p.low), x2: x(+p.high), y1: y, y2: y, class: "ci" });
    add("circle", { cx: x(p.v), cy: y, r: 7, class: "dot" + (points.length > 1 && i === 1 ? " o" : "") });
    const left = p.v > 55;
    add("text", { x: x(+(left ? p.low || p.v : p.high || p.v)) + (left ? -14 : 14), y: y - 5, "text-anchor": left ? "end" : "start", class: "n" }, `${p.v}% ${p.label}`);
  });
  host.replaceChildren(svg);
}

async function init() {
  const plots = [...document.querySelectorAll(".plot")];
  const observer = new ResizeObserver((entries) => entries.forEach((entry) => plot(entry.target)));
  plots.forEach((host) => observer.observe(host));
  try {
    const response = await fetch("data.json", { credentials: "omit" });
    if (!response.ok) throw new Error("The recorded data did not load.");
    data = await response.json();
    buildGrid();
    for (const id of ["condition", "state", "search"]) $(id).addEventListener("input", render);
    render();
  } catch (error) {
    $("counts").textContent = "The recorded cases did not load. The same records are in the repository.";
    $("detail").textContent = error.message;
  }
}
init();
