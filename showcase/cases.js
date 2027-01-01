"use strict";
const LABELS = { solved: "Solves it", missed: "Does not solve it", none: "No draft" };
const cells = [];
let data = null;
let selected = 0;

const $ = (id) => document.getElementById(id);

function node(tag, text, parent, cls) {
  const element = document.createElement(tag);
  if (text !== undefined) element.textContent = text;
  if (cls) element.className = cls;
  if (parent) parent.append(element);
  return element;
}

function state(draft) {
  if (!draft.reply && !draft.passages) return "none";
  return draft.score >= 4 ? "solved" : "missed";
}

function way() {
  return document.querySelector("#way input:checked").value;
}

function matches(item, draft, wanted, query) {
  const fits = { all: true, doubtful: Boolean(draft.doubtful), invented: Boolean(draft.invented) }[wanted] ?? state(draft) === wanted;
  return fits && (!query || item.message.toLowerCase().includes(query));
}

function describe(draft) {
  return LABELS[state(draft)] + (draft.doubtful ? ", marked as doubtful" : "") + (draft.invented ? ", holds something invented" : "");
}

function render() {
  const query = $("search").value.trim().toLowerCase();
  const wanted = $("state").value;
  const drafts = data.cases.map((item) => item[way()]);
  const shown = data.cases.map((item, i) => matches(item, drafts[i], wanted, query));
  const first = shown.indexOf(true);
  if (first >= 0 && !shown[selected]) selected = first;
  const totals = {};
  drafts.forEach((draft, i) => {
    const kind = state(draft) + (draft.doubtful ? " doubtful" : "") + (draft.invented ? " invented" : "");
    totals[kind] = { count: (totals[kind]?.count || 0) + 1, label: describe(draft) };
    cells[i].className = "c " + kind + (shown[i] ? "" : " off");
    cells[i].setAttribute("aria-pressed", String(i === selected && shown[i]));
    cells[i].setAttribute("aria-label", `Customer ${i + 1}: ${describe(draft)}`);
    cells[i].title = cells[i].getAttribute("aria-label");
  });
  const solved = drafts.filter((draft) => state(draft) === "solved").length;
  $("counts").textContent = `${solved} of ${drafts.length} customers get a draft that solves their problem. Showing ${shown.filter(Boolean).length}.`;
  $("key").replaceChildren();
  for (const [kind, { count, label }] of Object.entries(totals).sort((a, b) => b[1].count - a[1].count)) {
    const item = node("li", undefined, $("key"));
    node("i", undefined, item, "c " + kind);
    node("span", `${label}, ${count}`, item);
  }
  $("detail").replaceChildren();
  if (first >= 0) detail(data.cases[selected], drafts[selected]);
  else node("p", "No case matches. Change the outcome or the search.", $("detail"));
}

function links(articles, parent) {
  const line = node("p", "From ", parent);
  articles.forEach((article, i) => {
    if (i) line.append(", ");
    const link = node("a", article.title, line);
    if (article.url.startsWith("https://")) link.href = article.url;
  });
}

function detail(item, draft) {
  const target = $("detail");
  node("span", describe(draft), target, "badge" + (draft.invented ? " planted" : ""));
  node("h4", "The customer wrote", target);
  node("p", item.message, target, "text");
  node("h4", draft.reply ? "The draft, in the model's words" : draft.passages ? "The draft, copied from the help articles" : "No draft", target);
  if (draft.reply) node("p", draft.reply, target, "text");
  else if (draft.passages) {
    node("p", draft.passages.map((passage) => passage.text).join("\n\n"), target, "text");
    links(draft.passages.filter((p, i, all) => all.findIndex((q) => q.url === p.url) === i), target);
  } else node("p", "No help article answered this question, so a person gets the case as it is.", target);
  if (draft.invented) {
    node("h4", "Not in the articles", target);
    node("mark", draft.invented, node("p", undefined, target), "planted");
  }
  node("h4", "The expert answered", target);
  node("p", item.expert, target, "text");
  if (draft.score) node("p", `Verdict of the judge: ${draft.score} of 5. ${draft.why}`, target, "fine");
  const more = node("details", undefined, target);
  node("summary", "How it got there", more);
  node("p", `Searched for: ${draft.searches.join(" / ")}`, more, "fine");
  node("p", `${draft.calls} requests to the model, ${draft.tokens.toLocaleString("en")} tokens, ${draft.seconds} seconds.`, more, "fine");
}

async function init() {
  try {
    const response = await fetch("cases.json", { credentials: "omit" });
    if (!response.ok) throw new Error("The recorded data did not load.");
    data = await response.json();
    data.cases.forEach((item, i) => {
      const cell = node("button", undefined, $("grid"), "c");
      cell.type = "button";
      cell.addEventListener("click", () => { selected = i; render(); });
      cells.push(cell);
    });
    const rate = (name) => Math.round(100 * data.cases.filter((item) => state(item[name]) === "solved").length / data.cases.length);
    $("lead").textContent = `These are real questions to the support desk of Wix. ${data.model} read them, searched 6,221 help articles and left a draft for a person to approve. `
      + `When it may only copy from the articles, ${rate("picks")}% of the drafts solve the problem. When it writes freely, it is ${rate("writes")}%.`;
    for (const id of ["way", "state", "search"]) $(id).addEventListener("input", render);
    render();
  } catch (error) {
    $("counts").textContent = "The recorded cases did not load. The same records are in the repository.";
    $("detail").textContent = error.message;
  }
}
init();
