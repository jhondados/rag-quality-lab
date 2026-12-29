// All data is added as text nodes, because questions, documents and model replies are untrusted.

const page = document.getElementById("page");
const role = document.getElementById("role");
const SVG = new Set(["svg", "line", "circle", "path", "text", "rect"]);
let meta;

function h(tag, attributes = {}, ...children) {
  const node = SVG.has(tag) ? document.createElementNS("http://www.w3.org/2000/svg", tag) : document.createElement(tag);
  for (const [name, value] of Object.entries(attributes)) {
    if (name.startsWith("on")) node.addEventListener(name.slice(2), value);
    else if (value !== null && value !== undefined && value !== false) node.setAttribute(name, value === true ? "" : value);
  }
  node.append(...children.flat(9).filter((child) => child !== null && child !== undefined));
  return node;
}

async function api(path, body) {
  const response = await fetch(`api/${path}`, body && {
    method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
  if (response.ok) return response.json();
  const { detail } = await response.json().catch(() => ({}));
  throw new Error(typeof detail === "string" ? detail : "The request failed. Check the question and try again.");
}

const percent = (value) => `${(value * 100).toFixed(0)}%`;
const capital = (text) => text.replace(/^./, (c) => c.toUpperCase());
const range = (r) => `95% interval ${percent(r.interval[0])} to ${percent(r.interval[1])}`;
const table = (head, rows) => h("div", { class: "scroll" }, h("table", {},
  h("thead", {}, h("tr", {}, head.map(([name, number]) => h("th", { class: number ? "number" : null }, name)))), h("tbody", {}, rows)));

// Ask

const EXAMPLES = [
  ["How much is the learning budget?", "employee"], ["laptp replacment every how many years", "employee"],
  ["How much does on-call duty pay per week?", "employee"], ["How much does on-call duty pay per week?", "engineer"],
  ["Can I bring my dog to work?", "employee"], ["What is the capital of Australia?", "employee"],
];
let lastQuestion = "";

function askPage() {
  const input = h("input", { name: "question", required: true, minlength: 2, maxlength: 500, "aria-label": "Your question",
    placeholder: "Ask about travel, vacation, devices...", autocomplete: "off", value: lastQuestion });
  const button = h("button", {}, "Ask");
  const result = h("div", { "aria-live": "polite" });
  const form = h("form", { class: "ask", onsubmit: async (event) => {
    event.preventDefault();
    lastQuestion = input.value.trim();
    button.disabled = true;
    try {
      result.replaceChildren(answerCard(lastQuestion, role.value, await api("ask", { question: lastQuestion, role: role.value })));
    } catch (error) {
      result.replaceChildren(h("p", { class: "error" }, error.message));
    }
    button.disabled = false;
  } }, input, button);
  const examples = EXAMPLES.map(([question, as]) => h("li", {}, h("button", { type: "button", onclick: () => {
    input.value = question;
    role.value = as;
    form.requestSubmit();
  } }, `${question} (${as})`)));
  if (lastQuestion) queueMicrotask(() => form.requestSubmit());
  return h("div", { class: "narrow" },
    h("h1", {}, "Ask the company handbook"),
    h("p", { class: "lead" }, "The company is fictional. Every answer cites its source, and the documents you can search depend on your role."),
    h("section", { class: "card" }, form, h("ul", { class: "examples", "aria-label": "Example questions" }, examples)),
    result);
}

function answerCard(question, as, answer) {
  const declined = answer.status === "declined";
  const shown = declined ? answer.sources : answer.sources.filter((s) => s.cited);
  return h("section", { class: "card" },
    h("p", { class: "question" }, question, " ", h("span", { class: "tag" }, `As ${as}`)),
    h("p", { class: "answer" }, declined ? answer.text : answer.statements.map((statement) => [statement.text,
      statement.citations.map((n) => h("a", { href: `#source-${n}`, "aria-label": `Source ${n}`, onclick: (event) => {
        event.preventDefault();
        document.getElementById(`source-${n}`)?.scrollIntoView({ behavior: "smooth" });
      } }, `[${n}]`)), " "])),
    shown.length ? h("h2", {}, declined ? "Closest sections" : "Sources") : null,
    shown.map((s) => h("article", { class: "source", id: `source-${s.number}` },
      h("h3", {}, `[${s.number}] ${s.document}, ${s.heading}`), h("p", { class: "muted" }, s.text))),
    h("details", {}, h("summary", {}, "How this answer was made"),
      h("p", {}, answer.reason, ` It took ${answer.duration_ms.toFixed(1)} ms.`),
      h("div", { class: "meter", role: "img", "aria-label": `Evidence ${percent(answer.evidence)}, threshold ${percent(meta.threshold)}` },
        h("i", { style: `width:${Math.min(1, answer.evidence) * 100}%` }), h("b", { style: `left:${meta.threshold * 100}%` }),
        h("span", { style: `left:${meta.threshold * 100}%` }, `Threshold ${percent(meta.threshold)}`)),
      h("p", { class: "small muted" }, `Evidence ${percent(answer.evidence)}. This is how much of the question the best section covers. Rare words count more.`),
      answer.sources.length ? table([["Section"], ...Object.keys(answer.sources[0].ranks).length ? [["Rank by search method"]] : []],
        answer.sources.map((s) => h("tr", {}, h("td", {}, `${s.document}, ${s.heading}`),
          h("td", {}, Object.entries(s.ranks).map(([method, rank]) => `${method} ${rank}`).join(", "))))) : null));
}

// Quality

function dots(row) {
  const x = (v) => 8 + v * 184;
  const text = `${percent(row.hit_3)}, 95% interval ${percent(row.hit_3_interval[0])} to ${percent(row.hit_3_interval[1])}`;
  return h("svg", { class: "interval", viewBox: "0 0 200 24", role: "img", "aria-label": text },
    h("line", { class: "track", x1: 8, x2: 192, y1: 12, y2: 12 }),
    h("line", { class: "range", x1: x(row.hit_3_interval[0]), x2: x(row.hit_3_interval[1]), y1: 12, y2: 12 }),
    h("circle", { class: "dot", cx: x(row.hit_3), cy: 12, r: 6 }));
}

function thresholdChart(rows, current) {
  const [W, H, L, R, T, B] = [560, 250, 54, 12, 14, 44];
  const x = (v) => L + v * (W - L - R);
  const y = (v) => H - B - v * (H - T - B);
  const path = (key) => rows.map((r, i) => `${i ? "L" : "M"}${x(r.threshold).toFixed(1)} ${y(r[key]).toFixed(1)}`).join("");
  const cross = h("line", { class: "cross", y1: T, y2: H - B, visibility: "hidden" });
  const tip = h("div", { class: "tip", hidden: true });
  const svg = h("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": "Correct answers and correct declines at each evidence threshold. The table below has the values." },
    [0, 0.5, 1].map((v) => [h("line", { class: "grid", x1: L, x2: W - R, y1: y(v), y2: y(v) }), h("text", { x: L - 8, y: y(v) + 4, "text-anchor": "end" }, percent(v))]),
    [0, 0.25, 0.5, 0.75, 1].map((v) => h("text", { x: x(v), y: H - B + 18, "text-anchor": v === 1 ? "end" : "middle" }, percent(v))),
    h("text", { x: (L + W - R) / 2, y: H - 2, "text-anchor": "middle" }, "Evidence threshold"),
    h("line", { class: "now", x1: x(current), x2: x(current), y1: T, y2: H - B }),
    h("path", { class: "a", d: path("correct_answers") }), h("path", { class: "b", d: path("correct_declines") }), cross);
  const chart = h("div", { class: "chart",
    onpointermove: (event) => {
      const box = svg.getBoundingClientRect();
      const value = (((event.clientX - box.left) / box.width) * W - L) / (W - L - R);
      const row = rows[Math.max(0, Math.min(rows.length - 1, Math.round(value * (rows.length - 1))))];
      cross.setAttribute("x1", x(row.threshold));
      cross.setAttribute("x2", x(row.threshold));
      cross.setAttribute("visibility", "visible");
      tip.hidden = false;
      tip.replaceChildren(h("strong", {}, `Threshold ${percent(row.threshold)}`), h("br"), `Answers ${percent(row.correct_answers)}`, h("br"), `Declines ${percent(row.correct_declines)}`);
      const left = (x(row.threshold) / W) * box.width;
      tip.style.left = left > box.width / 2 ? "" : `${left + 12}px`;
      tip.style.right = left > box.width / 2 ? `${box.width - left + 12}px` : "";
    },
    onpointerleave: () => { tip.hidden = true; cross.setAttribute("visibility", "hidden"); } }, svg, tip);
  return [h("div", { class: "legend" }, h("span", {}, "Correct answers"), h("span", {}, "Correct declines")), chart,
    h("details", { style: "margin-top:14px" }, h("summary", {}, "Show values"), table([["Threshold", true], ["Answers", true], ["Declines", true]],
      rows.map((r) => h("tr", {}, [r.threshold, r.correct_answers, r.correct_declines].map((v) => h("td", { class: "number" }, percent(v)))))))];
}

const tile = (name, value, note) => h("div", { class: "tile" }, h("small", {}, name), h("strong", {}, value), h("small", {}, note));

async function qualityPage() {
  const q = await api("quality");
  const body = h("div");
  const type = h("select", {}, ["All types", ...q.types.map((t) => t.type)].map((name) => h("option", { value: name }, capital(name))));
  const outcome = h("select", {}, ["All results", "Failures", "Successes"].map((name) => h("option", {}, name)));
  const draw = () => {
    const rows = q.questions.filter((r) => (type.value === "All types" || r.type === type.value) &&
      (outcome.value === "All results" || r.success === (outcome.value === "Successes")));
    body.replaceChildren(rows.length ? table([["Question"], ["Role"], ["Type"], ["Result"], ["Evidence", true], ["Expected section"], ["Found sections"]],
      rows.map((r) => h("tr", {}, h("td", {}, r.question), h("td", {}, r.role), h("td", {}, capital(r.type)),
        h("td", {}, h("span", { class: `tag ${r.success ? "good" : "bad"}` }, `${r.success ? "✓" : "✕"} ${capital(r.outcome)}`)),
        h("td", { class: "number" }, percent(r.evidence)), h("td", { class: "small" }, r.sections.join(", ") || "None"),
        h("td", { class: "small muted" }, r.found.map((id) => h("div", {}, id)))))) : h("p", {}, "No questions match."));
  };
  type.addEventListener("change", draw);
  outcome.addEventListener("change", draw);
  draw();
  return [
    h("h1", {}, "Quality"),
    h("p", { class: "lead" }, `Results on ${q.questions.length} labeled test questions, with ${q.model}. The evidence threshold was set on separate development questions.`),
    h("div", { class: "tiles" },
      tile("Answered correctly", percent(q.answers.rate), `${q.answers.count} questions, ${range(q.answers)}`),
      tile("Declined correctly", percent(q.declines.rate), `${q.declines.count} questions, ${range(q.declines)}`),
      q.precision ? tile("Given answers that are correct", percent(q.precision.rate), `${q.precision.count} answers, ${range(q.precision)}`) : null,
      tile("Hidden sections returned", String(q.permissions.leaked), `${q.permissions.results_checked} results checked`)),
    h("section", { class: "card" }, h("h2", {}, "Search methods"), table(
      [["Method"], ["Right section in the top 3"], ["", true], ["First result is right", true], ["MRR", true], ["nDCG@5", true]],
      q.retrieval.map((r) => h("tr", {}, h("td", {}, r.name, " ", r.active ? h("span", { class: "tag" }, "In use") : null), h("td", {}, dots(r)),
        h("td", { class: "number" }, percent(r.hit_3)), h("td", { class: "number" }, percent(r.hit_1)), h("td", { class: "number" }, r.mrr.toFixed(2)),
        h("td", { class: "number" }, r.ndcg_5.toFixed(2)))))),
    h("div", { class: "columns" },
      h("section", { class: "card" }, h("h2", {}, "Success by question type"), h("div", { class: "bars" }, q.types.map((t) => [
        h("span", {}, capital(t.type)), h("div", { class: "rail", title: `${percent(t.rate)} of ${t.count}` }, h("div", { class: "bar", style: `width:${t.rate * 100}%` })),
        h("span", { class: "number" }, `${Math.round(t.rate * t.count)} of ${t.count}`)]))),
      h("section", { class: "card" }, h("h2", {}, "Choice of the evidence threshold"), h("p", { class: "small muted" }, `Development questions. The dashed line is the threshold in use, ${percent(q.threshold)}.`),
        thresholdChart(q.sweep, q.threshold))),
    h("section", { class: "card" }, h("h2", {}, "Questions"), h("div", { class: "filters" }, h("label", {}, "Type", type), h("label", {}, "Result", outcome)), body),
  ];
}

async function documentsPage() {
  const documents = await api(`documents?role=${encodeURIComponent(role.value)}`);
  return h("div", { class: "narrow" }, h("h1", {}, "Documents"),
    h("p", { class: "lead" }, `${documents.length} documents that the role ${role.value} can read.`),
    documents.map((d) => h("section", { class: "card" }, h("h2", {}, d.title), d.sections.map((s) => h("article", { class: "source" }, h("h3", {}, s.heading), h("p", {}, s.text))))));
}

let latest = 0;
async function render() {
  const current = ++latest;
  const name = location.hash.slice(2) || "ask";
  for (const link of document.querySelectorAll("nav a")) {
    if (link.hash === `#/${name}`) link.setAttribute("aria-current", "page"); else link.removeAttribute("aria-current");
  }
  let content;
  try {
    if (!meta) {
      meta = await api("meta");
      role.replaceChildren(...meta.roles.map((r) => h("option", { value: r }, capital(r))));
    }
    content = await ({ quality: qualityPage, documents: documentsPage }[name] ?? askPage)();
  } catch (error) {
    content = [h("h1", {}, "This page did not load"), h("p", { class: "error" }, error.message)];
  }
  if (current !== latest) return; // the user has already moved to another page
  page.replaceChildren(...[content].flat(9));
  document.title = `${page.querySelector("h1").textContent} · RAG Quality Lab`;
  window.scrollTo(0, 0);
}

role.addEventListener("change", () => { if (location.hash !== "#/quality") render(); });
window.addEventListener("hashchange", render);
render();
