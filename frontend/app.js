// LexRAG single-page app: Ask (SSE chat with verified citations), My documents (uploads), Eval lab.
"use strict";

const $ = (s, el = document) => el.querySelector(s);
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const pct = (v) => (v == null ? "–" : (v * 100).toFixed(1));

function store(key, value) {               // per-browser conveniences only; app works without storage
  try { if (value === undefined) return localStorage.getItem(key); localStorage.setItem(key, value); } catch { return null; }
}
const SESSION = store("lexrag.session") || (() => {
  const id = (crypto.randomUUID ? crypto.randomUUID() : Math.random().toString(36).slice(2) + Date.now().toString(36)).replace(/[^A-Za-z0-9_-]/g, "");
  store("lexrag.session", id);
  return id;
})();

// --- tabs ---------------------------------------------------------------------------------------------
document.querySelectorAll(".tabs button").forEach((b) => b.addEventListener("click", () => showTab(b.dataset.tab)));
function showTab(name) {
  document.querySelectorAll(".tabs button").forEach((b) => b.setAttribute("aria-selected", b.dataset.tab === name));
  document.querySelectorAll(".tab").forEach((t) => t.classList.toggle("active", t.id === `tab-${name}`));
  if (name === "docs") refreshDocs();
  if (name === "eval") loadLadder();
}

// --- config -------------------------------------------------------------------------------------------
fetch("/api/config").then((r) => r.json()).then((cfg) => {
  const sel = $("#pipeline");
  sel.innerHTML = cfg.pipelines.map((p) => `<option value="${esc(p.name)}" title="${esc(p.description)}">${esc(p.name)}</option>`).join("");
  sel.value = store("lexrag.pipeline") || cfg.default_pipeline;
  if (!sel.value) sel.value = cfg.default_pipeline;
  sel.addEventListener("change", () => store("lexrag.pipeline", sel.value));
}).catch(() => {});

// --- ask ----------------------------------------------------------------------------------------------
const input = $("#input");
input.addEventListener("input", () => { input.style.height = "auto"; input.style.height = Math.min(input.scrollHeight, 200) + "px"; });
input.addEventListener("keydown", (e) => { if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); $("#composer").requestSubmit(); } });
document.querySelectorAll(".examples button").forEach((b) => b.addEventListener("click", () => { input.value = b.textContent; $("#composer").requestSubmit(); }));
$("#composer").addEventListener("submit", (e) => { e.preventDefault(); const q = input.value.trim(); if (q) ask(q); });

const STAGE_TEXT = {
  contextualize: (d) => (d.standalone ? `Read as: “${d.standalone}”` : "Read the question"),
  plan: (d) => d.route === "chitchat" ? "No legal search needed"
    : `Planned search${d.acts?.length ? ` in ${d.acts.map((a) => a.toUpperCase()).join(", ")}` : ""}` +
      (d.queries > 1 ? ` · ${d.queries} query variants` : "") + (d.sub_questions?.length ? ` · ${d.sub_questions.length} sub-questions` : ""),
  retrieve: (d) => `Retrieved${d.attempt > 1 ? ` (attempt ${d.attempt})` : ""}: ${d.top.slice(0, 3).join(" · ") || "nothing"}`,
  grade: (d) => (d.relevant == null ? "Relevance check skipped" : `Checked relevance: ${d.relevant} of ${d.of} passages useful`),
  rewrite: (d) => `Nothing relevant, retrying as “${d.query}”`,
  generate: () => "Writing and verifying the answer",
  refuse: () => "No relevant provision found",
  chitchat: () => "Replying",
};

async function ask(question) {
  $("#empty")?.remove();
  input.value = ""; input.style.height = "auto";
  const send = $("#send"); send.disabled = true;
  addUser(question);
  const msg = el(`<div class="msg bot"><div class="bubble"><ul class="stages"><li class="live">Starting…</li></ul><div class="body"></div></div></div>`);
  $("#thread").append(msg); msg.scrollIntoView({ block: "end", behavior: "smooth" });
  const stages = $(".stages", msg);
  stages.innerHTML = "";
  try {
    const res = await fetch("/api/chat", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ session_id: SESSION, message: question, pipeline: $("#pipeline").value || null, scope: $("#scope").value }),
    });
    if (!res.ok) throw new Error((await res.json().catch(() => ({}))).detail || `HTTP ${res.status}`);
    for await (const { event, data } of readSSE(res)) {
      if (event === "stage") {
        stages.querySelectorAll(".live").forEach((li) => li.classList.remove("live"));
        const f = STAGE_TEXT[data.node]; if (f) stages.append(el(`<li class="live">${esc(f(data))}</li>`));
      } else if (event === "answer") {
        stages.querySelectorAll(".live").forEach((li) => li.classList.remove("live"));
        renderAnswer(msg, data);
      } else if (event === "error") {
        $(".body", msg).innerHTML = `<p class="error">${esc(data.detail)}</p>`;
      }
    }
  } catch (err) {
    $(".body", msg).innerHTML = `<p class="error">${esc(err.message)}</p>`;
  } finally {
    send.disabled = false; input.focus();
  }
}

async function* readSSE(res) {
  const reader = res.body.getReader(); const dec = new TextDecoder(); let buf = "";
  for (;;) {
    const { value, done } = await reader.read();
    if (done) break;
    buf += dec.decode(value, { stream: true });
    let i;
    while ((i = buf.indexOf("\n\n")) >= 0) {
      const raw = buf.slice(0, i); buf = buf.slice(i + 2);
      const event = (raw.match(/^event: (.*)$/m) || [])[1] || "message";
      const data = raw.split("\n").filter((l) => l.startsWith("data: ")).map((l) => l.slice(6)).join("\n");
      try { yield { event, data: JSON.parse(data) }; } catch { /* ignore malformed frame */ }
    }
  }
}

function addUser(text) { $("#thread").append(el(`<div class="msg user"><div class="bubble">${esc(text)}</div></div>`)); }
function el(html) { const t = document.createElement("template"); t.innerHTML = html.trim(); return t.content.firstChild; }

function renderAnswer(msg, data) {
  const a = data.answer, sources = data.sources || [];
  const byMarker = Object.fromEntries((a.citations || []).map((c) => [c.marker, c]));
  // [1] or [1, 3] → clickable chips; markers without a verified citation are already stripped server-side
  const html = esc(a.answer).replace(/\[(\d+(?:\s*,\s*\d+)*)\]/g, (_, nums) =>
    nums.split(",").map((n) => `<button class="cite" data-n="${n.trim()}">${n.trim()}</button>`).join(""));
  const badges = [];
  if (!a.answerable) badges.push(`<span class="badge warn">not covered by the statutes</span>`);
  else if (a.grounded) badges.push(`<span class="badge ok">every quote verified</span>`);
  else if ((a.citations || []).length) badges.push(`<span class="badge warn">partly verified</span>`);
  if (a.answerable && a.confidence) badges.push(`<span class="badge">confidence: ${esc(a.confidence)}</span>`);
  if (data.trace?.refused_by === "crag") badges.push(`<span class="badge">refused after ${data.trace.attempts} searches</span>`);
  badges.push(`<span class="badge">${esc(data.pipeline)} · ${(data.latency_ms / 1000).toFixed(1)} s</span>`);
  const cits = (a.citations || []).map((c) =>
    `<li data-n="${c.marker}"><span class="ref">[${c.marker}] ${esc(c.reference)}</span> <q>${esc(c.quote)}</q></li>`).join("");
  $(".body", msg).innerHTML = `<div class="answer-text">${html}</div><div class="badges">${badges.join("")}</div>` +
    (cits ? `<ul class="citations">${cits}</ul>` : "") +
    `<div class="foot">Helpful? <button data-r="1" aria-label="Helpful">👍</button><button data-r="-1" aria-label="Not helpful">👎</button><span class="fb-msg"></span></div>`;
  msg.querySelectorAll("[data-n]").forEach((b) => b.addEventListener("click", () => {
    const n = Number(b.dataset.n); openSource(sources[n - 1], byMarker[n]);
  }));
  msg.querySelectorAll(".foot button").forEach((b) => b.addEventListener("click", () => sendFeedback(data.message_id, Number(b.dataset.r), msg)));
}

async function sendFeedback(messageId, rating, msg) {
  const reason = rating < 0 ? prompt("What was wrong? (optional)") : null;
  const res = await fetch("/api/feedback", { method: "POST", headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ message_id: messageId, rating, reason: reason || null }) });
  msg.querySelectorAll(".foot button").forEach((b) => b.classList.toggle("on", Number(b.dataset.r) === rating));
  $(".fb-msg", msg).textContent = res.ok ? "Thanks!" : "Couldn't save feedback";
}

// --- source drawer --------------------------------------------------------------------------------------
function openSource(src, citation) {
  if (!src) return;
  $("#drawer-title").textContent = citation?.reference || src.label;
  $("#drawer-body").innerHTML = `<div class="meta">${esc(src.label)}${citation ? ` · quote match ${citation.match_score.toFixed(0)}%` : ""}</div>` +
    highlight(src.content, citation?.quote);
  $("#drawer").classList.add("open"); $("#drawer").setAttribute("aria-hidden", "false");
  $("#drawer-body mark")?.scrollIntoView({ block: "center" });
}
function highlight(text, quote) {
  if (!quote) return esc(text);
  // match ignoring whitespace/punctuation differences: build a regex from the quote's words
  const words = quote.replace(/\.\.\.|…/g, " ").match(/[\p{L}\p{N}]+/gu) || [];
  if (words.length < 2) return esc(text);
  const re = new RegExp(words.map((w) => w.replace(/[.*+?^${}()|[\]\\]/g, "\\$&")).join("[\\s\\S]{0,12}?"), "iu");
  const m = text.match(re);
  if (!m) return esc(text);
  return esc(text.slice(0, m.index)) + `<mark>${esc(m[0])}</mark>` + esc(text.slice(m.index + m[0].length));
}
$("#drawer-close").addEventListener("click", closeDrawer);
document.addEventListener("keydown", (e) => { if (e.key === "Escape") closeDrawer(); });
function closeDrawer() { $("#drawer").classList.remove("open"); $("#drawer").setAttribute("aria-hidden", "true"); }

// --- documents ------------------------------------------------------------------------------------------
const drop = $("#drop");
["dragenter", "dragover"].forEach((ev) => drop.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.add("over"); }));
["dragleave", "drop"].forEach((ev) => drop.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.remove("over"); }));
drop.addEventListener("drop", (e) => upload(e.dataTransfer.files));
$("#file").addEventListener("change", (e) => upload(e.target.files));
let pollTimer = null;

async function upload(files) {
  if (!files?.length) return;
  const fd = new FormData(); fd.append("session_id", SESSION);
  [...files].forEach((f) => fd.append("files", f));
  $("#upload-msg").textContent = "Uploading…";
  const res = await fetch("/api/upload", { method: "POST", body: fd });
  const body = await res.json().catch(() => ({}));
  const rejected = body.rejected || body.detail?.rejected || [];
  $("#upload-msg").textContent = rejected.length ? rejected.map((r) => `${r.filename}: ${r.error}`).join(" · ")
    : res.ok ? "Uploaded. Indexing…" : body.detail || `Upload failed (HTTP ${res.status})`;
  refreshDocs();
}

async function refreshDocs() {
  const res = await fetch(`/api/uploads?session_id=${encodeURIComponent(SESSION)}`);
  if (!res.ok) return;
  const { documents } = await res.json();
  $("#docs").innerHTML = documents.map((d) => `<li><span>${esc(d.title)}</span><span class="muted">${
    d.status === "ready" ? `ready · ${d.n_pages ?? "?"} pages · ${d.n_chunks} chunks`
      : d.status === "failed" ? `<span class="error">failed: ${esc(d.error)}</span>` : "indexing…"}</span></li>`).join("") ||
    `<li class="muted">No documents yet.</li>`;
  clearTimeout(pollTimer);
  if (documents.some((d) => d.status === "indexing")) pollTimer = setTimeout(refreshDocs, 2000);
}

// --- eval lab -------------------------------------------------------------------------------------------
const METRICS = {
  retrieval: [["hit@1", "Hit@1"], ["hit@5", "Hit@5"], ["recall@5", "Recall@5"], ["mrr", "MRR"], ["ndcg@5", "nDCG@5"]],
  full: [["correct_decision", "Answer/refuse correct"], ["faithfulness", "Faithfulness"], ["correctness", "Correctness"],
    ["cited_gold", "Cited gold provision"], ["grounded", "Grounded"], ["false_refusal", "False refusal"]],
};
const LOWER_BETTER = new Set(["false_refusal", "missed_refusal"]);
let evalMode = "retrieval", ladder = null;
document.querySelectorAll("#eval-mode button").forEach((b) => b.addEventListener("click", () => {
  evalMode = b.dataset.mode;
  document.querySelectorAll("#eval-mode button").forEach((x) => x.classList.toggle("on", x === b));
  loadLadder();
}));
$("#metric").addEventListener("change", drawChart);

async function loadLadder() {
  const res = await fetch(`/api/eval/ladder?mode=${evalMode}`);
  if (!res.ok) { $("#ladder").innerHTML = `<tr><td class="error">Couldn't load eval runs.</td></tr>`; return; }
  ladder = await res.json();
  const cols = METRICS[evalMode];
  const best = Object.fromEntries(cols.map(([k]) => {
    const vals = ladder.rows.map((r) => r.overall[k]).filter((v) => v != null);
    return [k, vals.length ? (LOWER_BETTER.has(k) ? Math.min(...vals) : Math.max(...vals)) : null];
  }));
  $("#eval-note").textContent = `${ladder.rows.length} pipelines · split: ${ladder.split} · n = ${ladder.rows[0]?.overall.n ?? 0} questions` +
    (evalMode === "retrieval" ? " (metrics over answerable questions)" : " · judged by an LLM from a different model family") +
    ". Click a row for per-question results.";
  $("#ladder").innerHTML = `<thead><tr><th>Pipeline</th>${cols.map(([, l]) => `<th>${l}</th>`).join("")}</tr></thead><tbody>` +
    ladder.rows.map((r) => `<tr data-run="${r.run_id}"><td>${esc(r.pipeline)}<span class="desc">${esc(r.description || "")}</span></td>` +
      cols.map(([k]) => `<td class="${r.overall[k] != null && r.overall[k] === best[k] ? "best" : ""}">${pct(r.overall[k])}</td>`).join("") + "</tr>").join("") + "</tbody>";
  $("#ladder").querySelectorAll("tbody tr").forEach((tr) => tr.addEventListener("click", () => drill(Number(tr.dataset.run))));
  $("#metric").innerHTML = cols.map(([k, l]) => `<option value="${k}">${l}</option>`).join("");
  $("#metric").value = evalMode === "retrieval" ? "recall@5" : "correctness";
  drawChart();
  fetch("/api/eval/calibration").then((r) => r.json()).then((c) => {
    const m = c.metrics || {};
    $("#calib").textContent = Object.keys(m).length
      ? "Judge calibration (Cohen's κ vs human labels): " + Object.entries(m).map(([k, v]) => `${k} κ=${v.kappa} (n=${v.n})`).join(" · ")
      : "Judge not yet calibrated against human labels.";
  }).catch(() => {});
}

function drawChart() {
  if (!ladder) return;
  const k = $("#metric").value;
  $("#chart").innerHTML = ladder.rows.map((r) => {
    const v = r.overall[k];
    return `<div class="bar"><span>${esc(r.pipeline)}</span><div class="track"><div class="fill" style="width:${v == null ? 0 : (v * 100).toFixed(1)}%"></div></div><span class="v">${pct(v)}</span></div>`;
  }).join("");
}

let drillData = null;
async function drill(runId) {
  const res = await fetch(`/api/eval/runs/${runId}`);
  if (!res.ok) return;
  drillData = await res.json();
  $("#drill").hidden = false;
  $("#drill-title").textContent = `${drillData.run.pipeline} · ${drillData.run.mode} · ${drillData.results.length} questions`;
  const types = [...new Set(drillData.results.map((r) => r.qtype))].sort();
  $("#drill-filter").innerHTML = `<option value="">All question types</option>` + types.map((t) => `<option>${esc(t)}</option>`).join("");
  drawDrill();
  $("#drill").scrollIntoView({ behavior: "smooth" });
}
$("#drill-filter").addEventListener("change", drawDrill);
$("#drill-fail").addEventListener("change", drawDrill);
$("#drill-close").addEventListener("click", () => { $("#drill").hidden = true; });

function missed(r) {
  const m = r.metrics || {};
  return drillData.run.mode === "retrieval" ? (r.qtype !== "unanswerable" && (m["recall@5"] ?? 1) < 1)
    : (m.correct_decision === 0 || (m.correctness ?? 1) < 0.75);
}
function drawDrill() {
  const t = $("#drill-filter").value, onlyMiss = $("#drill-fail").checked;
  const rows = drillData.results.filter((r) => (!t || r.qtype === t) && (!onlyMiss || missed(r)));
  const keys = drillData.run.mode === "retrieval" ? [["recall@5", "Recall@5"], ["mrr", "MRR"]]
    : [["correct_decision", "Decision"], ["faithfulness", "Faithful"], ["correctness", "Correct"]];
  $("#drill-table").innerHTML = `<thead><tr><th>Question</th><th>Type</th>${keys.map(([, l]) => `<th>${l}</th>`).join("")}</tr></thead><tbody>` +
    rows.map((r, i) => `<tr data-i="${drillData.results.indexOf(r)}"><td style="white-space:normal">${esc(r.question)}</td><td>${esc(r.qtype)}</td>` +
      keys.map(([k]) => `<td>${pct(r.metrics?.[k])}</td>`).join("") + "</tr>").join("") + "</tbody>";
  $("#drill-table").querySelectorAll("tbody tr").forEach((tr) => tr.addEventListener("click", () => showDetail(drillData.results[Number(tr.dataset.i)])));
  $("#drill-detail").innerHTML = rows.length ? "" : `<p class="muted">No questions match.</p>`;
}
function showDetail(r) {
  const gold = new Set(r.relevant_refs || []);
  const retrieved = (r.retrieved_refs || []).map((x) => {
    const refs = x.split(";"); const hit = refs.some((y) => gold.has(y));
    return `<span class="${hit ? "hit" : ""}">${esc(refs.join(", "))}</span>`;
  }).join("");
  const a = r.answer || {}, j = a.judge || {};
  $("#drill-detail").innerHTML = `<div class="detail"><p><b>${esc(r.question)}</b> <span class="muted">(${esc(r.qid)})</span></p>` +
    `<p class="refs"><span class="muted">Gold:</span> ${[...gold].map((g) => `<span>${esc(g)}</span>`).join("") || "<i>none (unanswerable)</i>"}</p>` +
    `<p class="refs"><span class="muted">Retrieved (rank order, green = gold):</span> ${retrieved}</p>` +
    (r.reference_answer ? `<p><span class="muted">Reference answer:</span> ${esc(r.reference_answer)}</p>` : "") +
    (a.answer ? `<p><span class="muted">System answer:</span> ${esc(a.answer)}</p>` : "") +
    (j.rationale ? `<p><span class="muted">Judge:</span> correctness ${j.correctness}/5 · ${esc(j.rationale)}</p>` : "") + `</div>`;
}
