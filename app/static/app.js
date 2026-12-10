// Client side logic for the "Have I seen this phish before?" page

const $ = (id) => document.getElementById(id);           // Short helper to get an element by id

function payload() {                                       // Collect the form into a request body
  return {                                                 // JSON object sent to the API
    text: $("text").value,                                 // Email body or raw email
    subject: $("subject").value,                           // Subject line
    sender: $("sender").value,                             // From value
    method: $("method").value,                             // Ranking method
    k: parseInt($("k").value || "5", 10),                  // Number of results
  };
}

async function post(url, body) {                           // POST JSON and return parsed JSON
  const res = await fetch(url, {                           // Call the API
    method: "POST",                                        // HTTP method
    headers: { "Content-Type": "application/json" },       // Tell the server it is JSON
    body: JSON.stringify(body),                            // Serialise the body
  });
  if (!res.ok) throw new Error((await res.json()).detail || res.statusText); // Surface API errors
  return res.json();                                       // Parsed response
}

function esc(s) {                                          // Escape HTML so email content cannot inject markup
  return String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c])); // Entity map
}

function highlight(text, stems) {                          // Mark words whose stem is a shared term
  if (!stems.length) return esc(text);                     // Nothing to highlight
  return esc(text).replace(/[A-Za-z]{3,}/g, (w) =>         // Walk every word of 3+ letters
    stems.some((s) => w.toLowerCase().startsWith(s)) ? `<mark>${w}</mark>` : w); // Wrap matches in <mark>
}

function bar(name, value) {                                // One evidence bar row
  const pct = Math.max(0, Math.min(1, value)) * 100;       // Clamp to 0..100 percent
  return `<span>${name}</span><div class="bar"><i style="width:${pct}%"></i></div><span>${value.toFixed(2)}</span>`; // Label, bar, number
}

function renderCheck(r) {                                  // Draw the proposal's three answers plus the ranked matches
  const c = r.classification;                              // Task 2 answer
  const isPhish = c.label === "phishing";                  // Boolean for styling
  const cls = isPhish ? (r.verdict === "NEW" ? "similar" : "seen") : "new"; // Red for known phish, amber for new phish, green for legitimate
  const v = $("verdict");                                  // Banner element
  v.className = `card verdict ${cls}`;                     // Apply colour
  const fam = r.family && r.family.family                  // Task 3 answer, if any
    ? `<div>Scam family <b>${esc(r.family.family)}</b> · "${esc(r.family.name || "")}" · ${r.family.family_size} known emails · ${Math.round(r.family.share * 100)}% of top 5 from this family</div>`
    : (isPhish ? `<div>No known scam family: looks like a new campaign</div>` : "");
  v.innerHTML = `<div class="label">${isPhish ? "Phishing" : "Legitimate"}, ${Math.round(c.confidence * 100)}% confidence</div>` + // Label and confidence
    `<div>${fam}<div class="muted">seen before check: ${r.verdict} · classifier ${c.p_lr.toFixed(2)} · neighbour vote ${c.p_knn.toFixed(2)} · ${r.method} · ${r.latency_ms} ms</div></div>`; // Details

  const p = $("parsed");                                   // Parsed indicators card
  p.className = "card";                                    // Show it
  p.innerHTML = `<h2>Parsed indicators</h2>` +             // Title
    `<div>${r.query.urls.slice(0, 12).map((u) => `<span class="pill">${esc(u)}</span>`).join("") || '<span class="muted">no URLs</span>'}</div>` + // URLs
    (r.query.sender ? `<div class="muted">from ${esc(r.query.sender)}</div>` : ""); // Sender

  $("list").innerHTML = `<h2 style="margin:6px 0 10px">Top ${r.results.length} most similar known emails</h2>` + r.results.map((x) => `
    <div class="card result">
      <h3>#${x.rank} · ${x.similarity_pct}% similar · ${esc(x.subject || "(no subject)")}</h3>
      <div class="meta">
        <span class="pill ${x.label}">${x.label}</span>
        <span class="pill">${esc(x.match)}</span>
        ${x.campaign_id ? `<span class="pill">family ${esc(x.campaign_id)}</span>` : ""}
        <span class="pill">${esc(x.source)}</span> ${x.date ? esc(x.date.slice(0, 10)) : ""} · id ${esc(x.doc_id)}
      </div>
      <div class="bars">
        ${bar("meaning", x.evidence.semantic)}
        ${bar("near dup", x.evidence.jaccard)}
        ${bar("indicators", x.evidence.indicator)}
      </div>
      ${x.evidence.shared_indicators.length ? `<div class="meta">shared: ${x.evidence.shared_indicators.map((s) => `<span class="pill">${esc(s)}</span>`).join("")}</div>` : ""}
      <div class="body" onclick="this.classList.toggle('open')">${highlight(x.body, x.evidence.shared_terms)}</div>
    </div>`).join("");                                      // One card per match (click a body to expand it)
}

function renderCompare(runs) {                             // Draw a table with every method side by side
  const methods = Object.keys(runs);                       // Column names
  const ref = (runs.hybrid[0] || {}).campaign_id;          // Campaign of the top hybrid hit, used to colour cells
  const rows = Math.max(...methods.map((m) => runs[m].length)); // Number of table rows
  let html = `<div class="card"><h2>All methods, top ${rows}</h2><table class="cmp"><tr><th>#</th>${methods.map((m) => `<th>${m}</th>`).join("")}</tr>`; // Header
  for (let i = 0; i < rows; i++) {                         // Each rank
    html += `<tr><td>${i + 1}</td>` + methods.map((m) => { // Each method column
      const x = runs[m][i];                                // Result at this rank
      if (!x) return "<td></td>";                          // Empty cell
      const hit = ref && x.campaign_id === ref ? "hit" : ""; // Highlight same campaign
      return `<td class="${hit}">${esc(x.doc_id)}<br><span class="muted">${x.score}</span></td>`; // Cell content
    }).join("") + "</tr>";                                 // Close the row
  }
  $("list").innerHTML = html + "</table></div>";           // Render the table
  $("verdict").className = "card verdict hidden";          // Hide the single method verdict
  $("parsed").className = "card hidden";                   // Hide parsed indicators
}

async function run(fn) {                                   // Wrap a click handler with error display
  try { await fn(); }                                      // Run it
  catch (e) { $("list").innerHTML = `<div class="card">Error: ${esc(e.message)}</div>`; } // Show the error
}

$("go").onclick = () => run(async () => renderCheck(await post("/api/check", payload())));       // Check button
$("compare").onclick = () => run(async () => renderCompare(await post("/api/compare", payload()))); // Compare button

async function loadExample(kind) {                         // Fill the form with a demo email
  const ex = await (await fetch(`/api/example?kind=${kind}`)).json(); // Ask the server
  $("subject").value = ex.subject;                         // Fill subject
  $("sender").value = ex.sender;                           // Fill sender
  $("text").value = ex.text;                               // Fill body
  $("answer-key").textContent = ex.source_doc                // Show the ground truth for the demo
    ? `Answer key: brand swapped, reworded variant of ${ex.source_doc} (family ${ex.source_family}: "${ex.source_subject}")`
    : "Answer key: not in the index, should be legitimate";
}
$("ex-variant").onclick = () => run(() => loadExample("variant")); // Variant demo button
$("ex-new").onclick = () => run(() => loadExample("new"));         // Unseen demo button
