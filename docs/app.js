// Browser only engine: embeds the query with all-MiniLM-L6-v2, ranks 12,054 known emails by cosine similarity,
// classifies phishing vs legitimate (logistic regression + nearest neighbour vote) and predicts the scam family.

import { WordPiece } from "./tokenizer.js";                                // BERT WordPiece tokenizer (verified against the Python one)
const params = new URLSearchParams(location.search);                       // Read options from the address bar
const ORT = params.get("ort") || "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/"; // ONNX runtime location (overridable for offline tests)
const MODEL_URL = params.get("model") || "model/model.onnx";               // The exact model file the index was built with

window.__embed = (t) => embed(t);                                          // Exposed for testing
const $ = (id) => document.getElementById(id);                             // Element lookup helper
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c])); // HTML escaping
const progress = (pct, text) => { $("loader-bar").style.width = `${pct}%`; if (text) $("loader-text").textContent = text; }; // Loader updates

// ---------------------------------------------------------------- load the index
progress(5);                                                               // Started
const [index, vecBuf, scaleBuf, examples] = await Promise.all([            // Fetch everything in parallel
  fetch("index.json").then((r) => r.json()),                               // Email metadata, classifier weights, family names
  fetch("vectors.bin").then((r) => r.arrayBuffer()),                       // int8 document vectors
  fetch("scales.bin").then((r) => r.arrayBuffer()),                        // one float32 scale per vector
  fetch("examples.json").then((r) => r.json()),                            // Demo variants with answer keys
]);
const docs = index.docs;                                                   // [id, subject, sender, isPhish, source, date, family, snippet]
const N = docs.length, D = 384;                                            // Collection size and vector width
const q8 = new Int8Array(vecBuf), scales = new Float32Array(scaleBuf);     // Raw quantised data
const vecs = new Float32Array(N * D);                                      // Dequantised, unit length vectors
for (let i = 0; i < N; i++) {                                              // Each document
  let norm = 0;                                                            // Running squared norm
  for (let j = 0; j < D; j++) { const v = q8[i * D + j] * scales[i] / 127; vecs[i * D + j] = v; norm += v * v; } // Dequantise
  norm = Math.sqrt(norm) || 1;                                             // Vector length
  for (let j = 0; j < D; j++) vecs[i * D + j] /= norm;                     // Normalise so dot product equals cosine
}
const famSize = {};                                                        // Known members per family
for (const d of docs) if (d[6]) famSize[d[6]] = (famSize[d[6]] || 0) + 1;  // Count them
$("stats").innerHTML = `<span><b>${N.toLocaleString()}</b> emails</span><span><b>${Object.keys(index.families).length.toLocaleString()}</b> scam families</span><span>model: <b>MiniLM</b></span>`; // Header stats
$("ex-variant").disabled = false;                                          // Examples work before the model is ready
progress(20, "Loading the embedding model (about 90 MB the first time, cached after that)…"); // Next stage

// ---------------------------------------------------------------- load the model
await new Promise((ok, fail) => { const sc = document.createElement("script"); sc.src = ORT + "ort.wasm.min.js"; sc.onload = ok; sc.onerror = fail; document.head.appendChild(sc); }); // Load onnxruntime-web
ort.env.wasm.wasmPaths = ORT;                                              // Where its WebAssembly files live
const tok = new WordPiece(await (await fetch("model/vocab.txt")).text());   // Tokenizer vocabulary
const resp = await fetch(MODEL_URL);                                       // Download the model with progress
const total = Number(resp.headers.get("content-length")) || 90387630;      // Expected size
const reader = resp.body.getReader(), chunks = []; let got = 0;            // Stream reader
for (;;) { const { done, value } = await reader.read(); if (done) break; chunks.push(value); got += value.length; progress(20 + 75 * got / total); } // Read it all
const modelBytes = new Uint8Array(got); let off = 0;                       // Join the chunks
for (const c of chunks) { modelBytes.set(c, off); off += c.length; }       // Copy
progress(96, "Starting the model…");                                       // Almost there
const session = await ort.InferenceSession.create(modelBytes, { executionProviders: ["wasm"] }); // Create the session
progress(100, "Ready.");                                                   // Done
setTimeout(() => $("loader").remove(), 600);                               // Hide the banner
$("go").disabled = false;                                                  // Enable searching

async function embed(text) {                                               // Mean pooled, normalised sentence embedding
  const clean = text.split(/\s+/).filter(Boolean).join(" ").slice(0, 2000); // Same cleaning as the Python index
  const ids = tok.encode(clean, 256);                                      // Token ids, 256 tokens as sentence-transformers
  const n = ids.length;                                                    // Sequence length
  const feeds = {                                                          // Model inputs
    input_ids: new ort.Tensor("int64", BigInt64Array.from(ids.map(BigInt)), [1, n]),        // Tokens
    attention_mask: new ort.Tensor("int64", new BigInt64Array(n).fill(1n), [1, n]),         // All real tokens
    token_type_ids: new ort.Tensor("int64", new BigInt64Array(n), [1, n]),                  // Single segment
  };
  const out = await session.run(feeds);                                    // Run the model
  const h = out[session.outputNames[0]].data;                              // Token embeddings, flat [1, n, 384]
  const mask = new Array(n).fill(1);                                       // No padding for a single text
  const T = mask.length, vec = new Float32Array(D);                        // Sequence length and output vector
  let count = 0;                                                           // Real tokens
  for (let t = 0; t < T; t++) {                                            // Each token
    if (Number(mask[t]) === 0) continue;                                   // Skip padding
    count++;                                                               // Count it
    for (let j = 0; j < D; j++) vec[j] += h[t * D + j];                    // Sum
  }
  let norm = 0;                                                            // Squared norm
  for (let j = 0; j < D; j++) { vec[j] /= Math.max(count, 1); norm += vec[j] * vec[j]; } // Mean
  norm = Math.sqrt(norm) || 1;                                             // Length
  for (let j = 0; j < D; j++) vec[j] /= norm;                              // Unit vector
  return vec;                                                              // Query vector
}

function check(qv) {                                                       // Rank, classify and find the family
  const sims = new Float32Array(N);                                        // Cosine to every document
  for (let i = 0; i < N; i++) { let s = 0; const o = i * D; for (let j = 0; j < D; j++) s += vecs[o + j] * qv[j]; sims[i] = s; } // Dot products
  const order = Array.from(sims.keys()).sort((a, b) => sims[b] - sims[a]); // Best first
  const topK = order.slice(0, index.k);                                    // Neighbours that vote
  let wsum = 0, psum = 0;                                                  // Weighted vote
  for (const i of topK) { const w = Math.max(sims[i], 0) + 1e-6; wsum += w; psum += w * docs[i][3]; } // Similarity weighted
  const pKnn = psum / wsum;                                                // Share of phishing neighbours
  let z = index.lr_b; for (let j = 0; j < D; j++) z += index.lr_w[j] * qv[j]; // Logistic regression score
  const pLr = 1 / (1 + Math.exp(-z));                                      // Probability
  const p = index.alpha * pLr + (1 - index.alpha) * pKnn;                  // Combined probability
  const t = index.threshold;                                               // Threshold chosen on the validation split
  const isPhish = p >= t;                                                  // Decision
  const pCal = isPhish ? 0.5 + 0.5 * (p - t) / (1 - t) : 0.5 * p / t;      // Rescale so the threshold maps to 0.5
  const top5 = order.slice(0, 5);                                          // Shown matches
  const votes = {};                                                        // Family votes from phishing neighbours
  for (const i of top5) if (docs[i][3] && docs[i][6]) votes[docs[i][6]] = (votes[docs[i][6]] || 0) + Math.max(sims[i], 0); // Weighted
  const fam = isPhish && Object.keys(votes).length ? Object.keys(votes).sort((a, b) => votes[b] - votes[a])[0] : null; // Winner
  return { isPhish, confidence: isPhish ? pCal : 1 - pCal, pLr, pKnn, fam,  // Everything the page shows
           share: fam ? top5.filter((i) => docs[i][6] === fam).length / 5 : 0, top5, sims };
}

function render(r, ms) {                                                   // Draw the three answers and the matches
  const v = $("verdict");                                                  // Banner
  v.className = `card verdict ${r.isPhish ? "seen" : "new"}`;              // Red or green
  const famLine = r.fam                                                    // Scam family line
    ? `<div>Scam family <b>${esc(r.fam)}</b> · "${esc(index.families[r.fam] || "")}" · ${famSize[r.fam]} known emails · ${Math.round(r.share * 100)}% of top 5 from this family</div>`
    : (r.isPhish ? "<div>No known scam family: looks like a new campaign</div>" : "");
  v.innerHTML = `<div class="label">${r.isPhish ? "Phishing" : "Legitimate"}, ${Math.round(r.confidence * 100)}% confidence</div>` +
    `<div>${famLine}<div class="muted">classifier ${r.pLr.toFixed(2)} · neighbour vote ${r.pKnn.toFixed(2)} · ${ms} ms in your browser</div></div>`;
  $("list").innerHTML = `<h2 style="margin:6px 0 10px">Top 5 most similar known emails</h2>` + r.top5.map((i, n) => {
    const d = docs[i];                                                     // Matched email
    return `<div class="card result">
      <h3>#${n + 1} · ${(Math.max(r.sims[i], 0) * 100).toFixed(1)}% similar · ${esc(d[1] || "(no subject)")}</h3>
      <div class="meta"><span class="pill ${d[3] ? "phish" : "ham"}">${d[3] ? "phish" : "ham"}</span>
        ${d[6] ? `<span class="pill">family ${esc(d[6])}</span>` : ""}<span class="pill">${esc(d[4])}</span> ${esc(d[5])} · from ${esc(d[2])}</div>
      <div class="body" onclick="this.classList.toggle('open')">${esc(d[7])}…</div>
    </div>`;
  }).join("");                                                             // One card per match
}

$("go").onclick = async () => {                                            // Check button
  const text = `${$("subject").value}\n${$("text").value}`;                // Same text the index used: subject then body
  if (!text.trim()) return;                                                // Nothing to do
  $("go").disabled = true; $("go").textContent = "Checking…";              // Busy state
  const t0 = performance.now();                                            // Timer
  const r = check(await embed(text));                                      // Embed and search
  render(r, Math.round(performance.now() - t0));                           // Show
  $("go").disabled = false; $("go").textContent = "Check email";           // Ready again
};

$("ex-variant").onclick = () => {                                          // Load a reworded held out scam
  const ex = examples[Math.floor(Math.random() * examples.length)];        // Random example
  $("subject").value = ex.subject; $("sender").value = ex.sender; $("text").value = ex.body; // Fill the form
  $("answer-key").textContent = `Answer key: brand swapped, reworded variant of ${ex.source_doc} (family ${ex.family}: "${ex.source_subject}")`; // Ground truth
};
$("ex-new").onclick = () => {                                              // Load a normal email
  $("subject").value = "Notes from today's project meeting"; $("sender").value = "Priya <priya@university.edu>"; // Header fields
  $("text").value = "Hi team,\n\nThanks for joining today. Quick recap: we agreed to finish the evaluation section by Friday, Karan will update the slides, and we meet again Monday at 5pm in the library.\n\nLet me know if I missed anything.\nPriya"; // Body
  $("answer-key").textContent = "Answer key: not in the index, should be legitimate"; // Ground truth
};
