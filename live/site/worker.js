const V = self.location.search;          // the same version tag for every script, so an old cached copy is never mixed in
importScripts("engine.js" + V);
const D = self.DocLens; let tok, model, ix, pages, bm25;
const sizes = { "index.bin": 7.31e6, "student.bin": 9.24e6, "tokenizer.json": 1.08e6, "pages.json": .54e6 }, got = {};
async function load(f) {
  const r = await fetch("data/" + f); if (!r.ok) throw new Error(f + " " + r.status);
  const rd = r.body.getReader(), parts = []; let n = 0;
  for (;;) { const { done, value } = await rd.read(); if (done) break; parts.push(value); n += value.length; got[f] = Math.min(1, n / sizes[f]); let a = 0, b = 0; for (const k in sizes) { a += (got[k] || 0) * sizes[k]; b += sizes[k]; } postMessage({ type: "progress", p: a / b }); }
  const out = new Uint8Array(n); let at = 0; for (const c of parts) { out.set(c, at); at += c.length; }
  return f.endsWith(".json") ? JSON.parse(new TextDecoder().decode(out)) : out.buffer;
}
/* the pages are shared out between a few helpers, so the search uses several processor cores */
const team = []; let waiting = null;
function hire(n) {
  const P = pages.length, cut = [0]; for (let k = 1; k <= n; k++) cut.push(Math.round(P * k / n));
  for (let k = 0; k < n; k++) {
    const h = new Worker("helper.js" + V), [a, b] = [cut[k], cut[k + 1]], code = ix.code.subarray(ix.start[a] * 32, ix.start[b] * 32), buf = new Uint8Array(2048 + code.length);
    buf.set(new Uint8Array(ix.val.buffer, 0, 2048)); buf.set(code, 2048); h.postMessage({ buf: buf.buffer, counts: pages.slice(a, b).map(p => p.n) }, [buf.buffer]);
    h.onmessage = e => { waiting.score.set(e.data, a); if (!--waiting.left) waiting.done(waiting.score); };
    h.onerror = e => postMessage({ type: "error", message: e.message }); team.push(h);
  }
}
const search = q => new Promise(done => { waiting = { left: team.length, score: new Float32Array(pages.length), done }; for (const h of team) h.postMessage({ q }); });
let q = null, next = null, busy = false;
function lists(pic, word) {
  const a = D.ranks(pic), b = D.ranks(word, true), top = r => r.map((v, i) => [v, i]).filter(x => x[0]).sort((x, y) => x[0] - y[0]).slice(0, 6).map(x => x[1]), row = i => ({ i, pic: a[i], word: b[i] });
  return { both: top(D.ranks(D.fuse(a, b))).map(row), pic: top(a).map(row), word: top(b).map(row) };
}
async function run(m) {
  const t0 = performance.now();
  if (m.type === "ask") {
    const { ids, from } = tok(m.text); ids.length = Math.min(ids.length, D.MAX - D.EXTRA);
    const n = ids.length; q = D.encode(model, [...ids, ...Array(D.EXTRA).fill(D.END)]); const t1 = performance.now(), score = await search(q);
    postMessage({ type: "answer", id: m.id, text: m.text, n, from: from.slice(0, n), lists: lists(Array.from(score), bm25(m.text)), enc: t1 - t0, find: performance.now() - t1, patches: ix.N });
  } else {
    q = D.patches(ix, m.page, m.list); const score = await search(q); score[m.page] = -1e9;
    postMessage({ type: "answer", id: m.id, look: true, n: m.list.length, from: [], lists: lists(Array.from(score), pages.map(() => 0)), enc: 0, find: performance.now() - t0, patches: ix.N });
  }
}
/* one question at a time; while one runs, only the newest waits */
async function pump() { if (busy) return; busy = true; while (next) { const m = next; next = null; await run(m); } busy = false; }
onmessage = e => {
  const m = e.data;
  if (m.type === "heat") { if (q) postMessage({ type: "heat", id: m.id, page: m.page, ...D.heat(ix, q, m.page, pages[m.page].grid) }); return; }
  next = m; pump();
};
Promise.all(Object.keys(sizes).map(load)).then(async ([i, s, t, p]) => {
  pages = p; ix = D.readIndex(i, p.map(x => x.n)); model = D.readModel(s); tok = D.makeTokenizer(t); bm25 = D.makeBM25(p.map(x => x.text)); 
  hire(Math.max(1, Math.min(6, (navigator.hardwareConcurrency || 4) - 2)));
  for (let i = 0; i < 2; i++) await search(D.encode(model, [...tok("warm up").ids, D.END]));      // let the browser compile the hot loops before the first question
  postMessage({ type: "ready", pages });
}).catch(e => postMessage({ type: "error", message: String(e) }));
