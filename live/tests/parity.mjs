// The browser code must give the same tokens, vectors and page scores as PyTorch.
import fs from "node:fs"; import "../site/engine.js";
const D = globalThis.DocLens, dir = new URL("../site/data/", import.meta.url), raw = f => { const b = fs.readFileSync(new URL(f, dir)); return b.buffer.slice(b.byteOffset, b.byteOffset + b.length); }, js = f => JSON.parse(fs.readFileSync(new URL(f, dir)));
const par = JSON.parse(fs.readFileSync(process.argv[2] || new URL("parity.json", import.meta.url))), tok = D.makeTokenizer(js("tokenizer.json")), m = D.readModel(raw("student.bin")), pages = js("pages.json"), ix = D.readIndex(raw("index.bin"), pages.map(p => p.n));
let bad = 0, dv = 0, ds = 0, top = 0, n = 0, te = 0, ts = 0;
for (const p of par) {
  const ids = [...tok(p.text).ids, ...Array(D.EXTRA).fill(D.END)], want = p.ids.map(i => i === 49279 ? D.END : i);
  if (ids.join() !== want.join()) { bad++; console.log("tokens differ:", JSON.stringify(p.text), ids.slice(0, 12), want.slice(0, 12)); continue; }
  if (!p.first) continue;
  let t = performance.now(); const q = D.encode(m, ids); te += performance.now() - t;
  p.first.forEach((v, i) => dv = Math.max(dv, Math.abs(v - q[i]))); p.last.forEach((v, i) => dv = Math.max(dv, Math.abs(v - q[q.length - 128 + i])));
  if (!p.scores) continue;
  t = performance.now(); const { score } = D.search(ix, q); ts += performance.now() - t; n++;
  p.scores.forEach((v, i) => ds = Math.max(ds, Math.abs(v - score[i])));
  top += p.scores.indexOf(Math.max(...p.scores)) === score.indexOf(Math.max(...score));
}
console.log(`${par.length} texts, ${bad} with different tokens | largest vector difference ${dv.toExponential(1)} | largest score difference ${ds.toExponential(1)} | same top page ${top}/${n} | encode ${(te / par.length).toFixed(1)} ms, search ${(ts / n).toFixed(0)} ms`);
process.exit(bad || dv > 1e-3 || ds > 1e-2 || top !== n ? 1 : 0);
