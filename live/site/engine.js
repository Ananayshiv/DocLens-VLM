/* DocLens in the browser: tokenizer, question model, 2-bit late-interaction search, BM25. No libraries. */
(function (root) {
"use strict";
const END = 49152, EXTRA = 10, MAX = 80;

/* ---- byte-level BPE, the tokenizer ColSmol uses ---- */
function makeTokenizer(t) {
  const id = new Map(t.vocab.map((w, i) => [w, i])), rank = new Map(t.merges.map((m, i) => [m, i])), memo = new Map();
  const byte = []; let n = 0;
  for (let b = 0; b < 256; b++) byte[b] = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || b >= 174 ? String.fromCharCode(b) : String.fromCharCode(256 + n++);
  const split = /'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+/gu, enc = new TextEncoder();
  function bpe(w) {
    if (memo.has(w)) return memo.get(w);
    let p = [...w];
    while (p.length > 1) {
      let best = Infinity, at = -1;
      for (let i = 0; i + 1 < p.length; i++) { const r = rank.get(p[i] + " " + p[i + 1]); if (r !== undefined && r < best) { best = r; at = i; } }
      if (at < 0) break;
      const a = p[at], b = p[at + 1], o = [];
      for (let i = 0; i < p.length; i++) if (p[i] === a && p[i + 1] === b) { o.push(a + b); i++; } else o.push(p[i]);
      p = o;
    }
    const r = p.map(x => id.get(x)).filter(x => x !== undefined); memo.set(w, r); return r;
  }
  /* returns ids and, for each, which piece of the typed text it came from */
  return text => {
    const ids = [], from = []; let base = 0;
    for (const chunk of text.split(/(\p{Nd})/u)) {                    // every digit stands alone
      if (!chunk) continue;
      for (const m of chunk.matchAll(split)) {
        for (const i of bpe([...enc.encode(m[0])].map(b => byte[b]).join(""))) { ids.push(i); from.push([base + m.index, base + m.index + m[0].length]); }
      }
      base += chunk.length;
    }
    return { ids, from };
  };
}

/* ---- the 4-layer question model ---- */
function readModel(buf) {
  const n = new DataView(buf).getUint32(0, true), h = JSON.parse(new TextDecoder().decode(new Uint8Array(buf, 4, n))), w = {};
  for (const t of h.tensors) {
    const at = 4 + n + t.at;
    if (!t.q) { w[t.name] = new Float32Array(buf, at, t.shape[0]); continue; }
    const [r, c] = t.shape, s = new Float32Array(buf, at, r), q = new Int8Array(buf, at + 4 * r, r * c);
    if (t.name === "emb.weight") { w.emb = { s, q, c }; continue; }
    const f = new Float32Array(r * c); for (let i = 0; i < r; i++) for (let j = 0; j < c; j++) f[i * c + j] = q[i * c + j] * s[i];
    w[t.name] = f;
  }
  return { cfg: h.cfg, w };
}
function mul(x, T, W, inn, out) {                                      // x [T, inn] times W [out, inn]
  const y = new Float32Array(T * out);
  for (let t = 0; t < T; t++) for (let o = 0; o < out; o++) { let p = 0, q = 0, r = 0, s = 0; const b = o * inn, e = t * inn + inn; for (let a = t * inn, k = b; a < e; a += 4, k += 4) { p += x[a] * W[k]; q += x[a + 1] * W[k + 1]; r += x[a + 2] * W[k + 2]; s += x[a + 3] * W[k + 3]; } y[t * out + o] = p + q + r + s; }
  return y;
}
function rms(x, T, D, g) {
  const y = new Float32Array(T * D);
  for (let t = 0; t < T; t++) { let s = 0; for (let i = 0; i < D; i++) s += x[t * D + i] ** 2; s = 1 / Math.sqrt(s / D + 1e-6); for (let i = 0; i < D; i++) y[t * D + i] = x[t * D + i] * s * g[i]; }
  return y;
}
function encode(m, ids) {
  const { d: D, emb: E, layers, heads: H } = m.cfg, w = m.w, T = ids.length, K = D / H, e = new Float32Array(T * E);
  for (let t = 0; t < T; t++) for (let i = 0; i < E; i++) e[t * E + i] = w.emb.q[ids[t] * E + i] * w.emb.s[ids[t]];
  let x = mul(e, T, w["proj.weight"], E, D);
  for (let i = 0; i < T * D; i++) x[i] += w["pos.weight"][i];
  for (let l = 0; l < layers; l++) {
    const p = `blocks.${l}.`, qkv = mul(rms(x, T, D, w[p + "n1.weight"]), T, w[p + "qkv.weight"], D, 3 * D), a = new Float32Array(T * D), sc = new Float32Array(T);
    for (let h = 0; h < H; h++) for (let t = 0; t < T; t++) {
      let hi = -Infinity, sum = 0; const q = t * 3 * D + h * K;
      for (let u = 0; u <= t; u++) { let s = 0; const k = u * 3 * D + D + h * K; for (let i = 0; i < K; i++) s += qkv[q + i] * qkv[k + i]; sc[u] = s / Math.sqrt(K); if (sc[u] > hi) hi = sc[u]; }
      for (let u = 0; u <= t; u++) sum += sc[u] = Math.exp(sc[u] - hi);
      for (let u = 0; u <= t; u++) { const v = u * 3 * D + 2 * D + h * K, f = sc[u] / sum; for (let i = 0; i < K; i++) a[t * D + h * K + i] += f * qkv[v + i]; }
    }
    const o = mul(a, T, w[p + "out.weight"], D, D); for (let i = 0; i < x.length; i++) x[i] += o[i];
    const u = mul(rms(x, T, D, w[p + "n2.weight"]), T, w[p + "up.weight"], D, 3 * D); for (let i = 0; i < u.length; i++) u[i] = u[i] / (1 + Math.exp(-u[i]));
    const v = mul(u, T, w[p + "down.weight"], 3 * D, D); for (let i = 0; i < x.length; i++) x[i] += v[i];
  }
  const z = mul(rms(x, T, D, w["norm.weight"]), T, w["head.weight"], D, 128);
  for (let t = 0; t < T; t++) { let s = 0; for (let i = 0; i < 128; i++) s += z[t * 128 + i] ** 2; s = 1 / Math.sqrt(s); for (let i = 0; i < 128; i++) z[t * 128 + i] *= s; }
  return z;
}

/* ---- late interaction over a 2-bit index: 32 table lookups replace 128 multiplications ---- */
function readIndex(buf, counts) {
  const val = new Float32Array(buf, 0, 512), code = new Uint8Array(buf, 2048), N = code.length / 32, inv = new Float32Array(N), sq = new Float32Array(32 * 256);
  for (let b = 0; b < 32; b++) for (let c = 0; c < 256; c++) for (let j = 0; j < 4; j++) sq[b * 256 + c] += val[(c >> 2 * j & 3) * 128 + b * 4 + j] ** 2;
  for (let i = 0; i < N; i++) { let s = 0; for (let b = 0; b < 32; b++) s += sq[b * 256 + code[i * 32 + b]]; inv[i] = 1 / Math.sqrt(s); }
  const start = [0]; for (const c of counts) start.push(start[start.length - 1] + c);
  return { val, code, inv, start, N };
}
function table(ix, q, t) {
  const L = new Float32Array(32 * 256);
  for (let b = 0; b < 32; b++) for (let c = 0; c < 256; c++) { let s = 0; for (let j = 0; j < 4; j++) s += q[t * 128 + b * 4 + j] * ix.val[(c >> 2 * j & 3) * 128 + b * 4 + j]; L[b * 256 + c] = s; }
  return L;
}
function sims(ix, L, from, to, out) {
  const { code, inv } = ix;
  for (let i = from, k = from * 32, o = 0; i < to; i++, o++) {
    let s = 0; for (let b = 0; b < 8192; b += 1024, k += 4) s += L[b + code[k]] + L[b + 256 + code[k + 1]] + L[b + 512 + code[k + 2]] + L[b + 768 + code[k + 3]];
    out[o] = s * inv[i];
  }
}
/* best [T, pages]: for each question token, its best match on every page. A page's score is the column sum. */
function search(ix, q) {
  const T = q.length / 128, P = ix.start.length - 1, best = new Float32Array(T * P), score = new Float32Array(P), buf = new Float32Array(ix.N);
  for (let t = 0; t < T; t++) {
    sims(ix, table(ix, q, t), 0, ix.N, buf);
    for (let p = 0; p < P; p++) { let m = -2; for (let i = ix.start[p]; i < ix.start[p + 1]; i++) if (buf[i] > m) m = buf[i]; best[t * P + p] = m; score[p] += m; }
  }
  return { score, best };
}
/* similarity of every question token with every patch of one page, as [T, rows*8, cols*8]; the last 64 tokens are a thumbnail and are skipped */
function heat(ix, q, p, grid) {
  const T = q.length / 128, [R, C] = grid, W = C * 8, H = R * 8, out = new Float32Array(T * W * H), n = ix.start[p + 1] - ix.start[p], buf = new Float32Array(n);
  for (let t = 0; t < T; t++) {
    sims(ix, table(ix, q, t), ix.start[p], ix.start[p + 1], buf);
    for (let r = 0; r < R; r++) for (let c = 0; c < C; c++) for (let k = 0; k < 64; k++) out[t * W * H + (r * 8 + (k >> 3)) * W + c * 8 + (k & 7)] = buf[(r * C + c) * 64 + k];
  }
  return { w: W, h: H, data: out };
}

/* the stored vectors of some patches, to use a piece of a page as the question */
function patches(ix, p, list) {
  const q = new Float32Array(list.length * 128);
  list.forEach((k, t) => { const i = ix.start[p] + k; for (let d = 0; d < 128; d++) q[t * 128 + d] = ix.val[(ix.code[i * 32 + (d >> 2)] >> 2 * (d & 3) & 3) * 128 + d] * ix.inv[i]; });
  return q;
}

/* ---- keyword search, the baseline ---- */
const STOP = new Set("a an and are as at be by did do does for from had has have how i in is it its my of on or the that this to was were what when where which who why will with".split(" "));
const words = s => (s.toLowerCase().match(/[a-z0-9]+/g) || []).filter(w => !STOP.has(w));
function makeBM25(texts) {
  const docs = texts.map(t => { const c = new Map(); for (const w of words(t)) c.set(w, (c.get(w) || 0) + 1); let n = 0; for (const v of c.values()) n += v; return { c, n }; });
  const avg = docs.reduce((s, d) => s + d.n, 0) / docs.length, df = new Map(); for (const d of docs) for (const w of d.c.keys()) df.set(w, (df.get(w) || 0) + 1);
  return q => { const ws = words(q); return docs.map(d => { let s = 0; for (const w of ws) { const f = d.c.get(w); if (f) s += Math.log(1 + (docs.length - df.get(w) + .5) / (df.get(w) + .5)) * f * 2.2 / (f + 1.2 * (.25 + .75 * d.n / avg)); } return s; }); };
}
/* reciprocal rank fusion: 1/(60 + rank) from each list that has the page */
function ranks(score, zero) { const o = [...score.keys()].sort((a, b) => score[b] - score[a]), r = new Array(score.length).fill(0); o.forEach((p, k) => { if (!zero || score[p] > 0) r[p] = k + 1; }); return r; }
function fuse(a, b) { return a.map((x, i) => (x ? 1 / (60 + x) : 0) + (b[i] ? 1 / (60 + b[i]) : 0)); }
root.DocLens = { ranks, fuse, makeTokenizer, readModel, encode, readIndex, search, heat, patches, makeBM25, words, END, EXTRA, MAX };
})(typeof self !== "undefined" ? self : globalThis);
