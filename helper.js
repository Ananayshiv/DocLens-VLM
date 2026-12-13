importScripts("engine.js" + self.location.search);
let ix = null;
onmessage = e => { if (e.data.buf) ix = DocLens.readIndex(e.data.buf, e.data.counts); else postMessage(DocLens.search(ix, e.data.q).score); };
