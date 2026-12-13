"""Writes everything the web page loads: index.bin, student.bin, tokenizer.json, pages.json. Also parity.json for the JS test."""
import glob, json, sys
from pathlib import Path
import numpy as np, torch
from tokenizers import Tokenizer
from index import *
from student import Student
out = Path("site/data"); rows = json.load(open("data/pages.json", encoding="utf-8")); P = torch.load("data/demo_pages.pt", mmap=True)
assert [r["id"] for r in rows] == [p["id"] for p in P]
X = [p["v"][p["ids"] == IMAGE] for p in P]; x = torch.cat(X); cut, val = fit(x); code = encode(x, cut)
head = val.numpy().astype("<f4").tobytes(); (out / "index.bin").write_bytes(head + pack(code).numpy().tobytes())
src = glob.glob("hf/hub/models--vidore--colSmol-500M/snapshots/*/tokenizer.json")[0]; tj = json.load(open(src, encoding="utf-8"))
vocab = sorted(tj["model"]["vocab"].items(), key=lambda kv: kv[1]); merges = [m if isinstance(m, str) else " ".join(m) for m in tj["model"]["merges"]]
assert [i for _, i in vocab] == list(range(49152))
json.dump(dict(vocab=[w for w, _ in vocab], merges=merges), open(out / "tokenizer.json", "w", encoding="utf-8"), ensure_ascii=False, separators=(",", ":"))

ck = torch.load(sys.argv[1], map_location="cpu"); net = Student(**ck["cfg"]); net.load_state_dict(ck["state"]); net.eval()
names, blob, at = [], [], 0
END = 49279                                                     # <end_of_utterance>: the ten extra tokens ColSmol adds to every question
for n, w in net.state_dict().items():
    if n == "emb.weight": w = torch.cat([w[:49152], w[END:END + 1]])     # ordinary words plus that one special token, now id 49152
    s = (w.abs().amax(-1, keepdim=True) / 127).clamp(min=1e-8) if w.ndim == 2 else None
    q = (w / s).round().to(torch.int8) if s is not None else None
    b = (s.numpy().astype("<f4").tobytes() + q.numpy().tobytes()) if s is not None else w.numpy().astype("<f4").tobytes()
    b += b"\0" * (-len(b) % 4); names.append(dict(name=n, shape=list(w.shape), at=at, q=s is not None)); blob.append(b); at += len(b)
    net.state_dict()[n][: 49152 if n == "emb.weight" else None].copy_((q * s if s is not None else w)[: 49152 if n == "emb.weight" else None])
    if n == "emb.weight": net.state_dict()[n][END].copy_((q * s)[49152])
h = json.dumps(dict(cfg=ck["cfg"], tensors=names)).encode(); h += b" " * (-len(h) % 4)
(out / "student.bin").write_bytes(len(h).to_bytes(4, "little") + h + b"".join(blob))
keep = [dict(id=r["id"], doc=r["doc"], title=r["title"], year=r["year"], source=r["source"], page=r["page"], ar=round(r["w"] / r["h"], 4), grid=P[i]["grid"], n=len(X[i]), text=" ".join(r["text"].replace("�", " ").split())) for i, r in enumerate(rows)]
json.dump(keep, open(out / "pages.json", "w", encoding="utf-8"), ensure_ascii=False, separators=(",", ":"))

from demo_questions import Q
tok = Tokenizer.from_file(src); texts = [q for q, _ in Q] + ["What's  the CO2 level in 2050?", "naïve café – 100% ₹500", "", "a", "don't WON'T they'll", "यह क्या है?", "  leading space", "x"*60]
texts += [r for r in json.load(open("data/published.json", encoding="utf-8"))["visual"]["per_query"] and [p["query"] for p in json.load(open("data/published.json", encoding="utf-8"))["visual"]["per_query"]]]
D = decode(code, val).split([len(v) for v in X]); par = []
for t in texts:
    ids = tok.encode(t, add_special_tokens=False).ids + [END] * 10
    with torch.no_grad(): v = net(torch.tensor([ids[:80]]))[0] if len(ids) <= 80 else None
    s = [(v @ d.T).amax(1).sum().item() for d in D] if v is not None and len(par) < 60 else None
    par.append(dict(text=t, ids=ids, first=v[0].tolist() if v is not None else None, last=v[-1].tolist() if v is not None else None, scores=s))
json.dump(par, open("data/parity.json", "w", encoding="utf-8"))
print({f.name: round(f.stat().st_size / 1e6, 2) for f in out.iterdir()})
