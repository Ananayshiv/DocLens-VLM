"""Extra training text (short phrases) and a bank of pages to practise ranking on. None of the 210 demo pages,
the 60 demo questions or the ViDoRe pages are used."""
from fullspeed import full_speed; full_speed()
import json, os, random, re, time
import pypdfium2 as pdfium, torch
from teacher import Teacher, vidore_rows
from demo_questions import Q
R = random.Random(1); demo = {r["id"] for r in json.load(open("data/pages.json", encoding="utf-8"))}
banned = {q.lower() for q, _ in Q} | {r["query"].strip().lower() for r in vidore_rows()}
pool, texts = [], []
for name in "apollo11 challenger minerals energy faa_flight faa_instr faa_weather tax".split():
    d = pdfium.PdfDocument(f"pdf/{name}.pdf"); free = [i for i in range(4, len(d)) if f"{name}-{i + 1}" not in demo]
    texts += [d[i].get_textpage().get_text_range() for i in free]; pool += [(name, i) for i in R.sample(free, min(45, len(free)))]
t, t0 = Teacher(), time.time()
if not os.path.exists("data/train_p.pt"):
    qs = json.load(open("data/train_queries.json", encoding="utf-8")); qs = [r["query"] for r in qs if r["query"]]
    clean = lambda s: " ".join(re.sub(r"[^\w\s,.%$'\-/()]", " ", s).split())
    out = set()
    lead = re.compile(r"^(what|which|how|who|when|where|why|is|are|does|do|did|was|were|can|in|according to)\b( (is|are|was|were|does|do|did|many|much|the|a|an|of|type|kind))*\s+", re.I)
    for q in R.sample(qs, 45000):                                              # a question with its question words removed
        s = lead.sub("", q.split("\n")[0]).rstrip("?. "); w = s.split()
        if len(w) >= 2: out.add(" ".join(w[:R.randint(2, 9)]).lower() if R.random() < .6 else s)
    full = [clean(t).split() for t in texts]; full = [w for w in full if len(w) > 30]
    while len(out) < 80000:                                                    # short spans of text from other pages of the same documents
        w = R.choice(full); n = R.randint(2, 9); k = R.randrange(len(w) - n); s = " ".join(w[k:k + n]); s = s.lower() if R.random() < .5 else s
        if sum(len(x) > 3 for x in w[k:k + n]) >= 2: out.add(s)
    out = [s for s in sorted(out) if s.lower() not in banned]; R.shuffle(out); t0 = time.time()
    lens = [len(x) for x in t.tok(out)["input_ids"]]; order = sorted(range(len(out)), key=lambda i: lens[i]); res = [None] * len(out)
    for k in range(0, len(order), 256):
        idx = order[k:k + 256]
        for i, (a, v) in zip(idx, t.queries([out[i] for i in idx])): res[i] = (a.int(), v.half())
        if k % 25600 == 0: print("phrases", k, round(time.time() - t0), "s", flush=True)
    torch.save(dict(ids=torch.cat([a for a, _ in res]), vecs=torch.cat([v for _, v in res]), lens=torch.tensor([len(a) for a, _ in res])), "data/train_p.pt"); print(len(out), out[:8])
    del res; torch.cuda.empty_cache()
bank = []
for j, (name, i) in enumerate(pool):
    d = pdfium.PdfDocument(f"pdf/{name}.pdf"); v, ids, _ = t.page(d[i].render(scale=1600 / d[i].get_height()).to_pil().convert("RGB")); v = v[ids == 49190]
    bank.append(v[torch.randperm(len(v))[:512]].half())
    if j % 50 == 0: print("pages", j, len(pool), round(time.time() - t0), "s", flush=True)
bank = [b for b in bank if len(b) == 512]; torch.save(torch.stack(bank), "data/bank.pt"); print("bank", len(bank))
