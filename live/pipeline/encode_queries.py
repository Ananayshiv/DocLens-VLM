"""Teacher vectors for ~110K training questions. Saved as one flat half-precision array."""
from fullspeed import full_speed; full_speed()
import json, random, time
import torch
from teacher import Teacher, vidore_rows

test = {r["query"].strip().lower() for r in vidore_rows()}
qs = sorted({r["query"].strip() for r in json.load(open("data/train_queries.json", encoding="utf-8")) if r["query"]})
n0 = len(qs); qs = [q for q in qs if q.lower() not in test and 2 <= len(q.split()) <= 40]
random.Random(0).shuffle(qs)
t = Teacher(); lens = [len(x) for x in t.tok(qs)["input_ids"]]
order = sorted(range(len(qs)), key=lambda i: lens[i])
out, t0 = [None] * len(qs), time.time()
for k in range(0, len(order), 128):
    idx = order[k:k + 128]
    for i, (a, v) in zip(idx, t.queries([qs[i] for i in idx])): out[i] = (a.int(), v.half())
    if k % 12800 == 0: print(k, len(order), round(time.time() - t0), "s", flush=True)
torch.save(dict(texts=qs, ids=torch.cat([a for a, _ in out]), vecs=torch.cat([v for _, v in out]),
                lens=torch.tensor([len(a) for a, _ in out])), "data/train_q.pt")
print("removed", n0 - len(qs), "kept", len(qs), "tokens", sum(len(a) for a, _ in out))
