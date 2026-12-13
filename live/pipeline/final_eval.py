"""Every number on the page and in the README comes from here. Writes results.json and site/results.html."""
import json, sys
import numpy as np, torch
from bm25 import BM25
from demo_questions import Q
from index import IMAGE, decode, encode, fit
from metrics import boot, report, score_matrix
from student import Student
from teacher import vidore_rows
END = 49279
c = torch.load(sys.argv[1]); net = Student(**c["cfg"]).cuda().eval(); net.load_state_dict(c["state"])
def ask(ids):
    with torch.no_grad(): return net(ids[None].long().cuda())[0].cpu()
out = {}
# 1. ViDoRe DocVQA: 500 test questions, none used in training
V = torch.load("data/vidore.pt", mmap=True); rows = vidore_rows(); pages = [p["v"][p["ids"] == IMAGE] for p in V["pages"]]
x = torch.cat(pages); cut, val = fit(x); small = decode(encode(x, cut), val).split([len(p) for p in pages])
tq = [v for _, v in V["queries"]]; sq = [ask(i) for i, _ in V["queries"]]; pub = json.load(open("data/published.json", encoding="utf-8"))
pick = np.random.default_rng(42).permutation(500)[:100]; nd = {}
for name, q, P in (("teacher", tq, [p["v"] for p in V["pages"]]), ("student", sq, small)):
    S = score_matrix(q, P); a, nd[name] = report(S, range(500)); b, nd[name + "100"] = report(S[pick][:, pick], range(100))
    out[name] = {"pool500": {k: round(float(v), 3) for k, v in a.items()}, "pool100": {k: round(float(v), 3) for k, v in b.items()}}
out["bm25_published_pool100"] = pub["bm25"]["metrics"]; out["visual_published_pool100"] = pub["visual"]["metrics"]
kw = np.array([q["ndcg@5"] for q in pub["bm25"]["per_query"]]); assert [rows[i]["query"] for i in pick] == [q["query"] for q in pub["bm25"]["per_query"]]
out["student_minus_bm25_pool100_ndcg5"] = [round(float(v), 3) for v in boot(nd["student100"], kw)]
out["student_minus_teacher_pool500_ndcg5"] = [round(float(v), 3) for v in boot(nd["student"], nd["teacher"])]
# 2. the demo's own 210 pages, 60 questions
R = json.load(open("data/pages.json", encoding="utf-8")); at = {r["id"]: i for i, r in enumerate(R)}; gold = [[at[g] for g in s.split()] for _, s in Q]
D = [p["v"][p["ids"] == IMAGE] for p in torch.load("data/demo_pages.pt", mmap=True)]; x = torch.cat(D); cut, val = fit(x); D = decode(encode(x, cut), val).split([len(p) for p in D])
dq = torch.load("data/demo_tq.pt"); b = BM25([r["text"] for r in R]); KW = torch.tensor([b.scores(q) for q, _ in Q]); TS = score_matrix([v for _, v in dq], D); SS = score_matrix([ask(i) for i, _ in dq], D)
def rrf(A, B):
    ra, rb = (-A).argsort(1).argsort(1) + 1, (-B).argsort(1).argsort(1) + 1; return 1 / (60 + ra) + torch.where(B > 0, 1 / (60 + rb), 0)
mrr = {}
for name, S in (("keywords", KW), ("teacher", TS), ("student", SS), ("keywords+student", rrf(SS, KW)), ("keywords+teacher", rrf(TS, KW))):
    r = np.array([min(int((s > s[g]).sum()) + 1 if s[g] > 0 else 999 for g in gs) for s, gs in zip(S, gold)]); mrr[name] = np.where(r <= 5, 1 / r, 0)
    out["demo_" + name] = dict(first=int((r == 1).sum()), top5=int((r <= 5).sum()), of=len(Q), mrr=round(float(mrr[name].mean()), 3))
for a, c_ in (("keywords+student", "keywords"), ("keywords+student", "student"), ("student", "teacher")): out[f"demo_mrr {a} minus {c_}"] = [round(float(v), 3) for v in boot(mrr[a], mrr[c_])]
json.dump(out, open("results.json", "w"), indent=1); print(json.dumps(out, indent=1))
