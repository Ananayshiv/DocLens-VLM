import json, sys
import numpy as np, torch
from bm25 import BM25
from demo_questions import Q
from metrics import boot, score_matrix
from student import Student
rows = json.load(open("data/pages.json", encoding="utf-8")); at = {r["id"]: i for i, r in enumerate(rows)}
gold = [[at[g] for g in g_.split()] for _, g_ in Q]; qs = [q for q, _ in Q]; P = [p["v"] for p in torch.load("data/demo_pages.pt")]
def rep(S):
    r = np.array([min(int((s > s[g]).sum()) + 1 + int((s[g] <= 0)) * 999 for g in gs) for s, gs in zip(S, gold)]); return r, dict(top1=(r == 1).mean().round(3), top5=(r <= 5).mean().round(3), mrr=np.where(r<=5, 1/r, 0).mean().round(3))
b = BM25([r["text"] for r in rows]); R = {"keywords": rep(torch.tensor([b.scores(q) for q in qs]))}
tq = torch.load("data/demo_tq.pt"); R["ColSmol-500M"] = rep(score_matrix([v for _, v in tq], P))
c = torch.load(sys.argv[1] if len(sys.argv) > 1 else "data/student.pt"); net = Student(**c["cfg"]).cuda().eval(); net.load_state_dict(c["state"])
with torch.no_grad(): sq = [net(i[None].long().cuda())[0].cpu() for i, _ in tq]
SS = score_matrix(sq, P); R["student"] = rep(SS); KW = torch.tensor([b.scores(q) for q in qs]); TS = score_matrix([v for _, v in tq], P)
def rrf(A, B):                                                       # equal weights, k = 60, the same untuned rule as the published benchmark
    ra, rb = (-A).argsort(1).argsort(1) + 1, (-B).argsort(1).argsort(1) + 1; return 1 / (60 + ra) + torch.where(B > 0, 1 / (60 + rb), 0)
R["keywords + student"] = rep(rrf(SS, KW)); R["keywords + ColSmol"] = rep(rrf(TS, KW))
m = lambda k: np.where(R[k][0] <= 5, 1 / R[k][0], 0)
for a, c_ in (("keywords + student", "keywords"), ("keywords + student", "student"), ("student", "ColSmol-500M")): print(a, "minus", c_, "MRR %+.3f [%+.3f, %+.3f]" % boot(m(a), m(c_)))
for k, (r, m) in R.items(): print(k, m)
for i, q in enumerate(qs):
    if max(R[k][0][i] for k in R) > 1: print({k: int(R[k][0][i]) for k in R}, q)
