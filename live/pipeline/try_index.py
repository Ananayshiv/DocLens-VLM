"""What does compressing the page vectors cost? Measured by search accuracy with the teacher's question vectors."""
import torch
from compress import decode, fit
from metrics import report, score_matrix
D = torch.load("data/vidore.pt", mmap=True); IMG = 49190
q = [v for _, v in D["queries"]]; V = [p["v"] for p in D["pages"]]; I = [p["ids"] for p in D["pages"]]
show = lambda n, P: print(f"{n:34}", {k: round(float(v), 3) for k, v in report(score_matrix(q, P), range(500))[0].items()}, flush=True)
show("all tokens, 16 bit", V); show("image tokens only", [v[i == IMG] for v, i in zip(V, I)])
L = [len(v) for v in V]; x = torch.cat(V)
def bits(b):
    s = x.float(); cut = torch.quantile(s[torch.randperm(len(s))[:100000]], torch.linspace(0, 1, 2 ** b + 1)[1:-1], dim=0); out = []
    for c in s.split(100000):
        code = sum((c > t).int() for t in cut); out.append(code)
    code = torch.cat(out); m = torch.stack([torch.stack([s[:200000, d][code[:200000, d] == k].mean() for d in range(128)]) for k in range(2 ** b)])
    return torch.nn.functional.normalize(torch.gather(m, 0, code.long()), dim=1)
for b in (1, 2, 4): show(f"{b} bit per value, {len(x) / 500 * 210 * 16 * b / 1e6:.0f} MB for 210 pages", bits(b).split(L))
