import numpy as np
import torch

def score_matrix(queries, pages, device="cuda"):
    """MaxSim of every question with every page. Returns [Q, P]."""
    q = torch.cat(list(queries)).to(device).float()
    owner = torch.repeat_interleave(torch.arange(len(queries)), torch.tensor([len(x) for x in queries])).to(device)
    out = []
    for p in pages:
        best = (q @ p.to(device).float().T).amax(1)
        out.append(torch.zeros(len(queries), device=device).index_add_(0, owner, best).cpu())
    return torch.stack(out, 1)

def report(S, gold):
    """Same definitions as the published benchmark: one relevant page, metrics cut at 5."""
    gold = torch.as_tensor(gold)
    rank = (S > S[torch.arange(len(S)), gold][:, None]).sum(1).numpy() + 1
    nd = np.where(rank <= 5, 1 / np.log2(rank + 1), 0)
    return dict(ndcg5=nd.mean(), recall5=(rank <= 5).mean(), top1=(rank == 1).mean(), mrr=np.where(rank <= 5, 1 / rank, 0).mean()), nd

def boot(a, b, n=5000):
    d = a - b; r = np.random.default_rng(0)
    return d.mean(), *np.percentile(d[r.integers(0, len(d), (n, len(d)))].mean(1), [2.5, 97.5])
