"""Distil the question side of ColSmol-500M. ViDoRe test questions were removed from the training text."""
from fullspeed import full_speed; full_speed()
import argparse, math, os, time
import torch
import torch.nn.functional as F
from metrics import report, score_matrix
from student import Student
from teacher import Teacher

a = argparse.ArgumentParser(); a.add_argument("--steps", type=int, default=16000); a.add_argument("--batch", type=int, default=256)
a.add_argument("--lr", type=float, default=1.5e-3); a.add_argument("--d", type=int, default=256); a.add_argument("--layers", type=int, default=4)
a.add_argument("--out", default="data/student.pt"); a = a.parse_args()
torch.manual_seed(0); dev = "cuda"
D = torch.load("data/train_q.pt", mmap=True); lens = D["lens"].long().clone(); start = torch.cat([torch.zeros(1).long(), lens.cumsum(0)[:-1]])
ids, vecs = D["ids"].to(dev).long(), D["vecs"].to(dev); del D                                # 0.8 GB on the GPU, so RAM stays free
L = 64; ok = (lens <= L).nonzero()[:, 0]; val, train = ok[:2000], ok[2000:]                  # the file is already shuffled
try: E = torch.load("data/teacher_emb.pt")
except FileNotFoundError:
    t = Teacher("cpu"); E = t.model.get_input_embeddings().weight.detach().float(); torch.save(E, "data/teacher_emb.pt"); del t
net = Student(len(E), d=a.d, layers=a.layers).to(dev)
c = E - E.mean(0); _, _, V = torch.linalg.svd(c[:20000].to(dev), full_matrices=False)       # start from the teacher's word meanings
e = c.to(dev) @ V[:128].T; net.emb.weight.data.copy_(e / e.std())
print("params", sum(p.numel() for p in net.parameters()) / 1e6, "M, without the word table", sum(p.numel() for n, p in net.named_parameters() if n != "emb.weight") / 1e6, flush=True)

def batch(rows):
    n = lens[rows]; T = int(n.max()); j = torch.arange(T, device=dev)[None]; keep = j < n[:, None].to(dev)
    at = (start[rows][:, None].to(dev) + j).clamp(max=len(ids) - 1)
    return ids[at].masked_fill(~keep, 0), vecs[at].float(), keep

def encode(qs):
    net.eval(); out = []
    with torch.no_grad():
        for x in qs: out.append(net(x[None].to(dev))[0])
    net.train(); return out
def valid():
    net.eval()
    with torch.no_grad():
        s = [((net(x) * y).sum(-1)[m]).cpu() for x, y, m in (batch(val[k:k + 250]) for k in range(0, 2000, 250))]
    net.train(); return torch.cat(s).mean().item()

dec = [p for n, p in net.named_parameters() if p.ndim == 2 and "emb" not in n and "pos" not in n]; nod = [p for n, p in net.named_parameters() if not (p.ndim == 2 and "emb" not in n and "pos" not in n)]
opt = torch.optim.AdamW([dict(params=dec, weight_decay=.01), dict(params=nod, weight_decay=0)], lr=a.lr, betas=(.9, .98))
def lr_at(i):                                                                               # warm up, hold, then wind down to zero
    h = .44 * a.steps; return a.lr * (min(1, i / 1000) if i < h else .5 + .5 * math.cos(math.pi * (i - h) / (a.steps - h)))
buckets = train[lens[train].argsort(stable=True)]; t0 = time.time()
first, ck = 1, a.out + ".resume"
if os.path.exists(ck):
    z = torch.load(ck); net.load_state_dict(z["net"]); opt.load_state_dict(z["opt"]); first = z["step"] + 1; print("resumed at", first, flush=True); del z
for step in range(first, a.steps + 1):
    for g in opt.param_groups: g["lr"] = lr_at(step)
    k = int(torch.randint(0, len(buckets) - a.batch * 8, (1,))); rows = buckets[k:k + a.batch * 8][torch.randperm(a.batch * 8)[:a.batch]]
    x, y, m = batch(rows)
    z = net(x)
    loss = (1 - (z * y).sum(-1))[m].mean()
    opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step()
    if step % 1000 == 0: print(f"{step} loss {loss.item():.4f} held-out cosine {valid():.4f} {time.time() - t0:.0f}s", flush=True)
    if step % 1000 == 0: torch.save(dict(net=net.state_dict(), opt=opt.state_dict(), step=step), ck + "t"); os.replace(ck + "t", ck)
    if step % 8000 == 0 or step == a.steps: torch.save(dict(cfg=net.cfg, state=net.state_dict()), a.out)
vd = torch.load("data/vidore.pt", mmap=True); qi = [x.long() for x, _ in vd["queries"]]
S = score_matrix(encode(qi), [p["v"] for p in vd["pages"]])                                  # the test set is scored once, at the end
print("student on 500 test pages", report(S, range(500))[0])
