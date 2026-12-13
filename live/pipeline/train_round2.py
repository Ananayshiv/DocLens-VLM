"""Second stage: start from stage one, add phrases, and also match the teacher's page rankings on a bank of unrelated pages."""
from fullspeed import full_speed; full_speed()
import argparse, math, os, time
import torch
import torch.nn.functional as F
from student import Student
a = argparse.ArgumentParser(); a.add_argument("--steps", type=int, default=16000); a.add_argument("--lr", type=float, default=1e-3); a.add_argument("--w", type=float, default=.15); a = a.parse_args()
torch.manual_seed(1); dev = "cuda"; B = 192
A, P = torch.load("data/train_q.pt", mmap=True), torch.load("data/train_p.pt", mmap=True); split = len(A["lens"])
lens = torch.cat([A["lens"], P["lens"]]).long(); ids = torch.cat([A["ids"], P["ids"]]).to(dev).long(); vecs = torch.cat([A["vecs"].to(dev), P["vecs"].to(dev)]); del A, P
start = torch.cat([torch.zeros(1).long(), lens.cumsum(0)[:-1]]); bank = torch.load("data/bank.pt").to(dev).float(); hold, bank = bank[:40], bank[40:]
ok = (lens <= 64).nonzero()[:, 0]; qs, ps = ok[ok < split], ok[ok >= split]; vq, qs, vp, ps = qs[:2000], qs[2000:], ps[:2000], ps[2000:]
qs, ps = (x[lens[x].argsort(stable=True)] for x in (qs, ps))
def batch(rows):
    n = lens[rows].to(dev); T = int(n.max()); j = torch.arange(T, device=dev)[None]; keep = j < n[:, None]; at = (start[rows].to(dev)[:, None] + j).clamp(max=len(ids) - 1)
    return ids[at].masked_fill(~keep, 0), vecs[at].float(), keep
def pages(v, keep, b):                                                     # MaxSim of every question with every bank page
    return (v @ b.flatten(0, 1).T).view(*v.shape[:2], len(b), -1).amax(-1).masked_fill(~keep[..., None], 0).sum(1)
ck = "data/student2.resume"; net = None
z = torch.load("data/student.pt.resume"); cfg = torch.load("data/student8k.pt", map_location="cpu")["cfg"]; net = Student(**cfg).to(dev); net.load_state_dict(z["net"])
opt = torch.optim.AdamW(net.parameters(), lr=a.lr, betas=(.9, .98), weight_decay=0); first = 1
if os.path.exists(ck): z = torch.load(ck); net.load_state_dict(z["net"]); opt.load_state_dict(z["opt"]); first = z["step"] + 1; print("resumed at", first)
del z
def valid():
    net.eval(); r = []
    with torch.no_grad():
        for v in (vq, vp):
            c, top = [], []
            for k in range(0, 2000, 200):
                x, y, m = batch(v[k:k + 200]); s = net(x); c.append((s * y).sum(-1)[m]); top.append((pages(s, m, hold).argmax(1) == pages(y, m, hold).argmax(1)).float())
            r += [torch.cat(c).mean().item(), torch.cat(top).mean().item()]
    net.train(); return "questions: cosine %.4f, same top page %.3f | phrases: cosine %.4f, same top page %.3f" % tuple(r)
if first == 1: print(0, valid(), flush=True)
t0 = time.time()
for step in range(first, a.steps + 1):
    for g in opt.param_groups: g["lr"] = a.lr * min(1, step / 500) * (.5 + .5 * math.cos(math.pi * step / a.steps))
    S = qs if step % 2 else ps; k = int(torch.randint(0, len(S) - B * 8, (1,))); x, y, m = batch(S[k:k + B * 8][torch.randperm(B * 8)[:B]])
    s = net(x); b = bank[torch.randint(0, len(bank), (24,), device=dev)][:, torch.randperm(512, device=dev)[:256]]
    with torch.no_grad(): want = pages(y, m, b); tau = want.std(1, keepdim=True) / 2; want = want / tau
    rank = F.kl_div((pages(s, m, b) / tau).log_softmax(1), want.softmax(1), reduction="batchmean")
    loss = (1 - (s * y).sum(-1))[m].mean() + a.w * rank
    opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step()
    if step % 1000 == 0: print(step, valid(), f"rank loss {rank.item():.3f} {time.time() - t0:.0f}s", flush=True); torch.save(dict(net=net.state_dict(), opt=opt.state_dict(), step=step), ck + "t"); os.replace(ck + "t", ck)
torch.save(dict(cfg=net.cfg, state=net.state_dict()), "data/student2.pt"); print("saved")
