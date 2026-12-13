"""2-bit page index. Each dimension keeps 4 possible values; a token is 128 two-bit codes = 32 bytes."""
import torch
IMAGE = 49190      # id of the <image> token; other page tokens are fixed prompt text and add nothing

def fit(x):
    s = x[torch.randperm(len(x), generator=torch.Generator().manual_seed(0))[:100000]].float()
    cut = torch.quantile(s, torch.tensor([.25, .5, .75]), dim=0)
    code = encode(s, cut)
    return cut, torch.stack([torch.stack([s[:, d][code[:, d] == k].mean() for d in range(128)]) for k in range(4)])

def encode(x, cut):
    return torch.cat([sum((c.float() > t).to(torch.uint8) for t in cut) for c in x.split(100000)])

def decode(code, val):
    return torch.nn.functional.normalize(torch.gather(val, 0, code.long()), dim=1)

def pack(code):
    c = code.view(len(code), 32, 4); return c[..., 0] | c[..., 1] << 2 | c[..., 2] << 4 | c[..., 3] << 6
