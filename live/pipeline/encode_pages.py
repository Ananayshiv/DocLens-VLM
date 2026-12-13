"""Teacher vectors for the demo pages."""
from fullspeed import full_speed; full_speed()
import json
import torch
from PIL import Image
from teacher import Teacher
t, rows, out = Teacher(), json.load(open("data/pages.json", encoding="utf-8")), []
for i, r in enumerate(rows):
    v, ids, grid = t.page(Image.open(f"data/png/{r['id']}.png"))
    out.append(dict(id=r["id"], v=v.half(), ids=ids, grid=grid))
    if i % 50 == 0: print(i, v.shape, grid, flush=True)
torch.save(out, "data/demo_pages.pt"); print("pages done")
