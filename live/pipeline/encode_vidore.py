import time
from fullspeed import full_speed; full_speed()
import torch
from teacher import Teacher, open_image, vidore_rows
t, rows, out = Teacher(), vidore_rows(), []
t0 = time.time()
for i, r in enumerate(rows):
    v, ids, grid = t.page(open_image(r))
    out.append(dict(v=v.half(), ids=ids, grid=grid))
    if i % 50 == 0: print(i, v.shape, grid, round(time.time() - t0), "s", round(torch.cuda.max_memory_allocated() / 1e9, 2), "GB", flush=True)
q = [t.queries([r["query"]])[0] for r in rows]
torch.save(dict(pages=out, queries=[(a, b.half()) for a, b in q]), "data/vidore.pt")
print("done", q[0][0].tolist(), t.tok.convert_ids_to_tokens(q[0][0].tolist()))
