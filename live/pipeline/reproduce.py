import json
import numpy as np, torch
from metrics import report, score_matrix
from teacher import vidore_rows
rows, D = vidore_rows(), torch.load("data/vidore.pt")
pick = np.random.default_rng(42).permutation(500)[:100]
pub = json.load(open("data/published.json", encoding="utf-8"))["visual"]
print("same 100 questions:", [rows[i]["query"] for i in pick] == [q["query"] for q in pub["per_query"]])
S = score_matrix([q for _, q in D["queries"]], [p["v"] for p in D["pages"]])
torch.save(S, "data/teacher_scores.pt")
print("published", pub["metrics"]); print("mine, same 100 ", report(S[pick][:, pick], range(100))[0]); print("all 500 pages  ", report(S, range(500))[0])
