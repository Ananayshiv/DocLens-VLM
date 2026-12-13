"""Question text only: reads one parquet column over HTTP instead of downloading 53 GB of page images."""
import json, concurrent.futures as cf
import fsspec, pyarrow.parquet as pq, requests
R = "vidore/colpali_train_set"
files = [f["path"] for f in requests.get(f"https://huggingface.co/api/datasets/{R}/tree/main/data").json() if "train" in f["path"]]
def one(p):
    for k in range(4):
        try:
            with fsspec.open(f"https://huggingface.co/datasets/{R}/resolve/main/{p}", block_size=2**20, cache_type="readahead").open() as f:
                pf = pq.ParquetFile(f)
                cols = [c for c in ("query", "source") if c in pf.schema_arrow.names]
                return pf.read(columns=cols).to_pylist()
        except Exception as e: err = e
    print("failed", p, err); return []
rows = []
with cf.ThreadPoolExecutor(8) as ex:
    for i, r in enumerate(ex.map(one, files)):
        rows += r
        if i % 20 == 0: print(i, len(rows), flush=True)
json.dump(rows, open("data/train_queries.json", "w", encoding="utf-8"))
from collections import Counter
print(len(rows), Counter(r.get("source") for r in rows), len({r["query"] for r in rows}))
for r in rows[::20000]: print(r)
