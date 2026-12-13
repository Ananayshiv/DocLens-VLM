"""ColSmol-500M wrapper: page image -> token vectors + where each token sits on the page; question -> token vectors."""
import glob
import io
import re

import torch
from PIL import Image, ImageOps
from colpali_engine.models import ColIdefics3, ColIdefics3Processor
from huggingface_hub import snapshot_download

MODEL = "vidore/colSmol-500M"


class Teacher:
    def __init__(self, device="cuda"):
        path = snapshot_download(MODEL, local_files_only=True)
        self.model = ColIdefics3.from_pretrained(path, dtype=torch.float16, attn_implementation="sdpa").to(device).eval()
        self.proc = ColIdefics3Processor.from_pretrained(path)
        self.tok, self.device = self.proc.tokenizer, device
        self.image_id = self.tok.convert_tokens_to_ids("<image>")

    @torch.inference_mode()
    def page(self, img):
        """Returns vectors [T, 128] (every token), ids [T], (rows, cols) of 512 px tiles."""
        x = self.proc.process_images([ImageOps.exif_transpose(img).convert("RGB")]).to(self.device)
        ids = x["input_ids"][0]
        v = self.model(**x)[0].float()
        names = self.tok.convert_ids_to_tokens(ids.tolist())
        cells = [tuple(map(int, m.groups())) for n in names if (m := re.match(r"<row_(\d+)_col_(\d+)>", n))]
        grid = (max(c[0] for c in cells), max(c[1] for c in cells)) if cells else (0, 0)
        return v.cpu(), ids.cpu(), grid

    @torch.inference_mode()
    def queries(self, texts):
        """Returns a list of (ids, vectors) with padding removed."""
        x = self.proc.process_queries(list(texts)).to(self.device)
        v = self.model(**x).float()
        keep = x["attention_mask"].bool()
        return [(x["input_ids"][i][keep[i]].cpu(), v[i][keep[i]].cpu()) for i in range(len(texts))]


def maxsim(q, pages):
    """q [Q, 128]; pages: list of [T, 128]. One score per page."""
    return torch.stack([(q @ p.T).amax(1).sum() for p in pages])


def vidore_rows():
    import pyarrow.parquet as pq
    f = glob.glob("hf/hub/datasets--vidore--docvqa*/snapshots/*/data/*.parquet")[0]
    return pq.read_table(f, columns=["query", "image", "questionId", "docId", "page"]).to_pylist()


def open_image(row):
    return Image.open(io.BytesIO(row["image"]["bytes"]))
