"""Turns results.json into the page's results section and the README table, so no number is typed by hand."""
import json
from pathlib import Path
r = json.load(open("results.json")); f = lambda v: f"{v:.2f}"; ci = lambda v: f"{v[0]:+.2f} (95% interval {v[1]:+.2f} to {v[2]:+.2f})"
t, s = r["teacher"], r["student"]; D = lambda k: r["demo_" + k]
p100 = [("OCR + keyword search", r["bm25_published_pool100"]["ndcg@5"], r["bm25_published_pool100"]["recall@5"]), ("ColSmol-500M", t["pool100"]["ndcg5"], t["pool100"]["recall5"]), ("The 9M browser model", s["pool100"]["ndcg5"], s["pool100"]["recall5"])]
demo = [("Keyword search alone", D("keywords")), ("Browser model alone", D("student")), ("Both combined", D("keywords+student")), ("ColSmol-500M alone", D("teacher")), ("ColSmol-500M and keywords", D("keywords+teacher"))]
html = f"""<p><b>On scanned documents, looking beats reading.</b> ViDoRe DocVQA: 100 questions, 100 scanned pages, none used in training.</p>
<div class="scroll"><table><tr><th>Method</th><th>nDCG@5</th><th>Right page in top 5</th></tr>{"".join(f"<tr><td>{a}</td><td>{f(b)}</td><td>{c:.0%}</td></tr>" for a, b, c in p100)}</table></div>
<p><b>On this demo’s pages, keyword search is hard to beat.</b> These PDFs mostly come with good text and captions. The 60 questions were written before any search was run, mainly from the captions, which favours keywords. Combining both puts the right page first slightly more often, but overall it’s a tie with keywords.</p>
<div class="scroll"><table><tr><th>Method</th><th>Right page first</th><th>Right page in top 5</th></tr>{"".join(f"<tr><td>{a}</td><td>{d['first']} of {d['of']}</td><td>{d['top5']} of {d['of']}</td></tr>" for a, d in demo)}</table></div>
<ul><li>The small model gives up accuracy to fit in a browser: on all 500 ViDoRe test pages it scores {f(s['pool500']['ndcg5'])} against {f(t['pool500']['ndcg5'])} for the large one.</li>
<li>ColSmol-500M was trained by the ColPali team. The small question model, the index, the search and this page were built for this project.</li>
<li>It’s good at printed words, labels, axes and tables, even in poor scans, and weak at photos with no words in them. <a href="#q=footprint%20on%20the%20moon">“Footprint on the moon”</a> fails.</li><li>It finds pages. It doesn’t answer the question for you.</li><li>“Find pages like this” wasn’t trained or measured. It falls out of the same vectors.</li></ul>"""
Path("site/results.html").write_text(html, encoding="utf-8")
md = f"""## Live demo: visual search running in your browser

**https://ananayshiv.github.io/DocLens-VLM/**

Type a question and DocLens finds the right page among 210 real government pages (Apollo 11 scans, the Challenger report, mineral tables, pilot diagrams), then highlights the parts of the page that matched each word. There is no server. The question model, the index and the search all run in the tab (about 18 MB).

![DocLens highlighting the caption and axis label that match the question](live/shot.jpg)

```text
once, offline     page image  -> ColSmol-500M        -> ~1,100 patch vectors -> 2-bit index (7 MB for 210 pages)
live, in the tab  question    -> 9M-parameter student -> one vector per token -> MaxSim over 228,480 patches -> page + highlights
```

| ViDoRe DocVQA, 100 questions, 100 pages | nDCG@5 | Recall@5 |
|---|---:|---:|
""" + "".join(f"| {a} | {b:.3f} | {c:.2f} |\n" for a, b, c in p100) + f"""
- **Independent reproduction:** the published visual score was {r['visual_published_pool100']['ndcg@5']:.3f} (CPU, 32-bit). Rerunning the same 100 questions on a laptop GPU in 16-bit gives {t['pool100']['ndcg5']:.3f}.
- **Distillation:** the student learned to copy ColSmol's question vectors and page rankings from 111,805 ColPali training questions and 80,000 short phrases. ViDoRe test questions were removed first. Gain over OCR + BM25: {ci(r['student_minus_bm25_pool100_ndcg5'])}. Cost against the teacher on all 500 test pages: {ci(r['student_minus_teacher_pool500_ndcg5'])}.
- **Index:** 2 bits per value, searched exhaustively with 256-entry lookup tables. No approximate shortcuts.

| Demo pages, 60 questions, 210 pages | Right page first | In the top 5 |
|---|---:|---:|
""" + "".join(f"| {a} | {d['first']} | {d['top5']} |\n" for a, d in demo) + f"""
Keyword search is strong here because these PDFs mostly have good stored text and captions, and the questions were written mainly from those captions before any search was run. Combined against keywords alone, MRR changes by {ci(r['demo_mrr keywords+student minus keywords'])}.

**Limits.** It is good at printed words, labels, axes and tables, even in poor scans, and weak at photographs with no words in them ("footprint on the moon" fails). The student is weaker than the teacher. An early version was tried on the 60 demo questions and handled short phrases badly, which is why phrase training was added; the ViDoRe scores were computed once, for the final model. The 60 questions have one author. The phrases and practice pages used for training came partly from *other* pages of the same documents, never from the 210 demo pages. "Find pages like this" is an untrained side effect and has not been measured. Highlights are drawn only where the page has ink, because the teacher also stores information in blank patches.

Code: [`live/`](live/). Check that the browser matches PyTorch with `node live/tests/parity.mjs`.

"""
Path("README_section.md").write_text(md, encoding="utf-8"); print(md)
