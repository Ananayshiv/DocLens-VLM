# The browser demo

- `site/`: the whole web page. `engine.js` has the tokenizer, the question model, the 2-bit search and BM25, with no libraries. To run it: `python -m http.server -d live/site`
- `pipeline/`: how it was made, in this order

| Step | Script |
|---|---|
| Question text from `vidore/colpali_train_set` (only the text column is downloaded) | `get_queries.py` |
| Choose and render the 210 pages | `pages.py` |
| Teacher vectors | `encode_vidore.py`, `encode_queries.py`, `encode_pages.py`, `teacher_demo.py` |
| Check against the published benchmark | `reproduce.py` |
| Train stage one: copy the vectors | `train_student.py` |
| Train stage two: add phrases and page rankings | `round2_data.py`, `train_round2.py` |
| Cost of compressing the index | `try_index.py` |
| Final numbers, browser files, page text | `final_eval.py`, `export.py`, `write_results.py` |

Scripts run from this folder with `PYTHONPATH=pipeline` and the PDFs below in `pdf/`. Stage one was run in two parts: its learning-rate schedule was shortened at step 7,000 and the second stage starts from its step-12,000 checkpoint, so a rerun will match closely but not exactly.

- `tests/parity.mjs`: the browser code must give the same tokens, vectors and top pages as PyTorch. `node live/tests/parity.mjs`
- `results.json`: every number quoted on the page and in the README

## Pages

US government publications: [Apollo 11 Mission Report](https://www.nasa.gov/wp-content/uploads/static/apollo50th/pdf/A11_MissionReport.pdf) (NASA), [Report of the Presidential Commission on the Space Shuttle Challenger Accident](https://ntrs.nasa.gov/citations/19860015255), [Mineral Commodity Summaries 2025](https://pubs.usgs.gov/publication/mcs2025) (USGS), [Annual Energy Outlook 2023](https://www.eia.gov/outlooks/aeo/pdf/AEO2023_Narrative.pdf) (EIA), Pilot's Handbook of Aeronautical Knowledge chapters [5](https://www.faa.gov/sites/faa.gov/files/07_phak_ch5_0.pdf), [8](https://www.faa.gov/sites/faa.gov/files/10_phak_ch8.pdf) and [12](https://www.faa.gov/sites/faa.gov/files/14_phak_ch12.pdf) (FAA), [Form 1040 (2023)](https://www.irs.gov/pub/irs-prior/f1040--2023.pdf) (IRS). This project is not affiliated with or endorsed by these agencies.

Teacher: [`vidore/colSmol-500M`](https://huggingface.co/vidore/colSmol-500M) (MIT).
