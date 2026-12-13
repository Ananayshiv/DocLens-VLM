"""Choose ~240 figure-, table- and form-heavy pages, render them, and save the text stored in each PDF."""
import json, re
from pathlib import Path
import pypdfium2 as pdfium

DOCS = {  # name: (title, pages to take, first page, year, source)
    "apollo11": ("Apollo 11 Mission Report", 50, 8, "1969, scanned", "NASA"),
    "challenger": ("Challenger Accident Report", 40, 12, "1986, scanned", "Presidential Commission"),
    "minerals": ("Mineral Commodity Summaries", 40, 6, "2025", "USGS"),
    "energy": ("Annual Energy Outlook", 30, 5, "2023", "EIA"),
    "faa_flight": ("Pilot's Handbook: Aerodynamics", 24, 0, "2023", "FAA"),
    "faa_instr": ("Pilot's Handbook: Instruments", 18, 0, "2023", "FAA"),
    "faa_weather": ("Pilot's Handbook: Weather", 16, 0, "2023", "FAA"),
    "form1040": ("Form 1040", 2, 0, "2023", "IRS"),
}
out = Path("site/pages"); out.mkdir(parents=True, exist_ok=True)
Path("data/png").mkdir(exist_ok=True)
rows = []
for name, (title, n, first, year, src) in DOCS.items():
    doc = pdfium.PdfDocument(f"pdf/{name}.pdf"); cand = []
    for i in range(first, len(doc)):
        text = doc[i].get_textpage().get_text_range()
        if len(text) < 150 and name not in ("apollo11", "challenger"): continue
        if re.search(r"\.{6,}|\. \. \. \. \.", text) and name != "form1040" and name != "minerals": continue     # contents pages
        small = doc[i].render(scale=.5).to_pil().convert("L")
        ink = sum(small.histogram()[:160]) / (small.width * small.height)
        fig = len(re.findall(r"\b(?:figure|fig\.|table)\b\s*[\dA-Z]", text, re.I))
        cand.append((min(fig, 3) + (3 if .10 < ink < .6 else 0) + min(ink, .3) * 5 if ink > .01 else -9, i, text))
    if name == "apollo11":                                        # charts, diagrams and tables, spread over the report
        hit = [(i, t) for s, i, t in cand if re.search(r"NASA.{0,3}S.{0,3}69|TABLE|Figure \d+-\d+\. ?-", t) and s > 0]
        keep = [hit[k * len(hit) // n] for k in range(n)]
    elif name == "minerals":                                      # the colour maps and charts, then well-known minerals
        want = "ALUMINUM CEMENT COBALT COPPER DIAMOND GOLD GRAPHITE HELIUM IRON LITHIUM MAGNESIUM MANGANESE NICKEL PHOSPHATE PLATINUM RARE SALT SILICON SILVER TIN TITANIUM TUNGSTEN VANADIUM ZINC".split()
        keep, seen = [(i, t) for _, i, t in cand if i < 30 and re.search(r"^Figure \d|^Table \d", t.strip())], set()
        for _, i, t in cand:
            m = re.search(r"^\s*(?:\d+\s+)?([A-Z]{3,})\b", t)
            if i >= 30 and m and m[1] in want and m[1] not in seen: seen.add(m[1]); keep.append((i, t))
        print("minerals found", sorted(seen), "missing", set(want) - seen)
    else:
        keep = [(i, t) for _, i, t in sorted(cand, reverse=True)[:n]]
    for i, text in sorted(keep):
        im = doc[i].render(scale=1600 / doc[i].get_height()).to_pil().convert("RGB")
        pid = f"{name}-{i + 1}"; im.save(f"data/png/{pid}.png")
        im.resize((round(im.width * 1200 / im.height), 1200)).save(out / f"{pid}.webp", quality=72, method=6)
        im.resize((round(im.width * 300 / im.height), 300)).save(out / f"{pid}.t.webp", quality=60, method=6)
        rows.append(dict(id=pid, doc=name, title=title, year=year, source=src, page=i + 1, text=text, w=im.width, h=im.height))
    print(name, len(cand), len(keep))
json.dump(rows, open("data/pages.json", "w", encoding="utf-8")); print(len(rows), sum(f.stat().st_size for f in out.glob("*")) / 1e6, "MB")
