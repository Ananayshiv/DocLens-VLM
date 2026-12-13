"""Plain BM25 (k1 1.2, b 0.75), the keyword baseline. It reads the text stored in the PDF."""
import math, re
from collections import Counter
STOP = set("a an and are as at be by did do does for from had has have how i in is it its my of on or the that this to was were what when where which who why will with".split())
words = lambda s: [w for w in re.findall(r"[a-z0-9]+", s.lower()) if w not in STOP]
class BM25:
    def __init__(self, texts):
        self.tf = [Counter(words(t)) for t in texts]; self.n = [sum(c.values()) for c in self.tf]
        self.avg = sum(self.n) / len(self.n); df = Counter(w for c in self.tf for w in c)
        self.idf = {w: math.log(1 + (len(texts) - d + .5) / (d + .5)) for w, d in df.items()}
    def scores(self, q):
        return [sum(self.idf.get(w, 0) * c[w] * 2.2 / (c[w] + 1.2 * (.25 + .75 * n / self.avg)) for w in words(q)) for c, n in zip(self.tf, self.n)]
