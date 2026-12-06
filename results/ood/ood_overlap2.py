"""How much of each test document (Wikipedia paragraphs in ood/) also appears in our training corpus?
For every test document: the share of its 8-word runs that occur anywhere in corpus/*.jsonl. Run inside the work folder."""
import glob, json, os, re
from multiprocessing import Pool
W = re.compile(r"\w+")
def grams(t, n=8):
    w = W.findall(t.lower()); return {hash(" ".join(w[i:i + n])) for i in range(max(0, len(w) - n + 1))}
G = set()
for f in sorted(glob.glob("ood/*.jsonl")):
    for l in open(f): G |= grams(json.loads(l)["t"])
def scan(lines):
    hit = set()
    for l in lines:
        try: t = json.loads(l)["t"]
        except Exception: continue
        for h in grams(t):
            if h in G: hit.add(h)
    return hit
def chunks(path, size=400):
    buf = []
    with open(path) as f:
        for l in f:
            buf.append(l)
            if len(buf) == size: yield buf; buf = []
    if buf: yield buf
if __name__ == "__main__":
    found = set()
    with Pool(24) as pool:
        for path in sorted(glob.glob("corpus/*.jsonl")):
            for h in pool.imap_unordered(scan, chunks(path), chunksize=1): found |= h
            print("scanned", os.path.basename(path), "grams found so far", len(found), flush=True)
    out = {}
    for f in sorted(glob.glob("ood/*.jsonl")):
        g = os.path.basename(f)[:-6]; fr = []
        for l in open(f):
            gs = grams(json.loads(l)["t"]); fr.append(round(sum(h in found for h in gs) / max(1, len(gs)), 4))
        out[g] = fr
    json.dump(out, open("ood_overlap_fracs.json", "w"))
    for g, fr in out.items():
        print(g, "docs", len(fr), "with >=1 shared 8-gram", sum(x > 0 for x in fr), "with >10% shared", sum(x > 0.1 for x in fr), "with >50% shared", sum(x > 0.5 for x in fr), flush=True)
    print("done")
