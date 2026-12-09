"""Build the 2026 Arabic news test set used in the paper from a local scrape, list its article addresses, and split it for per-site and per-period losses.

The scrape is a folder per site with *.jsonl files, each line {"url", "date", "title", "text"}. The article text is not redistributed; the
`urls` step writes the address and a hash of the text instead, so the set can be rebuilt from a new scrape and checked against the original.

usage:
    fish data news select --site youm7='data/youm7/*.jsonl' --site masrawy='data/masrawy/*.jsonl' --out news_2026.jsonl
    fish data news urls   --test news_2026.jsonl --site youm7='data/youm7/*.jsonl' --out news_test_urls.jsonl
    fish data news split  --test news_2026.jsonl --out heldout_news_split --cut-month 10
Then `fish bpb --heldout heldout_news_split ...` reports every site and both periods as separate sets."""

import argparse, glob, hashlib, json, os, random

CHARS = 2000  # the part of each article that is scored


def _sites(pairs: list[str]) -> dict[str, str]:
    return dict(p.split("=", 1) for p in pairs)


def _articles(pattern: str, year: str):
    for path in sorted(glob.glob(pattern)):
        with open(path, encoding="utf-8") as f:
            for line in f:
                try:
                    r = json.loads(line)
                except ValueError:
                    continue
                if str(r.get("date", "")).startswith(year):
                    yield r


def select(
    sites: dict[str, str], year: str, per_site: int, total: int, seed: int, out: str
) -> None:
    pool = {
        s: [r for r in _articles(p, year) if len(r.get("text", "")) >= CHARS]
        for s, p in sites.items()
    }
    rng = random.Random(seed)
    rows = []
    for site, docs in pool.items():
        rng.shuffle(docs)
        rows += [{"site": site, "date": r["date"], "t": r["text"][:CHARS]} for r in docs[:per_site]]
    rng.shuffle(rows)
    with open(out, "w", encoding="utf-8") as f:
        for r in rows[:total]:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def urls(test: str, sites: dict[str, str], year: str, out: str) -> None:
    digest = lambda t: hashlib.sha256(t[:CHARS].encode()).hexdigest()
    with open(test, encoding="utf-8") as f:
        wanted = {digest(json.loads(line)["t"]) for line in f}
    found = set()
    with open(out, "w", encoding="utf-8") as f:
        for site, pattern in sites.items():
            for r in _articles(pattern, year):
                h = digest(r.get("text", ""))
                if h in wanted and h not in found:
                    found.add(h)
                    row = {
                        "site": site,
                        "date": r["date"],
                        "url": r.get("url"),
                        "sha256_first_2000_chars": h,
                    }
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"found {len(found)} of {len(wanted)}")


def split(test: str, out: str, cut_month: int) -> None:
    os.makedirs(out, exist_ok=True)
    sets: dict[str, list[str]] = {}
    with open(test, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            period = (
                "from_month_%d" % cut_month
                if int(r["date"][5:7]) >= cut_month
                else "before_month_%d" % cut_month
            )
            sets.setdefault("site_" + r["site"], []).append(r["t"])
            sets.setdefault("period_" + period, []).append(r["t"])
    for name, texts in sets.items():
        with open(f"{out}/{name}.jsonl", "w", encoding="utf-8") as f:
            for t in texts:
                f.write(json.dumps({"t": t}, ensure_ascii=False) + "\n")
        print(name, len(texts))


def main(argv=None) -> None:
    p = argparse.ArgumentParser(
        prog="fish data news",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("select")
    s.add_argument("--site", action="append", required=True, help="name=glob, repeat per site")
    s.add_argument("--year", default="2026")
    s.add_argument("--per-site", type=int, default=140)
    s.add_argument("--total", type=int, default=400)
    s.add_argument("--seed", type=int, default=5)
    s.add_argument("--out", required=True)
    u = sub.add_parser("urls")
    u.add_argument("--test", required=True)
    u.add_argument("--site", action="append", required=True)
    u.add_argument("--year", default="2026")
    u.add_argument("--out", required=True)
    sp = sub.add_parser("split")
    sp.add_argument("--test", required=True)
    sp.add_argument("--out", required=True)
    sp.add_argument("--cut-month", type=int, default=10)
    a = p.parse_args(argv)
    if a.cmd == "select":
        select(_sites(a.site), a.year, a.per_site, a.total, a.seed, a.out)
    elif a.cmd == "urls":
        urls(a.test, _sites(a.site), a.year, a.out)
    else:
        split(a.test, a.out, a.cut_month)


if __name__ == "__main__":
    main()
