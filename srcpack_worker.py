"""srcpack_worker.py - runs on a GitHub runner (public repo, free minutes). Builds SOURCE PACKS for reels so Meta never has to
browse (Meta's browsing is rate-limited): for every fact line, search official sites with a LOCAL SearXNG (open-source meta
search, started as a container on this runner), open the pages (trafilatura / pypdf), cut the sentences that contain the line's
numbers and names, and upload one JSON pack per reel to R2.
    python srcpack_worker.py <R2 input key> <shard> <shards>
Input json: [{"reel", "title", "lines": {KEY: EN}}]. Output: s2work/srcpack/out/<reel>.json. Public log = counts only.
"""
import io, json, os, re, sys, time, urllib.parse, urllib.request, concurrent.futures as cf
import boto3, trafilatura
from botocore.config import Config
B = "eduorbex-media"
S3 = boto3.client("s3", endpoint_url=os.environ["CF_R2_ENDPOINT"], aws_access_key_id=os.environ["CF_R2_ACCESS_KEY_ID"],
                  aws_secret_access_key=os.environ["CF_R2_SECRET_ACCESS_KEY"], region_name="auto", config=Config(signature_version="s3v4"))
OFFICIAL = ("gov.in", "nic.in", "pib.gov.in", "rbi.org.in", "sebi.gov.in", "sci.gov.in", "indiacode.nic.in", "prsindia.org", "un.org",
            "who.int", "wipo.int", "unesco.org", "iucnredlist.org", "worldbank.org", "imf.org", "noaa.gov", "unfccc.int", "wto.org",
            "isro.gov.in", "drdo.gov.in", "mea.gov.in", "censusindia.gov.in", "asi.nic.in", "imd.gov.in", "ncert.nic.in", "gov.uk", "europa.eu")
GOODNEWS = ("thehindu.com", "indianexpress.com", "downtoearth.org.in", "livemint.com", "business-standard.com", "britannica.com",
            "economictimes.indiatimes.com", "hindustantimes.com", "newsonair.gov.in", "ddnews.gov.in", "reuters.com", "bbc.com")
STOP = set("the a an of and in on to for is are was were by with as at from it its this that these those be been has have had not or but which who what when where how why than then so such into about over under also only more most less one two three india indian like means called remember recap confuse correct first new year years do does did".split())
NUM = re.compile(r"\d[\d,.]*\d|\d")

import threading, itertools
ENG = ["duckduckgo", "brave", "bing", "mojeek", "startpage", "qwant", "google"]
_eng = itertools.cycle(range(len(ENG))); _sem = threading.Semaphore(2); _lock = threading.Lock(); STATS = {"q": 0, "empty": 0}
def searx(q, n=6):
    """polite search: max 2 at a time, rotate engines, small pause, retry with other engines when empty (anti-block)."""
    for i in range(4):
        with _lock: e = ENG[next(_eng)]
        u = "http://127.0.0.1:8080/search?" + urllib.parse.urlencode({"q": q, "format": "json", "language": "en", "engines": e})
        with _sem:
            try:
                with urllib.request.urlopen(urllib.request.Request(u, headers={"User-Agent": "srcpack"}), timeout=25) as r:
                    res = [x["url"] for x in json.loads(r.read()).get("results", [])][:n]
            except Exception: res = []
            time.sleep(1.2)
        STATS["q"] += 1
        if res: return res
        STATS["empty"] += 1; time.sleep(2 + 3 * i)
    return []

_pages = {}
def fetch(url):
    if url in _pages: return _pages[url]
    _pages[url] = ""   # mark in progress (threads)
    txt = ""
    try:
        rq = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) Chrome/131 Safari/537.36"})
        with urllib.request.urlopen(rq, timeout=20) as r:
            raw = r.read(8_000_000); ct = r.headers.get("Content-Type", "")
        if "pdf" in ct or url.lower().endswith(".pdf"):
            import pypdf
            txt = " ".join((p.extract_text() or "") for p in pypdf.PdfReader(io.BytesIO(raw)).pages[:60])
        else:
            html_ = raw.decode("utf-8", "ignore")
            txt = trafilatura.extract(html_, include_comments=False, include_tables=True) or ""
            if rank(url) == 0:   # v6: remember links of OFFICIAL pages (to follow into their PDFs / related official pages)
                lk = []
                for href, anchor in re.findall(r'<a\s[^>]*href=["\']([^"\'#]+)["\'][^>]*>(.*?)</a>', html_, re.I | re.S)[:600]:
                    u2 = urllib.parse.urljoin(url, href.strip())
                    if u2.startswith("http") and rank(u2) == 0: lk.append((u2, re.sub(r"<[^>]+>|\s+", " ", anchor).strip()[:150]))
                _links[url] = lk
    except Exception: txt = ""
    _pages[url] = re.sub(r"\s+", " ", txt)[:400_000]; return _pages[url]
_links = {}

def follow(pages, words, n=3):
    """v6 deep crawl: from official pages already opened, pick links (PDFs first) whose URL / link text matches the subject."""
    sc = []
    for p in pages:
        for u2, a in _links.get(p, []):
            if u2 in _pages: continue
            t = (u2 + " " + a).lower(); s = sum(w in t for w in words)
            if s: sc.append((s + (2 if u2.lower().endswith(".pdf") else 0), u2))
    out, seen = [], set()
    for s, u2 in sorted(sc, key=lambda x: -x[0]):
        if u2 not in seen: seen.add(u2); out.append(u2)
        if len(out) >= n: break
    return out

def wiki_refs(title, n=4):
    """v6: official pages cited by the topic's Wikipedia article (we use only the LINKS, never Wikipedia's text)."""
    try:
        UA = {"User-Agent": "ExamFactCheckBot/1.0 (educational fact-checking; low volume)"}
        api = "https://en.wikipedia.org/w/api.php?"
        s = json.loads(urllib.request.urlopen(urllib.request.Request(api + urllib.parse.urlencode({"action": "query", "list": "search", "srsearch": title, "srlimit": 1, "format": "json"}), headers=UA), timeout=20).read())["query"]["search"]
        if not s: return []
        d = json.loads(urllib.request.urlopen(urllib.request.Request(api + urllib.parse.urlencode({"action": "query", "prop": "extlinks", "titles": s[0]["title"], "ellimit": 500, "format": "json"}), headers=UA), timeout=20).read())
        links = [l["*"] for p in d["query"]["pages"].values() for l in p.get("extlinks", []) if l["*"].startswith("http")]
        return [l for l in links if rank(l) == 0 and "ncbi.nlm" not in l and "itis.gov" not in l][:n]
    except Exception: return []

def rank(url):
    h = urllib.parse.urlparse(url).netloc.lower()
    if any(h.endswith(d) for d in OFFICIAL) or h.endswith((".gov", ".int")): return 0
    if any(h.endswith(d) for d in GOODNEWS): return 1
    if re.search(r"wikipedia|byjus|drishti|vision|testbook|jagran|adda|unacademy|quora|reddit|youtube|facebook|instagram", h): return 3
    return 2

def keywords(line):
    nums = NUM.findall(line)
    names = [n for n in re.findall(r"\b[A-Z][A-Za-z-]{2,}(?:\s[A-Z][A-Za-z-]{2,})*", line) if n.split()[0].lower() not in STOP]
    words = [w for w in re.findall(r"[a-z]{4,}", line.lower()) if w not in STOP]
    return nums, names, words

def windows(text, title_words, line, url, k=4, guess=""):
    """v3: score 3-sentence PARAGRAPHS by the claim's SUBJECT (names + words), not by its numbers - so a paragraph with the
    CORRECT value is kept even when the line's own number is wrong."""
    nums, names, words = keywords(line)
    sents = [x for x in re.split(r"(?<=[.!?])\s+", text) if 15 < len(x) < 800]; out = []
    for i in range(0, len(sents)):
        w = " ".join(sents[i:i + 5])[:1400]; wl = w.lower()
        sc = 2 * sum(n.lower() in wl for n in names) + sum(x in wl for x in set(words)) + 0.5 * sum(x in wl for x in title_words) + 0.3 * sum(n in w for n in nums) + (4 if guess and guess.lower()[:40] in wl else 0) + 1.5 * sum(g in wl for g in re.findall(r"[a-z]{4,}|\d[\d.,]*", guess.lower()))
        out.append((sc, i, w))
    out.sort(key=lambda x: -x[0]); picked, used = [], set()
    for sc, i, w in out:
        if sc < 2 or any(abs(i - j) < 5 for j in used): continue
        picked.append({"url": url, "text": w, "score": round(sc, 1)}); used.add(i)
        if len(picked) >= k: break
    return picked

def candidates(urls, m):
    seen, cand = set(), []
    for u in sorted(dict.fromkeys(urls), key=rank):
        if rank(u) >= 3 or u in seen: continue
        seen.add(u); cand.append(u)
        if len(cand) >= m: break
    return cand

def pack(item):
    title, lines = item["title"], item["lines"]; res = {"reel": item["reel"], "lines": {}, "urls": [], "fetched": {}, "v": 4}; hints = item.get("hints", {})
    tw = [w for w in re.findall(r"[a-z]{4,}", title.lower()) if w not in STOP]
    current = item["reel"].startswith(("current_affairs", "international", "science_and_tech"))
    yr = time.strftime("%Y"); yrs = f" {int(yr) - 1} {yr}" if current else ""        # v6: year-aware for current affairs
    base_off = searx(f"{title}{yrs} site:gov.in") + searx(f"{title}{yrs} pib")
    base = wiki_refs(title) + base_off + searx(title + yrs)
    res["v"] = 6
    def one(kv):
        key, line = kv
        nums, names, words = keywords(line)
        if not nums and not names: return key, None   # question / comparison / trick: nothing to source
        subj = " ".join(dict.fromkeys(names[:3] + words[:4]))          # SUBJECT only - never the line's numbers
        q = f"{' '.join(tw[:4])} {subj}".strip()
        h = hints.get(key, {})                                            # v4: Meta's hint (query / guessed value / likely URL)
        off = searx(q + " site:gov.in")                                   # official first
        urls = off + (searx(q) if sum(rank(u) == 0 for u in off) < 2 else [])
        if h.get("q"): urls = searx(h["q"]) + urls
        if h.get("guess"): urls = searx(f"{h['q'] or q} {h['guess']}") + urls
        direct = [h["url"]] if h.get("url", "").startswith("http") else []
        cand = direct + [u for u in candidates(urls + base, 6) if u not in direct]
        ex = []; extra = h.get("guess", "")
        with cf.ThreadPoolExecutor(6) as ex_:
            for u, t in zip(cand, ex_.map(fetch, cand)):
                if t: ex += windows(t, tw, line, u, guess=extra)          # paragraphs matching the line OR the hinted value
            deep = follow(cand, set(w for w in words + [n.lower() for n in names] + tw[:3] if len(w) > 3))   # v6 deep crawl
            for u, t in zip(deep, ex_.map(fetch, deep)):
                if t: ex += windows(t, tw, line, u, guess=extra)
        cand = cand + deep
        ex.sort(key=lambda e: (rank(e["url"]), -e["score"]))
        res["fetched"][key] = [u for u in cand if _pages.get(u)]
        return key, ex[:12]
    with cf.ThreadPoolExecutor(4) as pool:
        for key, ex in pool.map(one, list(lines.items())):
            if ex is None: continue
            res["lines"][key] = ex; res["urls"] += [e["url"] for e in ex]
    res["urls"] = sorted(set(res["urls"])); return res

def main():
    key, shard, shards = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]); OUT = "s2work/srcpack/out6/" if "v6" in key else "s2work/srcpack/out/"
    items = json.loads(S3.get_object(Bucket=B, Key=key)["Body"].read())[shard::shards]
    for i in range(60):   # wait for SearXNG
        try: urllib.request.urlopen("http://127.0.0.1:8080/healthz", timeout=5); break
        except Exception: time.sleep(3)
    done = 0; t0 = time.time()
    for it in items:
        try:
            e0 = STATS["empty"]; p = pack(it); p["built"] = time.strftime("%Y-%m-%d %H:%M")
            S3.put_object(Bucket=B, Key=f"{OUT}{it['reel']}.json", Body=json.dumps(p, ensure_ascii=False).encode(), ContentType="application/json")
            done += 1; print(f"pack {done}: lines with sources {sum(1 for v in p['lines'].values() if v)}/{len(p['lines'])}, empty searches +{STATS['empty'] - e0}", flush=True)
        except Exception as e: print("error", type(e).__name__, flush=True)
        if time.time() - t0 > 5.3 * 3600: break
    print(f"shard {shard}: packs {done}/{len(items)} in {int(time.time() - t0)} s; searches {STATS['q']} empty {STATS['empty']}", flush=True)

if __name__ == "__main__": main()
