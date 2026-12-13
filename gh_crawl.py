# (laptop original: wave2/exam_crawl.py) owner 13 Dec ~11:55: grow the library from APPROVED official sites only, and only EXAM-RELATED pages.
# Per site: robots.txt -> sitemaps (else homepage links, depth 2) -> URL prefilter by exam keywords -> fetch (1 req / 1.5 s per site)
# -> keep page only if its text scores enough exam-topic hits -> lib.db grp='official_web' (file=url, asof=today).
# Exam keywords = words/phrases from our 6,337 reel topic names (all subjects) + core syllabus terms.
# Resumable (exam_crawl_state.json). python exam_crawl.py [max_pages_per_site=400]
import json, re, os, sys, time, gzip, urllib.request, urllib.robotparser, urllib.parse, html, io, collections, threading, concurrent.futures as cf
# gh_crawl.py - public GitHub runner version of the exam-only official-site crawler (code only, no content in the repo).
# python gh_crawl.py <job key in R2>  ; job = {"sites": [...], "maxp": N, "out": "s2work/libstage/"}. Keywords + resume state come from R2.
# Writes exam-relevant page passages to R2 <out><site>_<n>.jsonl.gz every ~50 pages; the laptop de-duplicates and merges them into the library.
import boto3, gzip as _gz
S3 = boto3.client("s3", endpoint_url=os.environ["CF_R2_ENDPOINT"], aws_access_key_id=os.environ["CF_R2_ACCESS_KEY_ID"], aws_secret_access_key=os.environ["CF_R2_SECRET_ACCESS_KEY"], region_name="auto")
B = "eduorbex-media"; JOB = json.loads(S3.get_object(Bucket=B, Key=sys.argv[1])["Body"].read()); OUTP = JOB["out"]
def r2get(k):
    try: return S3.get_object(Bucket=B, Key=k)["Body"].read()
    except Exception: return None
UA = "Mozilla/5.0 (compatible; EduLibFetch/1.0; study-notes library)"; ASOF = time.strftime("%Y-%m-%d")
MAXP = int(JOB.get("maxp", 3000)); SITES = JOB["sites"]
STOP = set("the a an of in on at to for and or is are was were be by with from that this it its as into about which who what when how than also only their india indian list new and vs".split())
KEY = set(json.loads(r2get(OUTP + "keywords.json")))
print(len(KEY), "exam keywords", flush=True)
def score(t):
    ws = re.findall(r"[a-z]{4,}", t.lower()); return sum(1 for w in ws if w in KEY) / max(1, len(ws)) * 100, len(ws)
def get(u, n=6_000_000):
    r = urllib.request.urlopen(urllib.request.Request(u, headers={"User-Agent": UA}), timeout=30)
    raw = r.read(n)
    if u.endswith(".gz"): raw = gzip.decompress(raw)
    return raw, r.headers.get("Content-Type", "")
def text_of(raw, ct, u):
    if "pdf" in ct or u.lower().endswith(".pdf"):
        try:
            from pypdf import PdfReader
            return "\n".join((p.extract_text() or "") for p in PdfReader(io.BytesIO(raw)).pages[:60])
        except Exception: return ""
    t = raw.decode("utf-8", "ignore")
    t = re.sub(r"(?is)<(script|style|nav|header|footer|noscript|form)[^>]*>.*?</\1>", " ", t)
    t = re.sub(r"(?s)<[^>]+>", " ", t); t = html.unescape(t)
    return re.sub(r"[ \t\r\f\v]+", " ", re.sub(r"\n\s*\n+", "\n", t)).strip()
ST = json.loads(r2get(OUTP + "state.json") or b"{}"); BUF = collections.defaultdict(list); PART = collections.Counter(); SL = threading.Lock(); DBL = threading.Lock()
def flush(host):
    if BUF[host]:
        PART[host] += 1; body = _gz.compress("\n".join(json.dumps(r, ensure_ascii=False) for r in BUF[host]).encode())
        S3.put_object(Bucket=B, Key=f"{OUTP}pages/{host}_{int(time.time())}_{PART[host]}.jsonl.gz", Body=body); BUF[host].clear()
def save_state(host, st):
    S3.put_object(Bucket=B, Key=f"{OUTP}state_{host}.json", Body=json.dumps(st).encode())
def add(text, url):
    paras, cur = [], ""
    for para in text.split("\n"):
        if len(cur) + len(para) > 1200 and cur: paras.append(cur); cur = ""
        cur += para.strip() + " "
    if cur.strip(): paras.append(cur)
    rows = [(x.strip(), "official_web", url, ASOF) for x in paras[:150] if len(x) > 150]
    host = urllib.parse.urlparse(url).netloc
    with DBL: BUF[host].extend({"text": r[0], "grp": r[1], "file": r[2], "asof": r[3]} for r in rows)
    return len(rows)
def url_ok(u, host):
    pu = urllib.parse.urlparse(u)
    if not pu.netloc.endswith(host) or re.search(r"\.(jpg|jpeg|png|gif|zip|mp4|mp3|xls|xlsx|doc|docx|ppt|css|js)$", pu.path, re.I): return False
    if re.search(r"(hindi|/hi/|lang=hi|/ar/|/fr/|/es/|/ru/|/zh/|login|signin|tender|recruit|vacanc|career|rti-|/search)", u, re.I): return False
    return True
def url_kw(u): return sum(1 for w in re.split(r"[\W_]+", urllib.parse.unquote(u).lower()) if w in KEY)
def crawl(host):
    st = json.loads(r2get(f"{OUTP}state_{host}.json") or b"null") or ST.get(host) or {"done": [], "kept": 0, "passages": 0, "status": ""}
    st["status"] = ""
    if st.get("status") == "finished": return host, st
    base = "https://" + (host if host.count(".") > 1 else "www." + host)
    try:
        rp = urllib.robotparser.RobotFileParser(); raw, _ = get(base + "/robots.txt"); rl = raw.decode("utf-8", "ignore").splitlines(); rp.parse(rl)
        maps = [l.split(":", 1)[1].strip() for l in rl if l.lower().startswith("sitemap:")]
    except Exception: rp, maps = None, []
    ok = lambda u: rp is None or rp.can_fetch(UA, u)
    cand = set()
    for sm in maps[:5] or [base + "/sitemap.xml"]:
        try:
            raw, _ = get(sm); locs = re.findall(r"<loc>\s*([^<\s]+)\s*</loc>", raw.decode("utf-8", "ignore"))
            for l in locs[:200]:
                if l.endswith(".xml") or l.endswith(".xml.gz"):
                    try: raw2, _ = get(l); cand.update(re.findall(r"<loc>\s*([^<\s]+)\s*</loc>", raw2.decode("utf-8", "ignore"))); time.sleep(1.5)
                    except Exception: pass
                else: cand.add(l)
        except Exception: pass
        if len(cand) > 200000: break
    if len(cand) < 50:   # no usable sitemap -> homepage links, depth 2
        front = [base + "/"]
        for depth in range(2):
            nxt = []
            for u in front[:60]:
                try:
                    raw, ct = get(u, 2_000_000); time.sleep(1.5)
                    for h in re.findall(r'href="([^"#]+)"', raw.decode("utf-8", "ignore")):
                        v = urllib.parse.urljoin(u, h)
                        if url_ok(v, host.split("www.")[-1]) and v not in cand: cand.add(v); nxt.append(v)
                except Exception: pass
            front = sorted(nxt, key=url_kw, reverse=True)
    cand = [u for u in cand if url_ok(u, host) and ok(u) and u not in st["done"]]
    cand.sort(key=url_kw, reverse=True); cand = [u for u in cand if url_kw(u) >= 1][:MAXP]
    for u in cand:
        try:
            raw, ct = get(u); t = text_of(raw, ct, u); sc, nw = score(t)
            if nw > 150 and sc >= 6: st["passages"] += add(t, u); st["kept"] += 1
        except Exception: pass
        st["done"].append(u); time.sleep(1.5)
        if len(st["done"]) % 50 == 0:
            for h in list(BUF): flush(h)
            save_state(host, st)
    st["status"] = "finished"
    for h in list(BUF): flush(h)
    save_state(host, st)
    print(time.strftime("%H:%M:%S"), host, "candidates", len(cand), "kept", st["kept"], "passages", st["passages"], flush=True)
    return host, st
with cf.ThreadPoolExecutor(len(SITES)) as ex: R = list(ex.map(crawl, SITES))
print("ALL DONE", {h: (s["kept"], s["passages"]) for h, s in R}, flush=True)
