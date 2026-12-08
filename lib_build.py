"""lib_build.py - runs on GitHub (dileep143). Builds the EXAM LIBRARY text: books -> page text -> paragraphs -> R2.
    python lib_build.py text <shard> <shards>    # Drive books (rclone 'gdrive') + E: books uploaded to R2 -> s2work/library/text/part_<shard>.jsonl.gz
    python lib_build.py index                    # all parts -> SQLite FTS5 (BM25) -> s2work/library/index/lib.db.gz
Public log: counts only.
"""
import gzip, hashlib, io, json, os, re, subprocess, sys, time
import boto3
from botocore.config import Config
B = "eduorbex-media"
S3 = boto3.client("s3", endpoint_url=os.environ["CF_R2_ENDPOINT"], aws_access_key_id=os.environ["CF_R2_ACCESS_KEY_ID"],
                  aws_secret_access_key=os.environ["CF_R2_SECRET_ACCESS_KEY"], region_name="auto", config=Config(signature_version="s3v4"))
ROOT = "gdrive:edu-orbex-1/"
DRIVE = [  # (path, source tag, priority 1=official/textbook 2=standard book 3=coaching)
    ("pdfs/ncert", "NCERT", 1), ("pdfs/raw/prs_summaries", "PRS", 1), ("pdfs/pyq", "PYQ", 1),
    ("pdfs/syllabus/NCERT State Board", "NCERT", 1), ("pdfs/syllabus/CBSE State Board", "CBSE", 1),
    ("pdfs/syllabus/Andhra Pradesh State Board", "AP-board", 1), ("pdfs/syllabus/Telangana State Board", "TS-board", 1),
    ("pdfs/syllabus/Tamil Nadu State Board", "TN-board", 1), ("pdfs/syllabus/Karnataka State Board", "KA-board", 1),
    ("gdrive_import/Chandan_GS_SSC_RRB_Bilingual", "coaching", 3)]
FAMOUS = re.compile(r"laxmi|spectrum|singhania|shankar|ramesh|leong|gurjar|mrunal|pratik|nayak|drishti", re.I)

def sh(*a, **k): return subprocess.run(list(a), capture_output=True, text=True, **k)

def all_files():
    items = []
    for path, tag, pr in DRIVE:
        r = sh("rclone", "lsf", "-R", "--files-only", "--fast-list", "--format", "ps", "--separator", "\t", ROOT + path)
        for line in r.stdout.splitlines():
            p, s = line.rsplit("\t", 1)
            if not p.lower().endswith(".pdf") or "/merged.pdf" in "/" + p.lower() or "[hindi]" in p.lower(): continue
            items.append({"src": "drive", "path": path + "/" + p, "size": int(s), "tag": tag, "pr": pr})
    for page in S3.get_paginator("list_objects_v2").paginate(Bucket=B, Prefix="s2work/library/src/e/"):
        for o in page.get("Contents", []):
            n = o["Key"].rsplit("/", 1)[1]
            items.append({"src": "r2", "path": o["Key"], "size": o["Size"], "tag": "book" if FAMOUS.search(n) else "coaching", "pr": 2 if FAMOUS.search(n) else 3})
    items.sort(key=lambda x: x["path"]); return items

def paragraphs(page_text):
    t = re.sub(r"[ \t]+", " ", page_text)
    blocks = [re.sub(r"\s*\n\s*", " ", b).strip() for b in re.split(r"\n\s*\n", t)]
    out, cur = [], ""
    for b in blocks:
        if len(b) < 30: continue
        if len(cur) + len(b) < 900: cur = (cur + " " + b).strip()
        else:
            if cur: out.append(cur)
            cur = b[:1500]
    if cur: out.append(cur)
    return out

def text_shard(shard, shards, which="all", name="part"):
    items = [x for i, x in enumerate(y for y in all_files() if which in ("all", y["src"])) if i % shards == shard]
    os.makedirs("w", exist_ok=True); out = gzip.open("part.jsonl.gz", "wt", encoding="utf-8")
    n_files = n_par = scanned = failed = 0; t0 = time.time()
    for it in items:
        f = "w/x.pdf"
        try:
            if it["src"] == "drive":
                r = sh("rclone", "copyto", ROOT + it["path"], f, timeout=600)
                if r.returncode: failed += 1; continue
            else: S3.download_file(B, it["path"], f)
            r = sh("pdftotext", "-enc", "UTF-8", f, "w/x.txt", timeout=600)
            txt = open("w/x.txt", encoding="utf-8", errors="ignore").read() if os.path.exists("w/x.txt") else ""
        except Exception: failed += 1; continue
        pages = txt.split("\f")
        if len(re.sub(r"\s", "", txt)) < 200 * max(1, len(pages) // 4): scanned += 1; continue   # image-only PDF -> later OCR
        title = it["path"].rsplit("/", 1)[-1][:-4]
        for pi, pg in enumerate(pages, 1):
            for par in paragraphs(pg):
                out.write(json.dumps({"tag": it["tag"], "pr": it["pr"], "doc": it["path"][-160:], "title": title[-120:], "page": pi, "text": par}, ensure_ascii=False) + "\n"); n_par += 1
        n_files += 1
        for g in ("w/x.pdf", "w/x.txt"):
            if os.path.exists(g): os.remove(g)
        if time.time() - t0 > 320 * 60: break
    out.close()
    S3.upload_file("part.jsonl.gz", B, f"s2work/library/text/{name}_{shard:02d}.jsonl.gz")
    print(f"shard {shard}: files {len(items)} text {n_files} scanned {scanned} failed {failed} paragraphs {n_par} in {int(time.time() - t0)} s", flush=True)

def index():
    import sqlite3
    db = sqlite3.connect("lib.db"); db.execute("PRAGMA journal_mode=OFF"); db.execute("PRAGMA synchronous=OFF")
    db.execute("CREATE VIRTUAL TABLE p USING fts5(text, title, tag UNINDEXED, pr UNINDEXED, doc UNINDEXED, page UNINDEXED, tokenize='porter unicode61')")
    seen = set(); n = 0
    for page in S3.get_paginator("list_objects_v2").paginate(Bucket=B, Prefix="s2work/library/text/"):
        for o in page.get("Contents", []):
            S3.download_file(B, o["Key"], "x.gz")
            for line in gzip.open("x.gz", "rt", encoding="utf-8"):
                d = json.loads(line); h = hashlib.md5(d["text"][:300].encode()).digest()
                if h in seen: continue
                seen.add(h); db.execute("INSERT INTO p VALUES (?,?,?,?,?,?)", (d["text"], d["title"], d["tag"], d["pr"], d["doc"], d["page"])); n += 1
    db.commit(); db.execute("INSERT INTO p(p) VALUES('optimize')"); db.commit(); db.close()
    with open("lib.db", "rb") as a, gzip.open("lib.db.gz", "wb", compresslevel=6) as b: b.write(a.read())
    S3.upload_file("lib.db.gz", B, "s2work/library/index/lib.db.gz")
    print(f"index: paragraphs {n}, db {os.path.getsize('lib.db') / 1e9:.2f} GB", flush=True)

if __name__ == "__main__":
    if sys.argv[1] == "text": text_shard(int(sys.argv[2]), int(sys.argv[3]), sys.argv[4] if len(sys.argv) > 4 else "all", sys.argv[5] if len(sys.argv) > 5 else "part")
    elif sys.argv[1] == "index": index()
