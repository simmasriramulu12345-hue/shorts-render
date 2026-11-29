# Phone-trick Shorts prototype, GitHub-runner side (29 Nov 2026). Laptop only writes the job JSON to R2 and dispatches.
#   python pm.py align  <job>   -> cut the 8-trick voice by the voice-kit timing, MMS forced alignment per trick -> <trick>/voice.wav + words.json (R2)
#   python pm.py render <job>   -> deterministic frames of the HTML mock phone (Playwright screenshot per frame) -> ffmpeg -> MP4 (R2)
# Job JSON: R2 s2work/phone_tricks/jobs/<job>.json. R2 keys come from the repo's CF_R2_* secrets (never printed).
import json, os, re, subprocess, sys, time
import boto3
BUCKET = "eduorbex-media"; FPS = 30
def s3(): return boto3.client("s3", endpoint_url=os.environ["CF_R2_ENDPOINT"], aws_access_key_id=os.environ["CF_R2_ACCESS_KEY_ID"],
                              aws_secret_access_key=os.environ["CF_R2_SECRET_ACCESS_KEY"], region_name="auto")
def sh(c): print(">>", c[:160], flush=True); subprocess.run(c, shell=True, check=True)
cmd, job = sys.argv[1], sys.argv[2]
if not re.fullmatch(r"[a-z0-9_-]+", job): sys.exit("bad job name")
J = json.loads(s3().get_object(Bucket=BUCKET, Key=f"s2work/phone_tricks/jobs/{job}.json")["Body"].read())
W = "work"; os.makedirs(W, exist_ok=True); OUT = J["out"]; T0 = time.time(); STAT = {}
def toks(lines): return [w for l in lines for w in l.split()]
def bare(w): return re.sub(r"[,.?!;:]", "", w)

if cmd == "align":
    import numpy as np, soundfile as sf, torch
    from ctc_forced_aligner import load_audio, load_alignment_model, generate_emissions, preprocess_text, get_alignments, get_spans, postprocess_results
    s3().download_file(BUCKET, J["voice"], f"{W}/voice_src"); TM = json.loads(s3().get_object(Bucket=BUCKET, Key=J["timing"])["Body"].read())["paras"]
    sh(f"ffmpeg -y -loglevel error -i {W}/voice_src -ac 1 -ar 48000 -c:a pcm_s16le {W}/voice48.wav")
    y, SR = sf.read(f"{W}/voice48.wav", dtype="int16"); DUR = len(y) / SR
    model, tok = load_alignment_model("cpu", dtype=torch.float32); rep = []
    for k, tr in enumerate(J["tricks"]):
        p = TM[k]; s = max(0.0, p["start"] - 0.15); e = min(DUR, p["end"] + 0.5, TM[k + 1]["start"] - 0.1 if k + 1 < len(TM) else DUR)
        seg = y[int(s * SR):int(e * SR)].astype(np.float32); f = int(0.01 * SR); seg[:f] *= np.linspace(0, 1, f); seg[-f:] *= np.linspace(1, 0, f)
        d = f"{W}/{tr['dir']}"; os.makedirs(d, exist_ok=True); sf.write(f"{d}/voice.wav", seg.astype(np.int16), SR)
        sh(f"ffmpeg -y -loglevel error -i {d}/voice.wav -ac 1 -ar 16000 {d}/v16.wav")
        text = " ".join(tr["lines"]); T = text.split()
        au = load_audio(f"{d}/v16.wav", model.dtype, model.device); em, stv = generate_emissions(model, au, batch_size=4)
        ts, txs = preprocess_text(text, romanize=True, language="tel"); sg, sc, bl = get_alignments(em, ts, tok)
        ws = postprocess_results(txs, get_spans(ts, sg, bl), stv, sc); assert len(ws) == len(T), (tr["dir"], len(ws), len(T))
        words = [{"w": T[i], "s": round(w["start"], 3), "e": round(w["end"], 3)} for i, w in enumerate(ws)]
        gaps = [(round(words[j]["e"], 1), round(words[j + 1]["s"] - words[j]["e"], 1)) for j in range(len(words) - 1) if words[j + 1]["s"] - words[j]["e"] > 1.6]
        squeeze = [round(words[j]["s"], 1) for j in range(len(words) - 9) if words[j + 9]["e"] - words[j]["s"] < 2.2]
        info = {"dir": tr["dir"], "dur": round(len(seg) / SR, 2), "words": len(words), "gaps_gt1.6s": gaps, "squeezed_10w_lt2.2s": squeeze[:5], "cut": [round(s, 2), round(e, 2)]}
        json.dump({"words": words, "line_words": [len(l.split()) for l in tr["lines"]], "dur": info["dur"], "check": info}, open(f"{d}/words.json", "w"), ensure_ascii=False)
        S = s3(); S.upload_file(f"{d}/voice.wav", BUCKET, f"{OUT}{tr['dir']}/voice_te.wav"); S.upload_file(f"{d}/words.json", BUCKET, f"{OUT}{tr['dir']}/words.json")
        rep.append(info); print("ALIGNED", json.dumps(info, ensure_ascii=False), flush=True)
    s3().put_object(Bucket=BUCKET, Key=f"{OUT}align_report.json", Body=json.dumps({"tricks": rep, "align_s": round(time.time() - T0, 1)}, ensure_ascii=False, indent=1).encode())

if cmd == "render":
    from playwright.sync_api import sync_playwright
    for R in J["render"]:
        t0 = time.time(); d = f"{W}/{R['dir']}"; os.makedirs(d, exist_ok=True)
        S = s3(); S.download_file(BUCKET, f"{OUT}{R['dir']}/words.json", f"{d}/words.json"); S.download_file(BUCKET, f"{OUT}{R['dir']}/voice_te.wav", f"{d}/voice.wav")
        WJ = json.load(open(f"{d}/words.json", encoding="utf-8")); words = WJ["words"]; lw = WJ["line_words"]
        starts = [sum(lw[:i]) for i in range(len(lw))]; A = {f"L{i + 1}": words[starts[i]]["s"] for i in range(len(lw))}
        for name, line, token, occ in R["anchors"]:      # tap time = start of the spoken button word; missing word = loud failure, never a guess
            rng = range(starts[line - 1], starts[line - 1] + lw[line - 1]); hits = [i for i in rng if bare(words[i]["w"]).startswith(token)]
            if len(hits) < occ: raise SystemExit(f"ANCHOR MISSING {name}: '{token}' #{occ} not in line {line}")
            A[name] = words[hits[occ - 1]]["s"]
        sents = []; a = 0
        for i, w in enumerate(words):
            if re.search(r"[.?!]$", w["w"]) or i == len(words) - 1 or (i + 1) in starts: sents.append({"a": a, "b": i + 1, "s": words[a]["s"], "e": w["e"]}); a = i + 1
        dur = round(WJ["dur"] + 0.6, 2); data = {"dur": dur, "words": words, "sents": sents, "A": A}
        json.dump(data, open(f"{d}/data.json", "w"), ensure_ascii=False)
        for fn, url in J.get("assets", {}).items():   # official brand files fetched from the company's own site at render time (not stored in the repo)
            os.makedirs(os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets"), exist_ok=True)
            sh(f"curl -sfL -o assets/{fn} '{url}'")
        n = int(dur * FPS); html = os.path.abspath(os.path.join(os.path.dirname(__file__), R["html"]))
        mp4 = f"{d}/{R['name']}.mp4"
        ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "image2pipe", "-framerate", str(FPS), "-c:v", "mjpeg", "-i", "-", "-i", f"{d}/voice.wav",
                               "-af", "apad=pad_dur=1", "-c:v", "libx264", "-preset", "medium", "-crf", "19", "-pix_fmt", "yuv420p", "-r", str(FPS),
                               "-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-t", str(dur), "-movflags", "+faststart", mp4], stdin=subprocess.PIPE)
        checks = R.get("check_times", []); shots = []
        with sync_playwright() as p:
            b = p.chromium.launch(args=["--font-render-hinting=none"]); pg = b.new_page(viewport={"width": 1080, "height": 1920}, device_scale_factor=1)
            pg.add_init_script("window.DATA = " + json.dumps(data, ensure_ascii=False) + ";")
            errs = []; pg.on("pageerror", lambda e: errs.append(str(e))); pg.on("console", lambda m: errs.append(m.text) if m.type == "error" else None)
            pg.goto("file://" + html); pg.evaluate("document.fonts.ready.then(() => true)"); pg.wait_for_timeout(500)
            fonts = pg.evaluate("[...document.fonts].filter(f => f.status == 'loaded').map(f => f.family)")
            print("fonts loaded:", fonts, "| telugu check:", pg.evaluate("document.fonts.check('62px \"Noto Sans Telugu\"', 'తెలుగు')"), flush=True)
            if errs: raise SystemExit("PAGE ERRORS: " + " | ".join(errs[:5]))
            tf = time.time()
            for i in range(n):
                t = i / FPS; pg.evaluate(f"render({t:.4f})"); jpg = pg.screenshot(type="jpeg", quality=92); ff.stdin.write(jpg)
                for c in checks:
                    if abs(t - c) < 0.5 / FPS: fn = f"{d}/check_{c:05.1f}.jpg"; open(fn, "wb").write(jpg); shots.append(fn)
                if i % 300 == 0: print(f"frame {i}/{n} {time.time() - tf:.0f}s", flush=True)
                if errs: raise SystemExit("PAGE ERRORS: " + " | ".join(errs[:5]))
            STAT["frames_s"] = round(time.time() - tf, 1); b.close()
        ff.stdin.close(); assert ff.wait() == 0, "ffmpeg failed"
        STAT.update({"render_total_s": round(time.time() - t0, 1), "frames": n, "video_s": dur, "anchors": A})
        S = s3(); key = f"{OUT}{R['dir']}/{R['name']}.mp4"; S.upload_file(mp4, BUCKET, key, ExtraArgs={"ContentType": "video/mp4"})
        for fn in shots: S.upload_file(fn, BUCKET, f"{OUT}{R['dir']}/checks/{os.path.basename(fn)}", ExtraArgs={"ContentType": "image/jpeg"})
        S.put_object(Bucket=BUCKET, Key=f"{OUT}{R['dir']}/render_stats.json", Body=json.dumps(STAT, ensure_ascii=False, indent=1).encode())
        print("RENDERED", key, json.dumps({k: v for k, v in STAT.items() if k != "anchors"}), flush=True)
