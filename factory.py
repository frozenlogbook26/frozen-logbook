import gc, os, re, sys, json, time, random, shutil, inspect, asyncio, subprocess
from datetime import datetime, timezone, timedelta
from pathlib import Path
from io import BytesIO
import requests, numpy as np, cv2, edge_tts
from scipy import signal
from scipy.io import wavfile
from PIL import Image, ImageDraw, ImageFont, ImageEnhance, ImageFilter
from google.oauth2.credentials import Credentials
from google.auth.transport.requests import Request
from googleapiclient.discovery import build
from googleapiclient.http import MediaFileUpload

MODE = os.getenv("MODE", "test").strip().lower()
EVENT_NAME = os.getenv("GITHUB_EVENT_NAME", "workflow_dispatch").strip().lower()
GEMINI_API_KEY = os.environ["GEMINI_API_KEY"]
YT_CLIENT_ID = os.environ["YT_CLIENT_ID"]
YT_CLIENT_SECRET = os.environ["YT_CLIENT_SECRET"]
YT_REFRESH_TOKEN = os.environ["YT_REFRESH_TOKEN"]
TG_BOT_TOKEN = os.environ["TG_BOT_TOKEN"]
TG_CHAT_ID = os.environ["TG_CHAT_ID"]

VOICE_NAME, VOICE_RATE, VOICE_PITCH = "en-US-AndrewMultilingualNeural", "-7%", "-2Hz"
VOICE_POOL = [
    (VOICE_NAME, VOICE_RATE, VOICE_PITCH),
    ("en-US-AndrewMultilingualNeural", VOICE_RATE, "+0Hz"),
    ("en-US-BrianMultilingualNeural", VOICE_RATE, VOICE_PITCH),
    ("en-US-BrianMultilingualNeural", VOICE_RATE, "+0Hz"),
    ("en-US-ChristopherNeural", VOICE_RATE, VOICE_PITCH),
    ("en-US-GuyNeural", VOICE_RATE, "+0Hz"),
    ("en-US-EricNeural", "+0%", "+0Hz"),
]
FPS = 24
CHAPTERS_COUNT = 2 if MODE == "test" else 10
WORDS_PER_CHAPTER = 180 if MODE == "test" else 760
SCENE_TARGET_SEC = 16.0 if MODE == "test" else 36.0
PRIVACY_STATUS = "unlisted" if MODE == "test" else "public"
WORK_DIR, TOPICS_FILE = Path("work_build"), Path("topics.json")
WIKI_API = "https://commons.wikimedia.org/w/api.php"
HEADERS = {"User-Agent": "TheFrozenLogbookBot/2.5 (https://github.com/frozenlogbook26/frozen-logbook)"}

BAD_TD = ["map of", "locator", "chart", "diagram", "logo", "icon", "coat of arms", "flag of", "stamp", "seal", "signature", "autograph", "plaque", "coin", "medal", "satellite", "nasa", "modis", "landsat", "usgs", "esa", "view from above", "orbit", "helicopter", "highway", "airport", "parking", "tourist", "cruise ship", "museum interior", "exhibition", "tombstone", "memorial", "statue", "bust", "newspaper", "front page", "title page", "book cover", "manuscript", "certificate", "blueprint", "floor plan", "timetable", "ticket", "menu", "postcard text", "letter from", "diary page"]
BAD_COVER = ["sketch", "pencil", "line art", "diagram", "chart", "headshot", "bust", "relic", "artifact", "grave", "museum", "text", "plaque", "map"]
BAD_CAM = ["canon eos", "nikon d", "sony ilce", "sony a7", "iphone", "gopro", "drone", "dji"]


def log(msg: str):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def run_cmd(cmd, cwd=None):
    res = subprocess.run(cmd, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"CMD failed: {' '.join(cmd)}\n{res.stderr[-1000:]}")
    return res.stdout


def get_duration(path: Path) -> float:
    return float(run_cmd(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "default=noprint_wrappers=1:nokey=1", str(path)]).strip())


def load_font(size: int, bold=True, sans=False):
    paths = ["/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"] if sans else [
        "/usr/share/fonts/truetype/liberation/LiberationSerif-Bold.ttf" if bold else "/usr/share/fonts/truetype/liberation/LiberationSerif-Regular.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSerif-Bold.ttf" if bold else "/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf"
    ]
    for p in paths:
        if os.path.exists(p):
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def format_ts_yt(sec: float) -> str:
    h, rem = divmod(int(sec), 3600)
    m, s = divmod(rem, 60)
    return f"{h}:{m:02d}:{s:02d}" if h > 0 else f"{m:02d}:{s:02d}"


def format_ts_ass(sec: float) -> str:
    cs = max(0, int(round(sec * 100)))
    h, rem = divmod(cs, 360000)
    m, rem = divmod(rem, 6000)
    s, c = divmod(rem, 100)
    return f"{h}:{m:02d}:{s:02d}.{c:02d}"


def send_telegram(text: str):
    try:
        requests.post(f"https://api.telegram.org/bot{TG_BOT_TOKEN}/sendMessage", json={"chat_id": TG_CHAT_ID, "text": text, "disable_web_page_preview": False}, timeout=20)
    except Exception:
        pass


def pick_gemini_models() -> list:
    bad = ("tts", "image", "audio", "live", "native", "robotics", "computer", "custom")
    cands = []
    try:
        r = requests.get(f"https://generativelanguage.googleapis.com/v1beta/models?key={GEMINI_API_KEY}", timeout=30)
        r.raise_for_status()
        for m in r.json().get("models", []):
            name = m.get("name", "").replace("models/", "")
            low = name.lower()
            if "generateContent" in m.get("supportedGenerationMethods", []) and "flash" in low and not any(x in low for x in bad):
                sc = 95 if "2.5-flash" in low and "lite" not in low else 86 if "2.5-flash-lite" in low else 82 if "2.0-flash" in low and "lite" not in low else 78 if "3" in low else 74 if "2.0-flash-lite" in low else 50
                cands.append((sc - (25 if ("preview" in low or "exp" in low) else 0), name))
    except Exception:
        pass
    models = [n for _, n in sorted(cands, reverse=True)]
    for fb in ("gemini-2.5-flash", "gemini-2.5-flash-lite", "gemini-2.0-flash"):
        if fb not in models:
            models.append(fb)
    return models[:6]


def call_gemini(models: list, prompt: str, temp=0.75, max_tok=8192, json_mode=False) -> str:
    last_err = "unknown"
    for rnd in range(3):
        for model in models:
            url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={GEMINI_API_KEY}"
            cfg = {"temperature": temp, "maxOutputTokens": max_tok}
            if json_mode:
                cfg["responseMimeType"] = "application/json"
            payload = {"contents": [{"parts": [{"text": prompt}]}], "generationConfig": cfg}
            try:
                r = requests.post(url, json=payload, timeout=150)
                if r.status_code == 400 and json_mode:
                    cfg.pop("responseMimeType", None)
                    r = requests.post(url, json=payload, timeout=150)
                if r.status_code in (429, 500, 502, 503, 504):
                    last_err = f"{model} HTTP {r.status_code}"
                    time.sleep(6 if r.status_code != 429 else 10)
                    continue
                if r.status_code in (400, 404):
                    continue
                r.raise_for_status()
                txt = "".join(p.get("text", "") for p in r.json()["candidates"][0]["content"]["parts"] if not p.get("thought")).strip()
                if txt:
                    return txt
            except Exception as e:
                last_err = f"{model}: {e}"
                time.sleep(5)
        time.sleep(15 * (rnd + 1))
    raise RuntimeError(f"Gemini failed ({last_err})")


def parse_json_safe(text: str, expect_list=False):
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip(), flags=re.I)
    m = re.search(r"\[.*\]" if expect_list else r"\{.*\}", cleaned, flags=re.S)
    raw = m.group(0) if m else cleaned
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return json.loads(raw, strict=False)


def refill_topics(models: list, existing: list) -> list:
    used = "; ".join(t.get("title_topic", "") for t in existing[-50:])
    prompt = f'Generate 10 famous real 18th-20th century polar or maritime expeditions/shipwrecks. NEVER repeat: {used}. Return STRICT JSON ARRAY of 10 objects: [{{"id":"id","title_topic":"Name (Year): Subtitle","era":"YYYY","cover_queries":["2 Wikimedia queries"],"expedition_queries":["5 Wikimedia queries"],"painting_queries":["2 painting queries"],"location_queries":["2 landscape queries"],"done":false}}]'
    arr = parse_json_safe(call_gemini(models, prompt, 0.8, 8192, True), True)
    seen, added = {t.get("id") for t in existing}, []
    for item in arr:
        if isinstance(item, dict) and item.get("title_topic"):
            tid = item.get("id") or f"auto_{int(time.time())}_{len(added)}"
            if tid in seen:
                tid = f"{tid}_{len(added)}"
            item["id"], item["done"] = tid, False
            item.setdefault("era", "19th Century")
            added.append(item); seen.add(tid)
    return added


def generate_blueprint(models: list, topic: dict) -> dict:
    prompt = f"""YouTube documentary strategist for "The Frozen Logbook". Topic: {topic['title_topic']} | Era: {topic['era']} | Chapters: {CHAPTERS_COUNT}.
Return STRICT VALID JSON ONLY (escape newlines as \\n):
{{"yt_title":"High-CTR title under 82 chars","cover_line1":"1-2 PUNCHY UPPERCASE WORDS (max 11 chars)","cover_line2":"1-2 PUNCHY UPPERCASE WORDS (max 12 chars) for yellow line, never repeat yt_title","cover_badge":"Short tag under 18 chars (e.g. '{topic['era']} • TRUE STORY')","yt_description_intro":"2 gripping paragraphs separated by \\n\\n","tags":["12 lowercase tags"],"extra_wiki_queries":["5 Wikimedia queries for real crew/ship/camp photos"],"chapters":[{{"number":1,"title":"3-5 word title","focus":"1-2 sentences on real crew, dates, events."}}]}}"""
    for attempt in range(3):
        try:
            data = parse_json_safe(call_gemini(models, prompt, 0.72, 8192, True))
            if isinstance(data, dict) and data.get("chapters"):
                data.setdefault("yt_title", topic["title_topic"][:82])
                data.setdefault("yt_description_intro", f"The true story of {topic['title_topic']}.")
                data.setdefault("tags", ["history", "documentary", "maritime", "polar", "expedition"])
                data.setdefault("extra_wiki_queries", [])
                return data
        except Exception:
            if attempt == 2:
                raise
            time.sleep(3)
    raise RuntimeError("Blueprint failed")


def generate_chapter_paragraphs(models: list, topic: dict, ch: dict, num: int, total: int) -> list:
    prompt = f"""Write Chapter {num} of {total} for a cinematic English documentary on "{topic['title_topic']}" ({topic['era']}). Chapter: {ch['title']} — {ch['focus']}.
RULES: 1) ~{WORDS_PER_CHAPTER} words in paragraphs of 2-4 sentences separated by a blank line. 2) Focus on real crew, captain, daily life, equipment, rations, logbooks, dates, temperatures. 3) Start EVERY paragraph with [MOOD: mystery], [MOOD: tense], [MOOD: sad], or [MOOD: hopeful]. 4) Only spoken prose outside the tag, no headings/markdown."""
    text = call_gemini(models, prompt, 0.76, 8192)
    res, mood = [], "mystery"
    for p in re.split(r"\n\s*\n", text):
        p = p.strip()
        if not p:
            continue
        m = re.match(r"^\s*\[MOOD\s*:\s*(sad|tense|mystery|hopeful)\]\s*", p, flags=re.I)
        if m:
            mood, p = m.group(1).lower(), p[m.end():].strip()
        p = re.sub(r"\s+", " ", re.sub(r"[*_#>`]", "", re.sub(r"\[.*?\]", "", p))).strip()
        if len(p) >= 20 and not (not res and ("chapter" in p.lower() or ch["title"].lower() in p.lower()) and len(p) < 85):
            res.append((mood, p))
    return res or [("mystery", f"In {topic['era']}, the expedition set out into the frozen unknown.")]


def search_wikimedia(query: str, limit=35) -> list:
    try:
        r = requests.get(WIKI_API, params={"action": "query", "format": "json", "generator": "search", "gsrsearch": f"filetype:bitmap {query}", "gsrnamespace": 6, "gsrlimit": limit, "prop": "imageinfo", "iiprop": "url|size|mime|extmetadata", "iiurlwidth": 1920}, headers=HEADERS, timeout=25)
        r.raise_for_status()
        return list(r.json().get("query", {}).get("pages", {}).values())
    except Exception:
        return []


def score_wiki_item(page: dict, kind: str, kw: list) -> tuple:
    il = page.get("imageinfo", [])
    if not il or il[0].get("mime") not in ("image/jpeg", "image/png"):
        return False, -999, ""
    info = il[0]
    w, h = info.get("width", 0), info.get("height", 0)
    ratio = w / max(h, 1)
    if w < 780 or h < 450 or ratio < 1.05 or ratio > 2.50:
        return False, -999, ""
    td = (page.get("title", "") + " " + re.sub(r"<[^>]+>", " ", info.get("extmetadata", {}).get("ImageDescription", {}).get("value", ""))).lower()
    if any(b in td for b in BAD_TD):
        return False, -999, ""
    hits = sum(1 for k in kw if k in td)
    sc = (22 if 1.3 <= ratio <= 1.95 else 0) + (18 if w >= 1400 else 10 if w >= 1000 else 0) + min(hits, 3) * 24
    if kind == "cover":
        if w < 900 or ratio < 1.15 or any(b in td for b in BAD_COVER):
            return False, -999, ""
        sc += 35 if any(k in td for k in ("ship", "ice", "antarctic", "arctic", "expedition", "titanic", "ocean", "storm", "painting", "camp")) else 0
    elif kind == "expedition":
        if any(c in td for c in BAD_CAM) and hits == 0:
            return False, -999, ""
        sc += (26 if any(k in td for k in ("expedition", "crew", "ship", "captain", "hut", "camp", "sledge", "dogs", "deck", "party", "officer", "antarctic", "arctic", "18", "19")) else 0) - (20 if ("sketch" in td or "pencil" in td) else 0)
    elif kind == "painting":
        sc += (38 if any(k in td for k in ("painting", "oil", "canvas", "watercolor", "illustration", "lithograph", "engraving", "aivazovsky", "bradford")) else 0) + (22 if any(k in td for k in ("ship", "sea", "ice", "storm", "arctic", "antarctic", "expedition", "ocean", "iceberg")) else 0)
    else:
        if w < 1100:
            return False, -999, ""
        sc += 30 if any(k in td for k in ("ice", "glacier", "arctic", "antarctic", "sea", "ocean", "iceberg", "snow", "mountain", "fjord", "storm", "ship", "coast")) else 0
    return True, sc, info.get("thumburl") or info.get("url", "")


def download_unique(url: str, dest: Path, hashes: list) -> bool:
    try:
        r = requests.get(url, headers=HEADERS, timeout=25)
        r.raise_for_status()
        img = Image.open(BytesIO(r.content)).convert("RGB")
        if img.width < 750 or img.height < 430:
            return False
        sm = np.asarray(img.convert("L").resize((9, 8), Image.Resampling.BILINEAR), dtype=np.int16)
        dh = 0
        for b in (sm[:, 1:] > sm[:, :-1]).flatten():
            dh = (dh << 1) | int(b)
        if any((dh ^ o).bit_count() <= 7 for o in hashes):
            return False
        img.save(dest, "JPEG", quality=93)
        hashes.append(dh)
        return True
    except Exception:
        return False


def cover_drama(path: Path) -> float:
    arr = np.asarray(Image.open(path).convert("RGB").resize((320, 180)), dtype=np.float32) / 255.0
    l = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]
    ml = float(np.mean(l))
    return float(np.std(l)) * 130.0 + float(np.mean(l < 0.38)) * 45.0 + float(np.mean(np.max(arr, axis=2) - np.min(arr, axis=2))) * 45.0 - (60.0 if ml > 0.72 else 30.0 if ml < 0.08 else 0.0)


def collect_media(topic: dict, extra: list, img_dir: Path) -> dict:
    img_dir.mkdir(parents=True, exist_ok=True)
    stop = {"the", "and", "for", "with", "into", "from", "that", "their", "lost", "last", "most", "famous", "how", "why", "who", "men", "years", "months", "hours", "story", "stories", "tragedy", "mystery", "voyage", "expedition", "race", "pole", "ice", "sea", "ship", "history"}
    kw = list(dict.fromkeys(w for w in re.findall(r"[a-zA-Z]{4,}", topic["title_topic"].lower()) if w not in stop))
    used, hashes = set(), []

    def gather(queries: list, kind: str, target: int) -> list:
        cands, seen_q = [], set()
        for q in queries:
            for p in search_wikimedia(q, 35):
                ok, sc, url = score_wiki_item(p, kind, kw)
                if ok and url and url not in used and url not in seen_q:
                    seen_q.add(url); cands.append((sc, url))
            time.sleep(0.25)
        saved = []
        for _, url in sorted(cands, reverse=True):
            if len(saved) >= target:
                break
            out = img_dir / f"{kind}_{len(saved):03d}.jpg"
            if download_unique(url, out, hashes):
                used.add(url); saved.append(out)
        log(f"Collected [{kind}]: {len(saved)}")
        return saved

    cover_q = topic.get("cover_queries") or [topic["title_topic"]]
    exp_q = list(topic.get("expedition_queries") or []) + list(extra or [])
    paint_q = list(topic.get("painting_queries") or []) + ["William Bradford Arctic ship painting", "Icebergs sailing ship oil painting", "19th century polar ship ice painting", "stormy sea sailing ship oil painting"]
    loc_q = list(topic.get("location_queries") or [])
    if MODE == "prod":
        exp_q += ["polar expedition crew ship 1910 photograph", "antarctic expedition explorers sledging camp 1912", "historic ocean steamship crew deck 1910"]
        loc_q += ["Antarctica icebergs ocean dramatic light", "Arctic sea ice glacier dramatic landscape", "North Atlantic stormy waves dark ocean"]

    cov = gather(cover_q + paint_q[:2], "cover", 5)
    exp = gather(exp_q, "expedition", 8 if MODE == "test" else 42)
    pnt = gather(paint_q, "painting", 4 if MODE == "test" else 18)
    loc = gather(loc_q, "location", 4 if MODE == "test" else 22)
    if not (exp or pnt or loc):
        loc = gather(["Antarctica icebergs ocean", "sailing ship ocean storm", "Arctic glacier sea"], "location", 10)
    best_cov = sorted([(cover_drama(p), p) for p in cov], reverse=True)[0][1] if cov else (exp or pnt or loc)[0]
    return {"cover": best_cov, "expedition": exp, "painting": pnt, "location": loc}


def grade_styled(src: Path, dst: Path, style: str, w=2304, h=1296):
    im = Image.open(src).convert("RGB")
    sr, dr = im.width / im.height, w / h
    nw, nh = (int(round(h * sr)), h) if sr > dr else (w, int(round(w / sr)))
    im = im.resize((nw, nh), Image.Resampling.LANCZOS).crop(((nw - w) // 2, (nh - h) // 2, (nw + w) // 2, (nh + h) // 2))
    pr = np.asarray(im.resize((120, 68)), dtype=np.float32) / 255.0
    is_bw = float(np.mean(np.max(pr, axis=2) - np.min(pr, axis=2))) < 0.065

    if style == "cover":
        im = ImageEnhance.Color(ImageEnhance.Contrast(im.filter(ImageFilter.UnsharpMask(2.2, 155, 3))).enhance(1.28)).enhance(1.12 if not is_bw else 0.5)
    elif style == "expedition":
        im = ImageEnhance.Contrast(im.filter(ImageFilter.UnsharpMask(1.8, 130, 3))).enhance(1.16)
        if not is_bw:
            im = ImageEnhance.Color(im).enhance(1.06)
    elif style == "painting":
        im = ImageEnhance.Color(ImageEnhance.Contrast(im.filter(ImageFilter.UnsharpMask(1.6, 115, 3))).enhance(1.15)).enhance(1.08)
    else:
        im = ImageEnhance.Color(ImageEnhance.Contrast(im.filter(ImageFilter.UnsharpMask(1.4, 105, 4))).enhance(1.14)).enhance(0.90)

    arr = np.clip(np.asarray(im, dtype=np.float32) / 255.0, 0.0, 1.0)
    sm = 0.40 if style == "cover" else 0.26
    arr = arr * arr * (3.0 - 2.0 * arr) * sm + arr * (1.0 - sm)
    l = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]
    sh, hi = np.clip(1.0 - l * 1.45, 0.0, 1.0), np.clip((l - 0.58) * 1.8, 0.0, 1.0)

    if style == "cover":
        if is_bw:
            arr[:, :, 0], arr[:, :, 1], arr[:, :, 2] = l * 0.84 + hi * 0.05, l * 0.96 + sh * 0.02, l * 1.08 + sh * 0.08
        else:
            arr[:, :, 0] += -sh * 0.055 + hi * 0.025; arr[:, :, 1] += sh * 0.015 + hi * 0.015; arr[:, :, 2] += sh * 0.095 + hi * 0.020
        arr *= 0.94
    elif style == "expedition" and is_bw:
        arr[:, :, 0], arr[:, :, 1], arr[:, :, 2] = l - sh * 0.015 + hi * 0.012, l + hi * 0.006, l + sh * 0.022
        arr *= 0.93
    elif style == "location":
        arr[:, :, 0] += -sh * 0.045; arr[:, :, 1] += sh * 0.008; arr[:, :, 2] += sh * 0.055 + hi * 0.015
        arr *= 0.91
    else:
        arr[:, :, 0] += -sh * 0.02 + hi * 0.018; arr[:, :, 2] += sh * 0.025
        arr *= 0.93

    yy, xx = np.ogrid[:h, :w]
    arr *= np.clip(1.0 - (0.32 if style == "cover" else 0.28) * (((xx - w / 2.0) / (w / 2.0)) ** 2 + ((yy - h / 2.0) / (h / 2.0)) ** 2), 0.42, 1.0).astype(np.float32)[:, :, None]
    if style == "expedition":
        arr += np.random.default_rng(42).normal(0.0, 0.010, (h, w, 1)).astype(np.float32)
    Image.fromarray((np.clip(arr, 0.0, 1.0) * 255.0).astype(np.uint8)).save(dst, "JPEG", quality=93)


def make_chapter_card(num: int, title: str, era: str, dst: Path):
    w, h = 2304, 1296
    rad = np.sqrt((np.linspace(0, 1, w, dtype=np.float32)[None, :] - 0.5) ** 2 + (np.linspace(0, 1, h, dtype=np.float32)[:, None] - 0.5) ** 2)
    bg = np.stack([np.clip(14 - rad * 11, 4, 22), np.clip(24 - rad * 16, 8, 34), np.clip(36 - rad * 22, 14, 48)], axis=2)
    img = Image.fromarray(np.clip(bg + np.random.default_rng(num).normal(0, 2.4, (h, w, 1)), 0, 255).astype(np.uint8))
    d = ImageDraw.Draw(img)
    rom = ["I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X", "XI", "XII"]
    fs, fm, fe, gold = load_font(40, False), load_font(86, True), load_font(32, False), (242, 208, 107)
    t1 = f"CHAPTER  {rom[num - 1] if num <= len(rom) else num}"
    d.text(((w - d.textbbox((0, 0), t1, font=fs)[2]) // 2, 470), t1, font=fs, fill=(178, 200, 218))
    d.line([(w // 2 - 170, 545), (w // 2 + 170, 545)], fill=gold, width=3)
    t2 = title.upper()
    if d.textbbox((0, 0), t2, font=fm)[2] > 1880:
        fm = load_font(66, True)
    d.text(((w - d.textbbox((0, 0), t2, font=fm)[2]) // 2, 588), t2, font=fm, fill=gold)
    t3 = f"THE FROZEN LOGBOOK  •  {era}"
    d.text(((w - d.textbbox((0, 0), t3, font=fe)[2]) // 2, 742), t3, font=fe, fill=(130, 152, 168))
    img.save(dst, "JPEG", quality=93)


def make_thumbnail(cover_src: Path, line1: str, line2: str, badge_txt: str, dst: Path):
    w, h = 1280, 720
    tmp = dst.parent / "_cover_graded.jpg"
    grade_styled(cover_src, tmp, "cover", w, h)
    base = Image.open(tmp).convert("RGBA")
    xx, yy = np.linspace(0, 1, w, dtype=np.float32)[None, :], np.linspace(0, 1, h, dtype=np.float32)[:, None]
    grad = np.zeros((h, w, 4), dtype=np.uint8)
    grad[:, :, 0], grad[:, :, 1], grad[:, :, 2] = 6, 13, 22
    grad[:, :, 3] = np.clip(np.maximum(np.clip((0.66 - xx) / 0.66, 0, 1) ** 1.45 * 225, np.clip((yy - 0.55) / 0.45, 0, 1) ** 1.6 * 135), 0, 230).astype(np.uint8)
    img = Image.alpha_composite(base, Image.fromarray(grad, "RGBA"))

    badge, fb = badge_txt.upper().strip()[:22], load_font(30, True, True)
    d0 = ImageDraw.Draw(img)
    bb = d0.textbbox((0, 0), badge, font=fb)
    bl = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    ImageDraw.Draw(bl).rounded_rectangle([(64, 62), (100 + bb[2] - bb[0], 84 + bb[3] - bb[1])], radius=6, fill=(198, 34, 34, 240))
    ImageDraw.Draw(bl).text((82, 70), badge, font=fb, fill=(255, 255, 255, 255))
    img = Image.alpha_composite(img, bl)

    lines = [x for x in (line1.upper().strip()[:14], line2.upper().strip()[:15]) if x]
    fs = 118 if len(lines) == 2 else 128
    f_big = load_font(fs, True, True)
    while fs > 74 and max(d0.textbbox((0, 0), ln, font=f_big)[2] for ln in lines) > 760:
        fs -= 6; f_big = load_font(fs, True, True)
    ls = int(fs * 1.12)
    y0, xt = int(h * 0.52 - (len(lines) * ls) * 0.35), 92

    ac = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    ImageDraw.Draw(ac).rounded_rectangle([(64, y0 + 12), (76, y0 + len(lines) * ls - 10)], radius=4, fill=(255, 206, 52, 255))
    img = Image.alpha_composite(img, ac)
    sh = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    for i, ln in enumerate(lines):
        ImageDraw.Draw(sh).text((xt + 5, y0 + i * ls + 7), ln, font=f_big, fill=(0, 0, 0, 235), stroke_width=8, stroke_fill=(0, 0, 0, 235))
    img = Image.alpha_composite(img, sh.filter(ImageFilter.GaussianBlur(7)))
    tl = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    for i, ln in enumerate(lines):
        ImageDraw.Draw(tl).text((xt, y0 + i * ls), ln, font=f_big, fill=(255, 255, 255, 255) if i == 0 else (255, 208, 56, 255), stroke_width=4, stroke_fill=(8, 14, 22, 255))
    Image.alpha_composite(img, tl).convert("RGB").save(dst, "JPEG", quality=94)


def synth_mood_seg(mood: str, dur: float, sr: int, seed: int) -> tuple:
    n, rng = max(1, int(round(dur * sr))), np.random.default_rng(seed)
    t = np.linspace(0, dur, n, dtype=np.float32)
    M = {
        "sad": ([(73.42, 146.83, 174.61, 220.0), (58.27, 116.54, 174.61, 220.0), (98.0, 146.83, 174.61, 233.08), (55.0, 110.0, 146.83, 220.0)], [293.66, 329.63, 349.23, 440.0, 523.25, 587.33], 620.0, 6.5, (3.2, 5.2), 0.0),
        "tense": ([(65.41, 130.81, 155.56, 196.0), (69.3, 138.59, 164.81, 207.65), (61.74, 123.47, 146.83, 185.0), (65.41, 130.81, 155.56, 196.0)], [261.63, 277.18, 311.13, 392.0, 415.3], 500.0, 5.5, (3.8, 6.2), 0.28),
        "mystery": ([(55.0, 110.0, 164.81, 246.94), (87.31, 130.81, 164.81, 220.0), (82.41, 123.47, 164.81, 246.94), (73.42, 110.0, 164.81, 220.0)], [329.63, 392.0, 440.0, 493.88, 587.33, 659.25], 680.0, 7.0, (2.8, 4.8), 0.0),
        "hopeful": ([(82.41, 123.47, 196.0, 246.94), (65.41, 130.81, 196.0, 246.94), (98.0, 146.83, 196.0, 246.94), (73.42, 146.83, 196.0, 220.0)], [392.0, 440.0, 493.88, 587.33, 659.25, 783.99], 840.0, 6.0, (2.2, 3.8), 0.0)
    }
    chords, notes, lpf, step, gap, pulse = M.get(mood, M["mystery"])
    pl, pr, pos, ci = np.zeros(n, dtype=np.float32), np.zeros(n, dtype=np.float32), 0.0, 0
    while pos < dur:
        sl = min(step + 1.8, dur - pos)
        if sl < 0.3:
            break
        i0 = int(pos * sr)
        ml = min(int(sl * sr), n - i0)
        tt = np.linspace(0, ml / sr, ml, dtype=np.float32)
        fd, env = min(int(1.4 * sr), ml // 2), np.ones(ml, dtype=np.float32)
        if fd > 0:
            env[:fd], env[-fd:] = np.linspace(0, 1, fd, dtype=np.float32), np.linspace(1, 0, fd, dtype=np.float32)
        cv = np.cumsum(1.0 + 0.0018 * np.sin(2 * np.pi * 0.22 * tt)) / sr
        sl_a, sr_a = np.zeros(ml, dtype=np.float32), np.zeros(ml, dtype=np.float32)
        for k, f0 in enumerate(chords[ci % len(chords)]):
            wa, p1, p2 = (0.34 if k == 0 else 0.22), 2 * np.pi * (f0 - 0.18) * cv, 2 * np.pi * (f0 + 0.18) * cv
            sl_a += wa * (np.sin(p1) + 0.42 * np.sin(2 * p1) + 0.18 * np.sin(3 * p1))
            sr_a += wa * (np.sin(p2) + 0.42 * np.sin(2 * p2) + 0.18 * np.sin(3 * p2))
        pl[i0:i0 + ml] += sl_a * env; pr[i0:i0 + ml] += sr_a * env
        pos += step; ci += 1
    if pulse > 0:
        pe = 1.0 - pulse * (0.5 + 0.5 * np.sin(2 * np.pi * 0.55 * t))
        pl *= pe; pr *= pe
    sos = signal.butter(3, lpf / (sr / 2.0), btype="low", output="sos")
    pl, pr = signal.sosfilt(sos, pl).astype(np.float32), signal.sosfilt(sos, pr).astype(np.float32)

    nl, nr, pp = np.zeros(n, dtype=np.float32), np.zeros(n, dtype=np.float32), float(rng.uniform(0.6, 1.8))
    while pp < dur - 0.8:
        nf, i0 = float(rng.choice(notes)), int(pp * sr)
        ml = min(int(min(3.4, dur - pp) * sr), n - i0)
        tt = np.linspace(0, ml / sr, ml, dtype=np.float32)
        wv = (np.sin(2 * np.pi * nf * tt) * 0.65 + np.sin(4 * np.pi * nf * tt) * 0.24 * np.exp(-tt * 2.8)) * (np.minimum(tt / 0.038, 1.0) * np.exp(-tt * 1.45)).astype(np.float32) * 0.30
        pan = float(rng.uniform(0.28, 0.72))
        nl[i0:i0 + ml] += wv * (1.0 - pan); nr[i0:i0 + ml] += wv * pan
        pp += float(rng.uniform(gap[0], gap[1]))
    sosp = signal.butter(2, 1350 / (sr / 2.0), btype="low", output="sos")
    return pl * 0.42 + signal.sosfilt(sosp, nl).astype(np.float32) * 0.85, pr * 0.42 + signal.sosfilt(sosp, nr).astype(np.float32) * 0.85


def build_soundscape(total_dur: float, card_dur: float, mood_tl: list, out_wav: Path, chap_idx: int):
    sr, n = 24000, int(round(total_dur * 24000))
    ml, mr, merged = np.zeros(n, dtype=np.float32), np.zeros(n, dtype=np.float32), []
    for st, en, md in mood_tl:
        if merged and merged[-1][2] == md:
            merged[-1] = (merged[-1][0], en, md)
        else:
            merged.append((st, en, md))
    for idx, (st, en, md) in enumerate(merged):
        s0, s1 = max(card_dur - 1.2, st - (1.2 if idx > 0 else 0.0)), min(total_dur, en + (1.2 if idx < len(merged) - 1 else 1.5))
        if s1 - s0 < 0.5:
            continue
        sl, sr_c = synth_mood_seg(md, s1 - s0, sr, chap_idx * 100 + idx)
        i0 = int(s0 * sr)
        ln = min(len(sl), n - i0)
        fd, env = min(int(2.4 * sr), ln // 2), np.ones(ln, dtype=np.float32)
        if fd > 0:
            env[:fd], env[-fd:] = np.linspace(0, 1, fd, dtype=np.float32), np.linspace(1, 0, fd, dtype=np.float32)
        ml[i0:i0 + ln] += sl[:ln] * env; mr[i0:i0 + ln] += sr_c[:ln] * env

    rn, rng_r = int(sr * 2.0), np.random.default_rng(777)
    renv = np.exp(-np.linspace(0, 2.0, rn, dtype=np.float32) * 3.1)
    sos_r = signal.butter(2, 1600 / (sr / 2.0), btype="low", output="sos")
    irl = signal.sosfilt(sos_r, rng_r.normal(0, 1, rn).astype(np.float32) * renv).astype(np.float32)
    irr = signal.sosfilt(sos_r, rng_r.normal(0, 1, rn).astype(np.float32) * renv).astype(np.float32)
    irl /= (np.sqrt(np.sum(irl ** 2)) + 1e-8); irr /= (np.sqrt(np.sum(irr ** 2)) + 1e-8)
    ml = ml * 0.52 + signal.oaconvolve(ml, irl, mode="full")[:n].astype(np.float32) * 0.48
    mr = mr * 0.52 + signal.oaconvolve(mr, irr, mode="full")[:n].astype(np.float32) * 0.48
    pk = max(float(np.max(np.abs(ml))), float(np.max(np.abs(mr))), 1e-6)
    ml, mr = ml / pk * 0.24, mr / pk * 0.24

    wd = min(4.6, card_dur + 0.3)
    wn = min(int(sr * wd), n)
    tw, pt = np.linspace(0, wd, wn, dtype=np.float32), 1.9
    we = np.where(tw < pt, (tw / pt) ** 1.7, np.exp(-((tw - pt) / 1.15) ** 1.4)).astype(np.float32)
    ph = 2 * np.pi * np.cumsum(38.0 + 28.0 * np.exp(-((tw - pt) / 1.1) ** 2)) / sr
    sub = (np.sin(ph) * 0.65 + np.sin(2 * ph) * 0.22) * we
    wnoise = np.random.default_rng(101).normal(0, 1, wn).astype(np.float32)
    wh = (signal.sosfilt(signal.butter(3, 240 / (sr / 2.0), btype="low", output="sos"), wnoise) * 1.4 + signal.sosfilt(signal.butter(3, [220 / (sr / 2.0), 820 / (sr / 2.0)], btype="band", output="sos"), wnoise) * 2.2 * np.exp(-((tw - pt) / 0.75) ** 2)) * we
    sh = (np.sin(2 * np.pi * 110.0 * tw) * 0.14 + np.sin(2 * np.pi * 164.81 * tw) * 0.09) * (we ** 1.3)
    ml[:wn] += ((sub + wh * 0.55 + sh) * 0.42).astype(np.float32)
    mr[:wn] += ((sub + np.roll(wh, int(sr * 0.018)) * 0.55 + sh * 0.95) * 0.42).astype(np.float32)

    rng, t = np.random.default_rng(chap_idx + 500), np.linspace(0, total_dur, n, dtype=np.float32)
    sos_w = signal.butter(3, [48 / (sr / 2.0), 330 / (sr / 2.0)], btype="band", output="sos")
    gust = (0.62 + 0.24 * np.sin(2 * np.pi * 0.11 * t) + 0.14 * np.sin(2 * np.pi * 0.067 * t + 1.2)).astype(np.float32)
    wl = signal.sosfilt(sos_w, rng.normal(0, 1, n).astype(np.float32)).astype(np.float32)
    wr = signal.sosfilt(sos_w, rng.normal(0, 1, n).astype(np.float32)).astype(np.float32)
    fl = np.clip(ml + wl / (np.std(wl) + 1e-6) * 0.048 * gust, -0.95, 0.95)
    fr = np.clip(mr + wr / (np.std(wr) + 1e-6) * 0.048 * gust, -0.95, 0.95)
    fe = min(int(1.2 * sr), n // 4)
    fl[:fe] *= np.linspace(0, 1, fe, dtype=np.float32); fr[:fe] *= np.linspace(0, 1, fe, dtype=np.float32)
    fl[-fe:] *= np.linspace(1, 0, fe, dtype=np.float32); fr[-fe:] *= np.linspace(1, 0, fe, dtype=np.float32)
    wavfile.write(str(out_wav), sr, (np.stack([fl, fr], axis=1) * 32767.0).astype(np.int16))


async def synth_tts(text: str, mp3_path: Path) -> list:
    clean = re.sub(r"[^\x20-\x7E]", " ", text)
    clean = re.sub(r"[<>&]", " ", clean)
    clean = re.sub(r"\s+", " ", clean).strip() or "Pause."
    has_b = "boundary" in inspect.signature(edge_tts.Communicate.__init__).parameters
    cur = getattr(synth_tts, "_cfg", None)
    pool = ([cur] + [p for p in VOICE_POOL if p != cur]) if cur in VOICE_POOL else list(VOICE_POOL)
    we, se, ok, last_err = [], [], False, None

    for v_idx, (voice, rate, pitch) in enumerate(pool):
        kw = {"text": clean, "voice": voice, "rate": rate, "pitch": pitch}
        if has_b:
            kw["boundary"] = "WordBoundary"
        tries = 3 if v_idx == 0 else 2
        for att in range(tries):
            try:
                delay = random.uniform(1.0, 1.8) if (v_idx == 0 and att == 0) else (5.0 * (att + 1) + random.uniform(1.0, 3.0))
                await asyncio.sleep(delay)
                we.clear(); se.clear()
                with open(mp3_path, "wb") as f:
                    async for ch in edge_tts.Communicate(**kw).stream():
                        tp = ch.get("type")
                        if tp == "audio": f.write(ch["data"])
                        elif tp == "WordBoundary": we.append((ch["offset"] / 1e7, (ch["offset"] + ch["duration"]) / 1e7, ch["text"]))
                        elif tp == "SentenceBoundary": se.append((ch["offset"] / 1e7, (ch["offset"] + ch["duration"]) / 1e7, ch["text"]))
                if mp3_path.exists() and mp3_path.stat().st_size > 1000:
                    if getattr(synth_tts, "_cfg", None) != (voice, rate, pitch):
                        log(f"TTS voice active: {voice} ({rate}, {pitch})")
                    synth_tts._cfg = (voice, rate, pitch)
                    ok = True
                    break
                last_err = RuntimeError(f"Empty audio for {voice}")
            except Exception as e:
                last_err = e
                log(f"TTS retry {voice} [{att + 1}/{tries}]: {e}")
        if ok:
            break

    if not ok:
        raise last_err or RuntimeError("All TTS voices failed")

    if we:
        bl, cw, cs, ce = [], [], None, 0.0
        for st, en, w in we:
            cs = st if cs is None else cs
            cw.append(w); ce = max(en, st + 0.15)
            if len(cw) >= 8 or (w.endswith((".", "!", "?", ";", ",")) and len(cw) >= 5):
                bl.append((cs, ce, " ".join(cw))); cw, cs = [], None
        if cw and cs is not None: bl.append((cs, ce, " ".join(cw)))
        return bl
    if se: return se
    dur, words = get_duration(mp3_path), clean.split()
    parts = [" ".join(words[i:i + 8]) for i in range(0, len(words), 8)] or [clean]
    return [(i * dur / len(parts), (i + 1) * dur / len(parts), p) for i, p in enumerate(parts)]


def build_audio_subs(paragraphs: list, cdir: Path, card_dur: float, idx: int) -> tuple:
    p_wav = cdir / "pause.wav"
    run_cmd(["ffmpeg", "-y", "-f", "lavfi", "-i", "anullsrc=r=48000:cl=stereo", "-t", "0.95", "-c:a", "pcm_s16le", str(p_wav)])
    subs, mtl, cur = [], [], card_dur
    with open(cdir / "vc.txt", "w", encoding="utf-8") as cf:
        for i, (mood, para) in enumerate(paragraphs):
            mp3, wav = cdir / f"p_{i:03d}.mp3", cdir / f"p_{i:03d}.wav"
            ev = asyncio.run(synth_tts(para, mp3))
            run_cmd(["ffmpeg", "-y", "-i", str(mp3), "-ar", "48000", "-ac", "2", "-c:a", "pcm_s16le", str(wav)])
            d = get_duration(wav)
            for st, en, txt in ev:
                c = txt.replace("\n", " ").replace("\r", " ").replace("{", "").replace("}", "").strip()
                if c: subs.append((cur + st, cur + min(en, d), c))
            mtl.append((cur, cur + d + 0.95, mood))
            cf.write(f"file '{wav.name}'\n")
            cur += d
            if i < len(paragraphs) - 1:
                cf.write("file 'pause.wav'\n"); cur += 0.95
    run_cmd(["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", "vc.txt", "-c", "copy", "vr.wav"], cwd=cdir)
    af = "equalizer=f=120:t=q:w=1.2:g=3.5,equalizer=f=6500:t=q:w=1.5:g=-3.0,acompressor=threshold=-18dB:ratio=2.4:attack=15:release=160,loudnorm=I=-16:TP=-1.5:LRA=11"
    run_cmd(["ffmpeg", "-y", "-i", "vr.wav", "-af", af, "-ar", "48000", "-ac", "2", "-c:a", "pcm_s16le", "vm.wav"], cwd=cdir)
    tdur = card_dur + get_duration(cdir / "vm.wav") + 2.2
    build_soundscape(tdur, card_dur, mtl, cdir / "sc.wav", idx)
    m4a = cdir / "aud.m4a"
    run_cmd(["ffmpeg", "-y", "-i", "vm.wav", "-i", "sc.wav", "-filter_complex", f"[0:a]adelay={int(card_dur*1000)}|{int(card_dur*1000)},apad=whole_dur={tdur:.3f}[v];[1:a]aresample=48000[bg];[v][bg]amix=inputs=2:duration=first:dropout_transition=2:normalize=0[a]", "-map", "[a]", "-t", f"{tdur:.3f}", "-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-ac", "2", m4a.name], cwd=cdir)
    ass = cdir / "subs.ass"
    with open(ass, "w", encoding="utf-8") as sf:
        sf.write("[Script Info]\nScriptType: v4.00+\nPlayResX: 1920\nPlayResY: 1080\nWrapStyle: 0\n\n[V4+ Styles]\nFormat: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding\nStyle: Default,Liberation Serif,48,&H006BD0F2,&H006BD0F2,&H00101418,&H88000000,1,0,0,0,100,100,0.5,0,1,2.6,1.8,2,140,140,68,1\n\n[Events]\nFormat: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n")
        for st, en, txt in subs:
            sf.write(f"Dialogue: 0,{format_ts_ass(st)},{format_ts_ass(max(en, st + 0.4))},Default,,0,0,0,,{txt}\n")
    return m4a, ass, tdur


def warp(img: np.ndarray, z: float, px: float, py: float) -> np.ndarray:
    sh, sw = img.shape[:2]
    sc = (1920.0 / sw) * z
    tx = (1920.0 - sw * sc) * 0.5 - px * max(0.0, (sw * sc - 1920.0) * 0.5)
    ty = (1080.0 - sh * sc) * 0.5 - py * max(0.0, (sh * sc - 1080.0) * 0.5)
    return cv2.warpAffine(img, np.array([[sc, 0.0, tx], [0.0, sc, ty]], dtype=np.float32), (1920, 1080), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)


def mot_at(m: str, u: float) -> tuple:
    if m == "zi": return 1.02 + 0.10 * u, 0.0, 0.0
    if m == "zo": return 1.12 - 0.10 * u, 0.0, 0.0
    if m == "pu": return 1.09 + 0.04 * u, 0.0, 0.85 - 1.70 * u
    if m == "pd": return 1.09 + 0.04 * u, 0.0, -0.85 + 1.70 * u
    if m == "pr": return 1.09 + 0.04 * u, -0.85 + 1.70 * u, 0.0
    return 1.09 + 0.04 * u, 0.85 - 1.70 * u, 0.0


def render_chapter(idx: int, title: str, era: str, paras: list, cycle: list, off: int, wdir: Path) -> tuple:
    cdir = wdir / f"chap_{idx:02d}"
    cdir.mkdir(parents=True, exist_ok=True)
    cdur = 4.6
    m4a, ass, tdur = build_audio_subs(paras, cdir, cdur, idx)
    cjpg = cdir / "card.jpg"
    make_chapter_card(idx, title, era, cjpg)
    cbgr = cv2.imread(str(cjpg))

    tf = int(round(tdur * FPS))
    cf = min(int(round(cdur * FPS)), tf - FPS)
    bf = tf - cf
    ns = max(2, int(round((bf / FPS) / SCENE_TARGET_SEC)))
    mots = ["zi", "pu", "zo", "pd", "pr", "pl"]
    xf = min(FPS, max(10, bf // (ns * 3)))
    bnds = [int(round(s * bf / ns)) for s in range(ns + 1)]
    vs = [0 if s == 0 else max(0, bnds[s] - xf) for s in range(ns)]
    ve = [bnds[s + 1] for s in range(ns)]
    out_mp4, flog = wdir / f"chapter_{idx:02d}_final.mp4", cdir / "ff.log"

    log(f"Chapter {idx}: rendering {tf} frames ({ns} scenes)...")
    with open(flog, "wb") as lf:
        p = subprocess.Popen(["ffmpeg", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", "1920x1080", "-r", str(FPS), "-i", "pipe:0", "-i", m4a.name, "-vf", f"subtitles={ass.name}", "-map", "0:v:0", "-map", "1:a:0", "-c:v", "libx264", "-preset", "superfast", "-crf", "21", "-pix_fmt", "yuv420p", "-r", str(FPS), "-video_track_timescale", "24000", "-c:a", "copy", "-shortest", str(out_mp4.resolve())], stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=lf, cwd=cdir)
        try:
            fi_c, fo_c = int(0.8 * FPS), int(0.75 * FPS)
            for f in range(cf):
                fr = warp(cbgr, 1.00 + 0.15 * (f / float(max(1, cf - 1))), 0.0, 0.0)
                if f < fi_c: fr = cv2.convertScaleAbs(fr, alpha=f / float(fi_c))
                elif f > cf - fo_c: fr = cv2.convertScaleAbs(fr, alpha=max(0.0, (cf - f) / float(fo_c)))
                p.stdin.write(fr.tobytes())
            del cbgr
            s, cur = 0, cv2.imread(str(cycle[off % len(cycle)]))
            nxt = cv2.imread(str(cycle[(off + 1) % len(cycle)])) if ns > 1 else None
            fi_b, fo_b = int(0.7 * FPS), int(1.1 * FPS)
            for f in range(bf):
                while s < ns - 1 and f >= bnds[s + 1]:
                    s += 1; cur = nxt
                    nxt = cv2.imread(str(cycle[(off + s + 1) % len(cycle)])) if s < ns - 1 else None
                fr = warp(cur, *mot_at(mots[(off + s) % 6], (f - vs[s]) / float(max(1, ve[s] - vs[s]))))
                if s < ns - 1 and f >= bnds[s + 1] - xf and nxt is not None:
                    a = (f - (bnds[s + 1] - xf)) / float(xf)
                    fr = cv2.addWeighted(fr, 1.0 - a, warp(nxt, *mot_at(mots[(off + s + 1) % 6], (f - vs[s + 1]) / float(max(1, ve[s + 1] - vs[s + 1])))), a, 0.0)
                if f < fi_b: fr = cv2.convertScaleAbs(fr, alpha=f / float(fi_b))
                elif f > bf - fo_b: fr = cv2.convertScaleAbs(fr, alpha=max(0.0, (bf - f) / float(fo_b)))
                p.stdin.write(fr.tobytes())
        finally:
            if p.stdin: p.stdin.close()
        if p.wait() != 0:
            raise RuntimeError(f"FFmpeg ch {idx} failed:\n{flog.read_text(errors='ignore')[-1000:]}")
    shutil.rmtree(cdir, ignore_errors=True); gc.collect()
    return out_mp4, get_duration(out_mp4), off + ns


def upload_youtube(vpath: Path, tpath: Path, title: str, desc: str, tags: list) -> tuple:
    creds = Credentials(token=None, refresh_token=YT_REFRESH_TOKEN, token_uri="https://oauth2.googleapis.com/token", client_id=YT_CLIENT_ID, client_secret=YT_CLIENT_SECRET, scopes=["https://www.googleapis.com/auth/youtube.upload"])
    creds.refresh(Request())
    yt = build("youtube", "v3", credentials=creds)
    pinfo, st_obj = PRIVACY_STATUS, {"privacyStatus": PRIVACY_STATUS, "selfDeclaredMadeForKids": False}
    if MODE == "prod":
        dm = random.randint(35, 290) if EVENT_NAME == "schedule" else random.randint(15, 35)
        dt = datetime.now(timezone.utc) + timedelta(minutes=dm)
        st_obj = {"privacyStatus": "private", "publishAt": dt.strftime("%Y-%m-%dT%H:%M:%SZ"), "selfDeclaredMadeForKids": False}
        pinfo = f"auto-public в {(dt - timedelta(hours=5)).strftime('%H:%M EST')} ({(dt + timedelta(hours=3)).strftime('%H:%M МСК')})"

    def do_ins(st: dict) -> str:
        req = yt.videos().insert(part="snippet,status", body={"snippet": {"title": title[:95], "description": desc[:4900], "tags": tags[:15], "categoryId": "27", "defaultLanguage": "en", "defaultAudioLanguage": "en"}, "status": st}, media_body=MediaFileUpload(str(vpath), chunksize=10 * 1024 * 1024, resumable=True, mimetype="video/mp4"))
        resp, ret = None, 0
        while resp is None:
            try:
                status, resp = req.next_chunk(); ret = 0
                if status: log(f"Upload: {int(status.progress() * 100)}%")
            except Exception:
                ret += 1
                if ret > 5: raise
                time.sleep(8 * ret)
        return resp["id"]

    try:
        vid = do_ins(st_obj)
    except Exception:
        if "publishAt" in st_obj:
            pinfo = "public (сразу)"
            vid = do_ins({"privacyStatus": "public", "selfDeclaredMadeForKids": False})
        else:
            raise
    for _ in range(3):
        try:
            yt.thumbnails().set(videoId=vid, media_body=MediaFileUpload(str(tpath), mimetype="image/jpeg")).execute()
            break
        except Exception:
            time.sleep(5)
    return vid, pinfo


def main():
    t0 = time.time()
    log(f"=== THE FROZEN LOGBOOK v2.5 | MODE={MODE} | EVENT={EVENT_NAME} ===")
    if WORK_DIR.exists(): shutil.rmtree(WORK_DIR)
    WORK_DIR.mkdir(parents=True)
    models = pick_gemini_models()
    topics = json.loads(TOPICS_FILE.read_text(encoding="utf-8"))
    t_idx = next((i for i, t in enumerate(topics) if not t.get("done")), None)
    if t_idx is None:
        fresh = refill_topics(models, topics)
        if not fresh: raise RuntimeError("Auto-refill failed")
        t_idx = len(topics); topics.extend(fresh)
        TOPICS_FILE.write_text(json.dumps(topics, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        send_telegram(f"♻️ Темы закончились — завод сам добавил {len(fresh)} новых экспедиций!")

    topic = topics[t_idx]
    bp = generate_blueprint(models, topic)
    chapters = bp["chapters"][:CHAPTERS_COUNT]
    c1, c2, cb = bp.get("cover_line1", "FROZEN"), bp.get("cover_line2", "NO ESCAPE"), bp.get("cover_badge", f"{topic['era']} • TRUE STORY")
    media = collect_media(topic, bp.get("extra_wiki_queries", []), WORK_DIR / "raw_img")
    gdir = WORK_DIR / "graded_img"; gdir.mkdir(parents=True)
    g_exp, g_pnt, g_loc = [], [], []
    for k, arr in (("expedition", g_exp), ("painting", g_pnt), ("location", g_loc)):
        for i, p in enumerate(media[k]):
            out = gdir / f"{k[:4]}_{i:03d}.jpg"
            try: grade_styled(p, out, k); arr.append(out)
            except Exception: pass

    cycle, ei, pi, li, st = [], 0, 0, 0, 0
    while ei < len(g_exp) or pi < len(g_pnt) or li < len(g_loc):
        sl = ["e", "l", "e", "p"][st % 4]; st += 1
        if sl == "e" and ei < len(g_exp): cycle.append(g_exp[ei]); ei += 1
        elif sl == "l" and li < len(g_loc): cycle.append(g_loc[li]); li += 1
        elif sl == "p" and pi < len(g_pnt): cycle.append(g_pnt[pi]); pi += 1
        elif ei < len(g_exp): cycle.append(g_exp[ei]); ei += 1
        elif li < len(g_loc): cycle.append(g_loc[li]); li += 1
        elif pi < len(g_pnt): cycle.append(g_pnt[pi]); pi += 1
    cycle = [p for p in cycle if p.exists() and cv2.imread(str(p)) is not None]
    if not cycle: raise RuntimeError("No valid images!")

    thumb = WORK_DIR / "thumbnail.jpg"
    make_thumbnail(media["cover"], c1, c2, cb, thumb)
    mp4s, stamps, ct, tsc = [], [], 0.0, 0
    for i, ch in enumerate(chapters):
        time.sleep(2.5)
        paras = generate_chapter_paragraphs(models, topic, ch, i + 1, len(chapters))
        mp4, dur, tsc = render_chapter(i + 1, ch["title"], topic["era"], paras, cycle, tsc, WORK_DIR)
        stamps.append(f"{format_ts_yt(ct)} — {ch['title']}"); ct += dur; mp4s.append(mp4)

    (WORK_DIR / "fl.txt").write_text("\n".join(f"file '{p.name}'" for p in mp4s) + "\n", encoding="utf-8")
    fmp4 = WORK_DIR / "final_documentary.mp4"
    run_cmd(["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", "fl.txt", "-c", "copy", fmp4.name], cwd=WORK_DIR)
    tdur = get_duration(fmp4)
    desc = f"{bp['yt_description_intro']}\n\nCHAPTERS:\n" + "\n".join(stamps) + "\n\nSubscribe to The Frozen Logbook for daily polar & maritime history documentaries.\n#history #documentary #antarctica #arctic #maritimehistory #expedition"
    vid, pinfo = upload_youtube(fmp4, thumb, bp["yt_title"], desc, bp["tags"])

    if MODE == "prod":
        topics[t_idx]["done"] = True
        TOPICS_FILE.write_text(json.dumps(topics, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    used_voice = getattr(synth_tts, "_cfg", (VOICE_NAME,))[0]
    send_telegram(f"✅ The Frozen Logbook v2.5 [{MODE.upper()}]\n🎬 {bp['yt_title']}\n🎙 Диктор: {used_voice}\n🏷 Превью: {c1} / {c2} ({cb})\n⏱ Длительность: {format_ts_yt(tdur)} (сборка {(time.time()-t0)/60:.1f} мин)\n🔒 Публикация: {pinfo}\n🖼 Кадры: {len(cycle)} (док. {len(g_exp)} + картины {len(g_pnt)} + природа {len(g_loc)}), повторов: {max(0, tsc - len(cycle))}\n🔗 https://youtu.be/{vid}")
    log("ALL DONE!")


if __name__ == "__main__":
    try:
        main()
    except Exception as err:
        send_telegram(f"❌ Ошибка завода v2.5 [{MODE}]: {err}")
        raise
