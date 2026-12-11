import os
import re
import sys
import json
import time
import shutil
import inspect
import asyncio
import subprocess
from pathlib import Path
from io import BytesIO

import requests
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageEnhance, ImageFilter
import edge_tts
from google.oauth2.credentials import Credentials
from google.auth.transport.requests import Request
from googleapiclient.discovery import build
from googleapiclient.http import MediaFileUpload

# ================= КОНФИГ =================
MODE = os.getenv("MODE", "test").strip().lower()  # "test" или "prod"
GEMINI_API_KEY = os.environ["GEMINI_API_KEY"]
YT_CLIENT_ID = os.environ["YT_CLIENT_ID"]
YT_CLIENT_SECRET = os.environ["YT_CLIENT_SECRET"]
YT_REFRESH_TOKEN = os.environ["YT_REFRESH_TOKEN"]
TG_BOT_TOKEN = os.environ["TG_BOT_TOKEN"]
TG_CHAT_ID = os.environ["TG_CHAT_ID"]

# Голос: en-US-AndrewMultilingualNeural (глубокий американский)
# Альтернатива: en-GB-RyanNeural (британский BBC)
VOICE_NAME = "en-US-AndrewMultilingualNeural"
VOICE_RATE = "-7%"
VOICE_PITCH = "-2Hz"

CHAPTERS_COUNT = 2 if MODE == "test" else 10
WORDS_PER_CHAPTER = 180 if MODE == "test" else 800
PRIVACY_STATUS = "unlisted" if MODE == "test" else "public"

WORK_DIR = Path("work_build")
TOPICS_FILE = Path("topics.json")
WIKI_API = "https://commons.wikimedia.org/w/api.php"
HEADERS = {
    "User-Agent": "TheFrozenLogbookBot/2.0 (https://github.com/frozenlogbook26/frozen-logbook)"
}

BAD_GLOBAL = [
    "map", "chart", "diagram", "logo", "icon", "flag", "stamp", "seal",
    "signature", "grave", "tomb", "memorial", "plaque", "book", "cover",
    "page", "text", "newspaper", "letter", "document", "satellite", "nasa",
    "modis", "landsat", "usgs", "esa", "aerial", "view from above", "orbit",
    "tourist", "cruise", "helicopter", "airplane", "jet", "car", "road",
    "building", "museum", "exhibition", "statue", "bust", "coin", "medal"
]
BAD_MODERN_FOR_ARCHIVE = [
    "2000", "2001", "2002", "2003", "2004", "2005", "2006", "2007", "2008",
    "2009", "2010", "2011", "2012", "2013", "2014", "2015", "2016", "2017",
    "2018", "2019", "2020", "2021", "2022", "2023", "2024", "2025", "2026",
    "canon eos", "nikon d", "sony a7", "iphone", "gopro", "drone", "dji"
]
GOOD_ARCHIVE_HINTS = [
    "18", "19", "engraving", "illustration", "painting", "expedition",
    "ship", "crew", "portrait", "drawing", "lithograph", "woodcut",
    "sketch", "sledge", "camp", "hut", "captain", "hms", "uss", "fram",
    "belgica", "karluk", "terra nova", "aurora", "andree", "italia"
]


# ================= УТИЛИТЫ =================
def log(msg: str):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def run_cmd(cmd, cwd=None):
    res = subprocess.run(cmd, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"CMD failed: {' '.join(cmd)}\nSTDERR:\n{res.stderr[-1500:]}")
    return res.stdout


def get_duration(media_path: Path) -> float:
    out = run_cmd([
        "ffprobe", "-v", "error", "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1", str(media_path)
    ])
    return float(out.strip())


def find_font(bold=True) -> str:
    candidates = [
        "/usr/share/fonts/truetype/liberation/LiberationSerif-Bold.ttf" if bold
        else "/usr/share/fonts/truetype/liberation/LiberationSerif-Regular.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSerif-Bold.ttf" if bold
        else "/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf",
    ]
    for p in candidates:
        if os.path.exists(p):
            return p
    return ""


def load_font(size: int, bold=True):
    path = find_font(bold=bold)
    if path:
        return ImageFont.truetype(path, size)
    return ImageFont.load_default()


def format_ts_yt(seconds: float) -> str:
    s = int(seconds)
    h, rem = divmod(s, 3600)
    m, sec = divmod(rem, 60)
    if h > 0:
        return f"{h}:{m:02d}:{sec:02d}"
    return f"{m:02d}:{sec:02d}"


def format_ts_ass(seconds: float) -> str:
    cs = max(0, int(round(seconds * 100)))
    h, rem = divmod(cs, 360000)
    m, rem = divmod(rem, 6000)
    s, c = divmod(rem, 100)
    return f"{h}:{m:02d}:{s:02d}.{c:02d}"


def send_telegram(text: str):
    try:
        requests.post(
            f"https://api.telegram.org/bot{TG_BOT_TOKEN}/sendMessage",
            json={"chat_id": TG_CHAT_ID, "text": text, "disable_web_page_preview": False},
            timeout=20
        )
    except Exception as e:
        log(f"Telegram warning: {e}")


# ================= GEMINI API =================
def pick_gemini_model() -> str:
    url = f"https://generativelanguage.googleapis.com/v1beta/models?key={GEMINI_API_KEY}"
    r = requests.get(url, timeout=30)
    r.raise_for_status()
    models = r.json().get("models", [])
    candidates = []
    for m in models:
        name = m.get("name", "").replace("models/", "")
        methods = m.get("supportedGenerationMethods", [])
        if "generateContent" not in methods:
            continue
        low = name.lower()
        if "flash" in low and "tts" not in low and "image" not in low and "audio" not in low:
            score = 0
            if "2.5-flash" in low:
                score += 50
            elif "2.0-flash" in low:
                score += 40
            elif "3" in low:
                score += 60
            if "lite" in low:
                score -= 10
            if "preview" in low or "exp" in low:
                score -= 5
            candidates.append((score, name))
    if not candidates:
        return "gemini-2.5-flash"
    candidates.sort(key=lambda x: x[0], reverse=True)
    chosen = candidates[0][1]
    log(f"Selected Gemini model: {chosen}")
    return chosen


def call_gemini(model: str, prompt: str, temperature=0.75, max_tokens=4096) -> str:
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={GEMINI_API_KEY}"
    payload = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {
            "temperature": temperature,
            "maxOutputTokens": max_tokens
        }
    }
    for attempt in range(5):
        try:
            r = requests.post(url, json=payload, timeout=120)
            if r.status_code in (429, 500, 502, 503, 504):
                wait = 8 * (attempt + 1)
                log(f"Gemini HTTP {r.status_code}, retrying in {wait}s...")
                time.sleep(wait)
                continue
            r.raise_for_status()
            data = r.json()
            parts = data["candidates"][0]["content"]["parts"]
            return "".join(p.get("text", "") for p in parts).strip()
        except Exception as e:
            if attempt == 4:
                raise
            log(f"Gemini error ({e}), retry {attempt + 1}...")
            time.sleep(6 * (attempt + 1))
    raise RuntimeError("Gemini failed after retries")


def extract_json_block(text: str) -> dict:
    cleaned = re.sub(r"^```(?:json)?\s*", "", text.strip(), flags=re.I)
    cleaned = re.sub(r"\s*```$", "", cleaned.strip())
    m = re.search(r"\{.*\}", cleaned, flags=re.S)
    if m:
        cleaned = m.group(0)
    return json.loads(cleaned)


def generate_blueprint(model: str, topic: dict) -> dict:
    prompt = f"""You are a master documentary writer for the YouTube channel "The Frozen Logbook" (calm, atmospheric, deeply gripping maritime & polar history documentaries).

Topic: {topic['title_topic']}
Era: {topic['era']}
Number of chapters: {CHAPTERS_COUNT}

Return STRICT VALID JSON ONLY (no markdown, no commentary) with this structure:
{{
  "yt_title": "Compelling clickable documentary title under 85 chars (e.g. 'Trapped in the Polar Night: The Doomed Voyage of...')",
  "cover_headline": "2 to 4 SHORT PUNCHY UPPERCASE WORDS for thumbnail (e.g. 'TRAPPED IN ICE')",
  "yt_description_intro": "2 gripping paragraphs summarizing the expedition for YouTube description.",
  "tags": ["12 relevant lowercase YouTube tags"],
  "chapters": [
    {{
      "number": 1,
      "title": "Short evocative chapter title (3-6 words, uppercase friendly)",
      "focus": "2 sentences describing exact historical events, dates, ship details, and sensory atmosphere to cover in this chapter."
    }}
  ]
}}"""
    raw = call_gemini(model, prompt, temperature=0.7, max_tokens=2048)
    return extract_json_block(raw)


def generate_chapter_script(model: str, topic: dict, chapter: dict, chap_num: int, total_chapters: int) -> str:
    prompt = f"""Write Chapter {chap_num} of {total_chapters} for a cinematic, immersive English documentary on "{topic['title_topic']}" ({topic['era']}).

Chapter title: {chapter['title']}
Chapter focus: {chapter['focus']}

STRICT RULES:
1. Target length: around {WORDS_PER_CHAPTER} words.
2. Write ONLY spoken narration prose. NO chapter headings, NO stage directions, NO brackets like [wind blows], NO markdown bold/italics, NO bullet points.
3. Tone: atmospheric, calm, haunting, deeply human — like a high-end BBC / Frostpunk-style historical documentary narrated around a ship's cabin lantern.
4. Use vivid sensory details (creaking hull timber, frost on iron rigging, kerosene smoke, cracking pressure ridges, exact dates, temperatures, crew names, logbook entries).
5. Break into clean paragraphs of 2 to 4 sentences each (separated by blank lines) so the narrator breathes naturally.
6. Vary sentence lengths — mix atmospheric longer sentences with short, punchy ones that hold retention."""

    text = call_gemini(model, prompt, temperature=0.78, max_tokens=3000)
    text = re.sub(r"\[.*?\]", "", text)
    text = re.sub(r"[*_#>`]", "", text)
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if lines and ("chapter" in lines[0].lower() or chapter["title"].lower() in lines[0].lower()) and len(lines[0]) < 80:
        lines = lines[1:]
    return "\n\n".join(lines)


# ================= WIKIMEDIA ПОИСК ФОТО =================
def search_wikimedia(query: str, limit=20) -> list:
    params = {
        "action": "query",
        "format": "json",
        "generator": "search",
        "gsrsearch": f"filetype:bitmap {query}",
        "gsrnamespace": 6,
        "gsrlimit": limit,
        "prop": "imageinfo",
        "iiprop": "url|size|mime|extmetadata",
        "iiurlwidth": 1920
    }
    try:
        r = requests.get(WIKI_API, params=params, headers=HEADERS, timeout=25)
        r.raise_for_status()
        pages = r.json().get("query", {}).get("pages", {})
        return list(pages.values())
    except Exception as e:
        log(f"Wikimedia search error for '{query}': {e}")
        return []


def score_wiki_item(page: dict, kind: str) -> tuple:
    info_list = page.get("imageinfo", [])
    if not info_list:
        return False, -999, "", ""
    info = info_list[0]
    mime = info.get("mime", "")
    if mime not in ("image/jpeg", "image/png"):
        return False, -999, "", ""

    w = info.get("width", 0)
    h = info.get("height", 0)
    if w < 850 or h < 500:
        return False, -999, "", ""
    ratio = w / max(h, 1)
    if ratio < 1.15 or ratio > 2.45:
        return False, -999, "", ""

    title = page.get("title", "").lower()
    meta = info.get("extmetadata", {})
    desc = re.sub(r"<[^>]+>", " ", meta.get("ImageDescription", {}).get("value", "")).lower()
    cats = meta.get("Categories", {}).get("value", "").lower()
    dt = meta.get("DateTimeOriginal", {}).get("value", "").lower()
    blob = f"{title} {desc} {cats} {dt}"

    for bad in BAD_GLOBAL:
        if bad in blob:
            return False, -999, "", ""

    score = 0
    if 1.35 <= ratio <= 1.95:
        score += 20
    if w >= 1400:
        score += 15

    if kind in ("cover", "archive"):
        for mod in BAD_MODERN_FOR_ARCHIVE:
            if mod in dt or mod in title:
                return False, -999, "", ""
        if any(hint in blob for hint in GOOD_ARCHIVE_HINTS):
            score += 30
        if kind == "cover":
            if any(k in blob for k in ("ship", "ice", "hms", "uss", "fram", "belgica", "karluk", "expedition", "crew", "balloon", "airship")):
                score += 35
    else:
        if w < 1200:
            return False, -999, "", ""
        if any(k in blob for k in ("ice", "glacier", "arctic", "antarctic", "sea", "ocean", "snow", "storm", "fog", "fjord", "aurora", "winter", "ship")):
            score += 25

    url = info.get("thumburl") or info.get("url", "")
    return True, score, url, page.get("title", "")


def download_image_checked(url: str, dest: Path) -> bool:
    try:
        r = requests.get(url, headers=HEADERS, timeout=25)
        r.raise_for_status()
        img = Image.open(BytesIO(r.content))
        img.load()
        img = img.convert("RGB")
        if img.width < 800 or img.height < 480:
            return False
        img.save(dest, "JPEG", quality=93)
        return True
    except Exception:
        return False


def collect_media(topic: dict, img_dir: Path) -> dict:
    img_dir.mkdir(parents=True, exist_ok=True)
    used_urls = set()

    def gather(queries: list, kind: str, target_count: int) -> list:
        candidates = []
        for q in queries:
            pages = search_wikimedia(q, limit=20)
            for p in pages:
                ok, sc, url, title = score_wiki_item(p, kind)
                if ok and url and url not in used_urls:
                    candidates.append((sc, url, title))
            time.sleep(0.4)
        candidates.sort(key=lambda x: x[0], reverse=True)
        saved = []
        for sc, url, title in candidates:
            if len(saved) >= target_count:
                break
            if url in used_urls:
                continue
            out_path = img_dir / f"{kind}_{len(saved):03d}.jpg"
            if download_image_checked(url, out_path):
                used_urls.add(url)
                saved.append(out_path)
                log(f"  [{kind}] saved {out_path.name} (score={sc})")
        return saved

    need_archive = 4 if MODE == "test" else 16
    need_ambient = 6 if MODE == "test" else 24

    cover_list = gather([topic["cover_query"]] + topic["archive_queries"][:2], "cover", 1)
    archive_list = gather(
        topic["archive_queries"] + ["polar expedition ship ice 19th century", "Arctic expedition photograph 1900"],
        "archive",
        need_archive
    )
    ambient_list = gather(
        topic["ambient_queries"] + [
            "Arctic pack ice sea fog",
            "Antarctica glacier dramatic sky",
            "stormy North Atlantic dark ocean",
            "frozen fjord snow mist winter"
        ],
        "ambient",
        need_ambient
    )

    if not cover_list:
        cover_list = archive_list[:1] or ambient_list[:1]
    if not archive_list:
        archive_list = ambient_list[:3]
    if not ambient_list:
        ambient_list = archive_list[:3]

    if not cover_list:
        raise RuntimeError("Failed to download any valid images from Wikimedia!")

    return {
        "cover": cover_list[0],
        "archive": archive_list,
        "ambient": ambient_list
    }


# ================= СКАНДИНАВСКИЙ ЦВЕТОКОР =================
def fit_crop_16_9(img: Image.Image, target_w: int, target_h: int) -> Image.Image:
    src_ratio = img.width / img.height
    dst_ratio = target_w / target_h
    if src_ratio > dst_ratio:
        new_h = target_h
        new_w = int(round(new_h * src_ratio))
    else:
        new_w = target_w
        new_h = int(round(new_w / src_ratio))
    img = img.resize((new_w, new_h), Image.Resampling.LANCZOS)
    left = (new_w - target_w) // 2
    top = (new_h - target_h) // 2
    return img.crop((left, top, left + target_w, top + target_h))


def grade_nordic(src_path: Path, dst_path: Path, is_archive: bool, w=2240, h=1260):
    img = Image.open(src_path).convert("RGB")
    img = fit_crop_16_9(img, w, h)

    if is_archive:
        img = img.filter(ImageFilter.UnsharpMask(radius=2.0, percent=135, threshold=3))
        img = ImageEnhance.Contrast(img).enhance(1.18)
    else:
        img = img.filter(ImageFilter.UnsharpMask(radius=1.4, percent=95, threshold=4))
        img = ImageEnhance.Color(img).enhance(0.62)
        img = ImageEnhance.Contrast(img).enhance(1.12)

    arr = np.asarray(img, dtype=np.float32) / 255.0
    arr = np.clip(arr, 0.0, 1.0)
    arr = arr * arr * (3.0 - 2.0 * arr) * 0.35 + arr * 0.65

    luma = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]
    shadow_mask = np.clip(1.0 - luma * 1.4, 0.0, 1.0)
    high_mask = np.clip((luma - 0.55) * 1.8, 0.0, 1.0)

    if is_archive:
        arr[:, :, 0] = arr[:, :, 0] - shadow_mask * 0.05 + high_mask * 0.03
        arr[:, :, 1] = arr[:, :, 1] + shadow_mask * 0.01 + high_mask * 0.02
        arr[:, :, 2] = arr[:, :, 2] + shadow_mask * 0.08 - high_mask * 0.02
    else:
        arr[:, :, 0] = arr[:, :, 0] - shadow_mask * 0.07 - high_mask * 0.01
        arr[:, :, 1] = arr[:, :, 1] + shadow_mask * 0.01 + high_mask * 0.01
        arr[:, :, 2] = arr[:, :, 2] + shadow_mask * 0.09 + high_mask * 0.02

    arr = arr * 0.90

    yy, xx = np.ogrid[:h, :w]
    nx = (xx - w / 2.0) / (w / 2.0)
    ny = (yy - h / 2.0) / (h / 2.0)
    dist2 = nx * nx + ny * ny
    vignette = np.clip(1.0 - 0.36 * dist2, 0.42, 1.0).astype(np.float32)
    arr *= vignette[:, :, None]

    out = np.clip(arr * 255.0, 0, 255).astype(np.uint8)
    Image.fromarray(out).save(dst_path, "JPEG", quality=92)


def make_chapter_card(chapter_num: int, title: str, era: str, dst_path: Path):
    w, h = 1920, 1080
    yy = np.linspace(0, 1, h, dtype=np.float32)[:, None]
    xx = np.linspace(0, 1, w, dtype=np.float32)[None, :]
    rad = np.sqrt((xx - 0.5) ** 2 + (yy - 0.5) ** 2)
    bg = np.zeros((h, w, 3), dtype=np.float32)
    bg[:, :, 0] = np.clip(16 - rad * 12, 5, 25)
    bg[:, :, 1] = np.clip(26 - rad * 16, 10, 38)
    bg[:, :, 2] = np.clip(38 - rad * 22, 16, 52)
    noise = np.random.normal(0, 2.2, (h, w, 1)).astype(np.float32)
    bg = np.clip(bg + noise, 0, 255).astype(np.uint8)

    img = Image.fromarray(bg)
    draw = ImageDraw.Draw(img)

    roman = ["I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X", "XI", "XII"]
    num_str = roman[chapter_num - 1] if chapter_num <= len(roman) else str(chapter_num)

    f_sub = load_font(34, bold=False)
    f_main = load_font(74, bold=True)
    f_era = load_font(28, bold=False)

    gold = (242, 208, 107)
    ice = (182, 202, 218)

    top_txt = f"CHAPTER  {num_str}"
    b1 = draw.textbbox((0, 0), top_txt, font=f_sub)
    draw.text(((w - (b1[2] - b1[0])) // 2, 390), top_txt, font=f_sub, fill=ice)

    draw.line([(w // 2 - 140, 455), (w // 2 + 140, 455)], fill=gold, width=2)

    main_txt = title.upper()
    b2 = draw.textbbox((0, 0), main_txt, font=f_main)
    if (b2[2] - b2[0]) > 1650:
        f_main = load_font(56, bold=True)
        b2 = draw.textbbox((0, 0), main_txt, font=f_main)
    draw.text(((w - (b2[2] - b2[0])) // 2, 490), main_txt, font=f_main, fill=gold)

    era_txt = f"THE FROZEN LOGBOOK  •  {era}"
    b3 = draw.textbbox((0, 0), era_txt, font=f_era)
    draw.text(((w - (b3[2] - b3[0])) // 2, 620), era_txt, font=f_era, fill=(135, 155, 170))

    img.save(dst_path, "JPEG", quality=92)


def make_thumbnail(cover_src: Path, headline: str, era: str, dst_path: Path):
    w, h = 1280, 720
    tmp = dst_path.parent / "_cover_graded.jpg"
    grade_nordic(cover_src, tmp, is_archive=True, w=w, h=h)
    img = Image.open(tmp).convert("RGBA")

    grad = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    gdraw = ImageDraw.Draw(grad)
    for y in range(h):
        alpha = int(max(0, (y - h * 0.35) / (h * 0.65)) * 215)
        gdraw.line([(0, y), (w, y)], fill=(6, 12, 18, alpha))
    img = Image.alpha_composite(img, grad).convert("RGB")
    draw = ImageDraw.Draw(img)

    gold = (242, 208, 107)
    draw.rectangle([(24, 24), (w - 24, h - 24)], outline=gold, width=3)

    f_era = load_font(38, bold=True)
    era_box = draw.textbbox((0, 0), era, font=f_era)
    ew = era_box[2] - era_box[0]
    draw.rectangle([(54, 52), (54 + ew + 34, 112)], fill=(12, 22, 32))
    draw.rectangle([(54, 52), (54 + ew + 34, 112)], outline=gold, width=2)
    draw.text((71, 60), era, font=f_era, fill=gold)

    words = headline.upper().split()
    if len(words) >= 3:
        mid = len(words) // 2
        lines = [" ".join(words[:mid]), " ".join(words[mid:])]
    else:
        lines = [" ".join(words)]

    f_big = load_font(104 if len(lines) == 1 else 92, bold=True)
    y_start = h - 185 if len(lines) == 1 else h - 255
    for idx, line in enumerate(lines):
        y = y_start + idx * 102
        for ox, oy in [(-4, 4), (4, 4), (0, 6), (-3, -3), (3, -3)]:
            draw.text((62 + ox, y + oy), line, font=f_big, fill=(5, 10, 15))
        draw.text((62, y), line, font=f_big, fill=gold if idx == 0 else (245, 245, 240))

    img.save(dst_path, "JPEG", quality=92)


# ================= ОЗВУЧКА + ЖЁЛТЫЕ СУБТИТРЫ =================
async def synth_paragraph_tts(text: str, mp3_path: Path) -> list:
    kwargs = {"text": text, "voice": VOICE_NAME, "rate": VOICE_RATE, "pitch": VOICE_PITCH}
    sig = inspect.signature(edge_tts.Communicate.__init__)
    if "boundary" in sig.parameters:
        kwargs["boundary"] = "WordBoundary"

    word_events = []
    sent_events = []

    for attempt in range(4):
        try:
            word_events.clear()
            sent_events.clear()
            comm = edge_tts.Communicate(**kwargs)
            with open(mp3_path, "wb") as f:
                async for chunk in comm.stream():
                    ctype = chunk.get("type")
                    if ctype == "audio":
                        f.write(chunk["data"])
                    elif ctype == "WordBoundary":
                        st = chunk["offset"] / 10_000_000.0
                        du = chunk["duration"] / 10_000_000.0
                        word_events.append((st, st + du, chunk["text"]))
                    elif ctype == "SentenceBoundary":
                        st = chunk["offset"] / 10_000_000.0
                        du = chunk["duration"] / 10_000_000.0
                        sent_events.append((st, st + du, chunk["text"]))
            if mp3_path.exists() and mp3_path.stat().st_size > 1000:
                break
        except Exception as e:
            if attempt == 3:
                raise
            log(f"edge-tts retry {attempt + 1}: {e}")
            await asyncio.sleep(3 * (attempt + 1))

    if word_events:
        blocks = []
        chunk_words = []
        chunk_start = None
        chunk_end = 0.0
        for st, en, w in word_events:
            if chunk_start is None:
                chunk_start = st
            chunk_words.append(w)
            chunk_end = max(en, st + 0.15)
            end_punct = w.endswith((".", "!", "?", ";", ",")) and len(chunk_words) >= 5
            if len(chunk_words) >= 8 or end_punct:
                blocks.append((chunk_start, chunk_end, " ".join(chunk_words)))
                chunk_words = []
                chunk_start = None
        if chunk_words and chunk_start is not None:
            blocks.append((chunk_start, chunk_end, " ".join(chunk_words)))
        return blocks

    if sent_events:
        return sent_events

    dur = get_duration(mp3_path)
    words = text.split()
    step = 8
    parts = [" ".join(words[i:i + step]) for i in range(0, len(words), step)]
    if not parts:
        return []
    slot = dur / len(parts)
    return [(i * slot, (i + 1) * slot, p) for i, p in enumerate(parts)]


def build_chapter_audio_and_subs(script_text: str, chap_dir: Path, card_dur: float) -> tuple:
    paragraphs = [p.strip() for p in script_text.split("\n\n") if p.strip()]
    pause_sec = 0.95
    pause_wav = chap_dir / "pause.wav"
    run_cmd([
        "ffmpeg", "-y", "-f", "lavfi", "-i", "anullsrc=r=48000:cl=stereo",
        "-t", str(pause_sec), "-c:a", "pcm_s16le", str(pause_wav)
    ])

    concat_list = chap_dir / "voice_concat.txt"
    all_subs = []
    cursor = card_dur

    with open(concat_list, "w", encoding="utf-8") as cf:
        for idx, para in enumerate(paragraphs):
            raw_mp3 = chap_dir / f"p_{idx:03d}.mp3"
            wav_p = chap_dir / f"p_{idx:03d}.wav"
            events = asyncio.run(synth_paragraph_tts(para, raw_mp3))
            run_cmd([
                "ffmpeg", "-y", "-i", str(raw_mp3),
                "-ar", "48000", "-ac", "2", "-c:a", "pcm_s16le", str(wav_p)
            ])
            dur = get_duration(wav_p)
            for st, en, txt in events:
                clean_txt = txt.replace("\n", " ").replace("\r", " ").replace("{", "").replace("}", "").strip()
                if clean_txt:
                    all_subs.append((cursor + st, cursor + min(en, dur), clean_txt))
            cf.write(f"file '{wav_p.name}'\n")
            cursor += dur
            if idx < len(paragraphs) - 1:
                cf.write(f"file '{pause_wav.name}'\n")
                cursor += pause_sec

    raw_voice = chap_dir / "voice_raw.wav"
    master_voice = chap_dir / "voice_master.wav"
    run_cmd([
        "ffmpeg", "-y", "-f", "concat", "-safe", "0",
        "-i", str(concat_list.name), "-c", "copy", str(raw_voice.name)
    ], cwd=chap_dir)

    af = (
        "equalizer=f=120:t=q:w=1.2:g=3.5,"
        "equalizer=f=6500:t=q:w=1.5:g=-3.0,"
        "acompressor=threshold=-18dB:ratio=2.4:attack=15:release=160,"
        "loudnorm=I=-16:TP=-1.5:LRA=11"
    )
    run_cmd([
        "ffmpeg", "-y", "-i", str(raw_voice.name),
        "-af", af, "-ar", "48000", "-ac", "2", "-c:a", "pcm_s16le", str(master_voice.name)
    ], cwd=chap_dir)

    ass_path = chap_dir / "subs.ass"
    ass_header = """[Script Info]
ScriptType: v4.00+
PlayResX: 1920
PlayResY: 1080
WrapStyle: 0

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Default,Liberation Serif,48,&H006BD0F2,&H006BD0F2,&H00101418,&H88000000,1,0,0,0,100,100,0.5,0,1,2.6,1.8,2,140,140,68,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    with open(ass_path, "w", encoding="utf-8") as sf:
        sf.write(ass_header)
        for st, en, txt in all_subs:
            if en <= st + 0.05:
                en = st + 0.4
            sf.write(f"Dialogue: 0,{format_ts_ass(st)},{format_ts_ass(en)},Default,,0,0,0,,{txt}\n")

    voice_dur = get_duration(master_voice)
    return master_voice, ass_path, voice_dur


# ================= РЕНДЕР СЦЕН И ГЛАВ =================
def render_motion_clip(img_path: Path, dur: float, motion: str, out_mp4: Path):
    fps = 24
    frames = max(24, int(round(dur * fps)))
    fade_out_st = max(0.2, dur - 0.85)

    if motion == "pan_right":
        vf = f"crop=1920:1080:x='(in_w-1920)*min(t/{dur:.3f},1)':y='(in_h-1080)/2'"
        inp = ["-loop", "1", "-framerate", str(fps), "-i", str(img_path), "-t", f"{dur:.3f}"]
    elif motion == "pan_left":
        vf = f"crop=1920:1080:x='(in_w-1920)*max(1-t/{dur:.3f},0)':y='(in_h-1080)/2'"
        inp = ["-loop", "1", "-framerate", str(fps), "-i", str(img_path), "-t", f"{dur:.3f}"]
    elif motion == "pan_down":
        vf = f"crop=1920:1080:x='(in_w-1920)/2':y='(in_h-1080)*min(t/{dur:.3f},1)'"
        inp = ["-loop", "1", "-framerate", str(fps), "-i", str(img_path), "-t", f"{dur:.3f}"]
    elif motion == "zoom_in":
        vf = (
            f"scale=1920:1080,"
            f"zoompan=z='min(1.0+0.10*on/{frames},1.10)':"
            f"x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':d={frames}:s=1920x1080:fps={fps}"
        )
        inp = ["-i", str(img_path)]
    else:
        vf = (
            f"scale=1920:1080,"
            f"zoompan=z='max(1.10-0.10*on/{frames},1.0)':"
            f"x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':d={frames}:s=1920x1080:fps={fps}"
        )
        inp = ["-i", str(img_path)]

    full_vf = f"{vf},fade=t=in:st=0:d=0.85,fade=t=out:st={fade_out_st:.3f}:d=0.85,fps={fps},format=yuv420p"
    run_cmd([
        "ffmpeg", "-y", *inp,
        "-vf", full_vf,
        "-c:v", "libx264", "-preset", "ultrafast", "-crf", "19",
        "-video_track_timescale", "24000",
        "-an", str(out_mp4)
    ])


def render_chapter(
    chap_idx: int,
    chap_title: str,
    era: str,
    script_text: str,
    image_cycle: list,
    cycle_offset: int,
    work_dir: Path
) -> tuple:
    chap_dir = work_dir / f"chap_{chap_idx:02d}"
    chap_dir.mkdir(parents=True, exist_ok=True)
    card_dur = 4.5
    tail_dur = 2.0

    log(f"Chapter {chap_idx}: synthesizing voice & yellow subtitles...")
    voice_wav, ass_path, voice_dur = build_chapter_audio_and_subs(script_text, chap_dir, card_dur)
    total_dur = card_dur + voice_dur + tail_dur

    card_img = chap_dir / "card.jpg"
    card_mp4 = chap_dir / "scene_000.mp4"
    make_chapter_card(chap_idx, chap_title, era, card_img)
    run_cmd([
        "ffmpeg", "-y", "-loop", "1", "-framerate", "24", "-i", str(card_img),
        "-t", f"{card_dur:.3f}",
        "-vf", f"fade=t=in:st=0:d=0.9,fade=t=out:st={card_dur - 0.9:.3f}:d=0.9,fps=24,format=yuv420p",
        "-c:v", "libx264", "-preset", "ultrafast", "-crf", "19",
        "-video_track_timescale", "24000",
        "-an", str(card_mp4)
    ])

    body_dur = voice_dur + tail_dur
    n_scenes = max(2, int(round(body_dur / 18.0)))
    scene_dur = body_dur / n_scenes
    motions = ["pan_right", "zoom_in", "pan_left", "zoom_out", "pan_down"]

    scene_files = [card_mp4.name]
    for s in range(n_scenes):
        img_p = image_cycle[(cycle_offset + s) % len(image_cycle)]
        mot = motions[(cycle_offset + s) % len(motions)]
        s_mp4 = chap_dir / f"scene_{s + 1:03d}.mp4"
        render_motion_clip(img_p, scene_dur, mot, s_mp4)
        scene_files.append(s_mp4.name)

    concat_vid = chap_dir / "vid_concat.txt"
    with open(concat_vid, "w", encoding="utf-8") as f:
        for name in scene_files:
            f.write(f"file '{name}'\n")

    silent_chap = chap_dir / "silent.mp4"
    run_cmd([
        "ffmpeg", "-y", "-f", "concat", "-safe", "0",
        "-i", str(concat_vid.name), "-c", "copy", str(silent_chap.name)
    ], cwd=chap_dir)

    final_chap = work_dir / f"chapter_{chap_idx:02d}_final.mp4"
    delay_ms = int(card_dur * 1000)

    filter_complex = (
        f"[0:v]noise=alls=4:allf=t,subtitles={ass_path.name}[vout];"
        f"[1:a]adelay={delay_ms}|{delay_ms},apad=whole_dur={total_dur:.3f}[voice];"
        f"anoisesrc=c=brown:r=48000:d={total_dur:.3f},"
        f"lowpass=f=300,highpass=f=45,tremolo=f=0.14:d=0.45,volume=0.14[wind];"
        f"[voice][wind]amix=inputs=2:duration=first:dropout_transition=2:normalize=0,"
        f"afade=t=in:st=0:d=1.2,afade=t=out:st={total_dur - 1.5:.3f}:d=1.5[aout]"
    )

    run_cmd([
        "ffmpeg", "-y",
        "-i", str(silent_chap.name),
        "-i", str(voice_wav.name),
        "-filter_complex", filter_complex,
        "-map", "[vout]", "-map", "[aout]",
        "-t", f"{total_dur:.3f}",
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "21",
        "-pix_fmt", "yuv420p", "-r", "24", "-video_track_timescale", "24000",
        "-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-ac", "2",
        str(final_chap.resolve())
    ], cwd=chap_dir)

    shutil.rmtree(chap_dir, ignore_errors=True)
    real_dur = get_duration(final_chap)
    log(f"Chapter {chap_idx} ready: {real_dur:.1f}s")
    return final_chap, real_dur, cycle_offset + n_scenes


# ================= YOUTUBE ЗАГРУЗКА =================
def upload_to_youtube(video_path: Path, thumb_path: Path, title: str, description: str, tags: list) -> str:
    creds = Credentials(
        token=None,
        refresh_token=YT_REFRESH_TOKEN,
        token_uri="https://oauth2.googleapis.com/token",
        client_id=YT_CLIENT_ID,
        client_secret=YT_CLIENT_SECRET,
        scopes=["https://www.googleapis.com/auth/youtube.upload"]
    )
    creds.refresh(Request())
    yt = build("youtube", "v3", credentials=creds)

    body = {
        "snippet": {
            "title": title[:95],
            "description": description[:4900],
            "tags": tags[:15],
            "categoryId": "27",
            "defaultLanguage": "en",
            "defaultAudioLanguage": "en"
        },
        "status": {
            "privacyStatus": PRIVACY_STATUS,
            "selfDeclaredMadeForKids": False
        }
    }

    media = MediaFileUpload(str(video_path), chunksize=10 * 1024 * 1024, resumable=True, mimetype="video/mp4")
    req = yt.videos().insert(part="snippet,status", body=body, media_body=media)

    resp = None
    while resp is None:
        status, resp = req.next_chunk()
        if status:
            log(f"YouTube upload: {int(status.progress() * 100)}%")

    vid_id = resp["id"]
    log(f"Uploaded video ID: {vid_id}")

    try:
        yt.thumbnails().set(
            videoId=vid_id,
            media_body=MediaFileUpload(str(thumb_path), mimetype="image/jpeg")
        ).execute()
        log("Thumbnail uploaded OK")
    except Exception as e:
        log(f"Thumbnail upload warning: {e}")

    return vid_id


# ================= ГЛАВНЫЙ ПАЙПЛАЙН =================
def main():
    start_ts = time.time()
    log(f"=== THE FROZEN LOGBOOK FACTORY | MODE={MODE} | PRIVACY={PRIVACY_STATUS} ===")

    if WORK_DIR.exists():
        shutil.rmtree(WORK_DIR)
    WORK_DIR.mkdir(parents=True)

    topics = json.loads(TOPICS_FILE.read_text(encoding="utf-8"))
    topic_idx = next((i for i, t in enumerate(topics) if not t.get("done")), None)
    if topic_idx is None:
        send_telegram("⚠️ В topics.json закончились свободные темы! Добавь новые экспедиции.")
        sys.exit(0)

    topic = topics[topic_idx]
    log(f"Topic selected: {topic['title_topic']}")

    model = pick_gemini_model()
    blueprint = generate_blueprint(model, topic)
    chapters = blueprint["chapters"][:CHAPTERS_COUNT]
    log(f"Title: {blueprint['yt_title']} | Chapters: {len(chapters)}")

    raw_dir = WORK_DIR / "raw_img"
    graded_dir = WORK_DIR / "graded_img"
    graded_dir.mkdir(parents=True)

    media = collect_media(topic, raw_dir)

    graded_archive = []
    for i, p in enumerate(media["archive"]):
        out = graded_dir / f"arch_{i:03d}.jpg"
        grade_nordic(p, out, is_archive=True)
        graded_archive.append(out)

    graded_ambient = []
    for i, p in enumerate(media["ambient"]):
        out = graded_dir / f"amb_{i:03d}.jpg"
        grade_nordic(p, out, is_archive=False)
        graded_ambient.append(out)

    image_cycle = []
    ai = bi = 0
    total_mix = max(len(graded_archive) + len(graded_ambient), 12)
    for k in range(total_mix):
        if k % 5 in (0, 3) and graded_archive:
            image_cycle.append(graded_archive[ai % len(graded_archive)])
            ai += 1
        elif graded_ambient:
            image_cycle.append(graded_ambient[bi % len(graded_ambient)])
            bi += 1
        else:
            image_cycle.append(graded_archive[ai % len(graded_archive)])
            ai += 1

    thumb_path = WORK_DIR / "thumbnail.jpg"
    make_thumbnail(media["cover"], blueprint["cover_headline"], topic["era"], thumb_path)
    log("Thumbnail created OK")

    chapter_mp4s = []
    timestamps = []
    cursor_time = 0.0
    cycle_offset = 0

    for idx, ch in enumerate(chapters):
        num = idx + 1
        log(f"Writing script for Chapter {num}: {ch['title']}...")
        script_txt = generate_chapter_script(model, topic, ch, num, len(chapters))
        ch_mp4, ch_dur, cycle_offset = render_chapter(
            num, ch["title"], topic["era"], script_txt, image_cycle, cycle_offset, WORK_DIR
        )
        timestamps.append(f"{format_ts_yt(cursor_time)} — {ch['title']}")
        cursor_time += ch_dur
        chapter_mp4s.append(ch_mp4)

    final_list = WORK_DIR / "final_concat.txt"
    with open(final_list, "w", encoding="utf-8") as f:
        for p in chapter_mp4s:
            f.write(f"file '{p.name}'\n")

    final_video = WORK_DIR / "final_documentary.mp4"
    run_cmd([
        "ffmpeg", "-y", "-f", "concat", "-safe", "0",
        "-i", str(final_list.name), "-c", "copy", str(final_video.name)
    ], cwd=WORK_DIR)

    total_video_dur = get_duration(final_video)
    log(f"Final video assembled: {format_ts_yt(total_video_dur)}")

    chapters_block = "\n".join(timestamps)
    description = (
        f"{blueprint['yt_description_intro']}\n\n"
        f"CHAPTERS:\n{chapters_block}\n\n"
        f"Subscribe to The Frozen Logbook for daily polar & maritime history documentaries.\n"
        f"#history #documentary #arctic #maritimehistory #expedition"
    )

    vid_id = upload_to_youtube(
        final_video, thumb_path, blueprint["yt_title"], description, blueprint["tags"]
    )
    yt_url = f"https://youtu.be/{vid_id}"

    if MODE == "prod":
        topics[topic_idx]["done"] = True
        TOPICS_FILE.write_text(json.dumps(topics, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    elapsed_min = (time.time() - start_ts) / 60.0
    report = (
        f"✅ The Frozen Logbook [{MODE.upper()}]\n"
        f"🎬 {blueprint['yt_title']}\n"
        f"⏱ Длительность: {format_ts_yt(total_video_dur)} (сборка {elapsed_min:.1f} мин)\n"
        f"🔒 Статус: {PRIVACY_STATUS}\n"
        f"🖼 Кадры: архив {len(graded_archive)} + атмосфера {len(graded_ambient)}\n"
        f"🔗 {yt_url}"
    )
    send_telegram(report)
    log("DONE!")


if __name__ == "__main__":
    try:
        main()
    except Exception as err:
        send_telegram(f"❌ Ошибка завода [{MODE}]: {err}")
        raise
