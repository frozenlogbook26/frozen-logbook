import gc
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
import cv2
from scipy import signal
from scipy.io import wavfile
from PIL import Image, ImageDraw, ImageFont, ImageEnhance, ImageFilter
import edge_tts
from google.oauth2.credentials import Credentials
from google.auth.transport.requests import Request
from googleapiclient.discovery import build
from googleapiclient.http import MediaFileUpload

# ================= КОНФИГ =================
MODE = os.getenv("MODE", "test").strip().lower()
GEMINI_API_KEY = os.environ["GEMINI_API_KEY"]
YT_CLIENT_ID = os.environ["YT_CLIENT_ID"]
YT_CLIENT_SECRET = os.environ["YT_CLIENT_SECRET"]
YT_REFRESH_TOKEN = os.environ["YT_REFRESH_TOKEN"]
TG_BOT_TOKEN = os.environ["TG_BOT_TOKEN"]
TG_CHAT_ID = os.environ["TG_CHAT_ID"]

VOICE_NAME = "en-US-AndrewMultilingualNeural"
VOICE_RATE = "-7%"
VOICE_PITCH = "-2Hz"

FPS = 24
CHAPTERS_COUNT = 2 if MODE == "test" else 10
WORDS_PER_CHAPTER = 180 if MODE == "test" else 760
SCENE_TARGET_SEC = 16.0 if MODE == "test" else 36.0
PRIVACY_STATUS = "unlisted" if MODE == "test" else "public"

WORK_DIR = Path("work_build")
TOPICS_FILE = Path("topics.json")
WIKI_API = "https://commons.wikimedia.org/w/api.php"
HEADERS = {"User-Agent": "TheFrozenLogbookBot/2.3 (https://github.com/frozenlogbook26/frozen-logbook)"}

BAD_TD = [
    "map of", "locator", "chart", "diagram", "logo", "icon", "coat of arms", "flag of",
    "stamp", "seal", "signature", "autograph", "plaque", "coin", "medal", "satellite",
    "nasa", "modis", "landsat", "usgs", "esa", "view from above", "orbit", "helicopter",
    "highway", "airport", "parking", "tourist", "cruise ship", "museum interior",
    "exhibition", "tombstone", "memorial", "statue", "bust", "newspaper", "front page",
    "title page", "book cover", "manuscript", "certificate", "blueprint", "floor plan",
    "timetable", "ticket", "menu", "postcard text", "letter from", "diary page"
]
BAD_COVER = [
    "sketch", "pencil", "line art", "diagram", "chart", "headshot", "bust",
    "relic", "artifact", "grave", "museum", "text", "plaque", "map"
]
BAD_MODERN_CAM = ["canon eos", "nikon d", "sony ilce", "sony a7", "iphone", "gopro", "drone", "dji"]


# ================= УТИЛИТЫ =================
def log(msg: str):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def run_cmd(cmd, cwd=None):
    res = subprocess.run(cmd, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"CMD failed: {' '.join(cmd)}\nSTDERR:\n{res.stderr[-1500:]}")
    return res.stdout


def get_duration(path: Path) -> float:
    out = run_cmd([
        "ffprobe", "-v", "error", "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1", str(path)
    ])
    return float(out.strip())


def load_font(size: int, bold=True, sans=False):
    if sans:
        paths = [
            "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        ]
    else:
        paths = [
            "/usr/share/fonts/truetype/liberation/LiberationSerif-Bold.ttf" if bold
            else "/usr/share/fonts/truetype/liberation/LiberationSerif-Regular.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSerif-Bold.ttf" if bold
            else "/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf",
        ]
    for p in paths:
        if os.path.exists(p):
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def format_ts_yt(sec: float) -> str:
    s = int(sec)
    h, rem = divmod(s, 3600)
    m, sec = divmod(rem, 60)
    return f"{h}:{m:02d}:{sec:02d}" if h > 0 else f"{m:02d}:{sec:02d}"


def format_ts_ass(sec: float) -> str:
    cs = max(0, int(round(sec * 100)))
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


# ================= GEMINI API С АВТОПЕРЕКЛЮЧЕНИЕМ МОДЕЛЕЙ =================
def pick_gemini_models() -> list:
    bad_tags = ("tts", "image", "audio", "live", "native", "robotics", "computer", "custom")
    cands = []
    try:
        r = requests.get(f"https://generativelanguage.googleapis.com/v1beta/models?key={GEMINI_API_KEY}", timeout=30)
        r.raise_for_status()
        for m in r.json().get("models", []):
            name = m.get("name", "").replace("models/", "")
            if "generateContent" not in m.get("supportedGenerationMethods", []):
                continue
            low = name.lower()
            if "flash" in low and not any(x in low for x in bad_tags):
                is_prev = ("preview" in low or "exp" in low)
                sc = 95 if "2.5-flash" in low and "lite" not in low else 86 if "2.5-flash-lite" in low else 82 if "2.0-flash" in low and "lite" not in low else 78 if "3" in low else 74 if "2.0-flash-lite" in low else 50
                if is_prev:
                    sc -= 25
                cands.append((sc, name))
    except Exception as e:
        log(f"Model list warning: {e}")

    models = [name for _, name in sorted(cands, reverse=True)]
    for fb in ("gemini-2.5-flash", "gemini-2.5-flash-lite", "gemini-2.0-flash"):
        if fb not in models:
            models.append(fb)
    pool = models[:6]
    log(f"Gemini model pool: {pool}")
    return pool


def call_gemini(models: list, prompt: str, temperature=0.75, max_tokens=4096) -> str:
    payload = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {"temperature": temperature, "maxOutputTokens": max_tokens}
    }
    last_err = "unknown"
    for round_idx in range(2):
        for model in models:
            url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={GEMINI_API_KEY}"
            try:
                r = requests.post(url, json=payload, timeout=120)
                if r.status_code in (429, 500, 502, 503, 504):
                    last_err = f"{model} HTTP {r.status_code}: {r.text[:140]}"
                    log(f"Gemini busy -> switch ({last_err})")
                    time.sleep(6 if r.status_code != 429 else 9)
                    continue
                if r.status_code in (400, 404):
                    last_err = f"{model} HTTP {r.status_code}: {r.text[:140]}"
                    log(f"Gemini skip ({last_err})")
                    continue
                r.raise_for_status()
                parts = r.json()["candidates"][0]["content"]["parts"]
                txt = "".join(p.get("text", "") for p in parts).strip()
                if txt:
                    return txt
                last_err = f"{model} empty output"
            except Exception as e:
                last_err = f"{model}: {e}"
                log(f"Gemini error ({last_err})")
                time.sleep(5)
        time.sleep(15 * (round_idx + 1))
    raise RuntimeError(f"Gemini failed ({last_err})")


def extract_json_block(text: str) -> dict:
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip(), flags=re.I)
    m = re.search(r"\{.*\}", cleaned, flags=re.S)
    return json.loads(m.group(0) if m else cleaned)


def generate_blueprint(models: list, topic: dict) -> dict:
    prompt = f"""You are a top YouTube documentary strategist (like Vox, Timeline, Absolute History, Polar Outpost) for "The Frozen Logbook".
Topic: {topic['title_topic']}
Era: {topic['era']}
Chapters: {CHAPTERS_COUNT}

Return STRICT VALID JSON ONLY:
{{
  "yt_title": "High-CTR documentary title under 82 chars mentioning the famous expedition/ship name and human stakes",
  "cover_line1": "1 to 2 SHORT PUNCHY UPPERCASE WORDS (max 11 chars) for the top line of thumbnail (e.g. '11 MILES', '-60°F', '129 MEN', 'NOBODY', 'ZERO')",
  "cover_line2": "1 to 2 SHORT PUNCHY UPPERCASE WORDS (max 12 chars) for the glowing yellow second line creating a huge curiosity gap (e.g. 'FROM SAFETY', 'NO ESCAPE', 'VANISHED', 'SURVIVED', 'TOO LATE'). NEVER repeat words from yt_title!",
  "cover_badge": "Crisp documentary tag under 18 chars (e.g. '{topic['era']} • TRUE STORY' or '{topic['era']} • ANTARCTICA')",
  "yt_description_intro": "2 gripping, informative paragraphs summarizing the expedition, its crew, and why it became legendary.",
  "tags": ["12 lowercase YouTube tags"],
  "extra_wiki_queries": ["5 specific Wikimedia Commons search queries for real historical photos of the crew, ship, camp, and leaders of THIS exact expedition"],
  "chapters": [
    {{"number": 1, "title": "Short evocative title (3-5 words)", "focus": "2 sentences covering real crew members, ship/camp life, exact dates, decisions, and emotional turning points."}}
  ]
}}"""
    for attempt in range(2):
        raw = call_gemini(models, prompt, 0.72, 2400)
        try:
            return extract_json_block(raw)
        except Exception as e:
            if attempt == 1:
                raise
            log(f"Blueprint JSON parse retry: {e}")
            time.sleep(3)
    raise RuntimeError("Blueprint generation failed")


def generate_chapter_paragraphs(models: list, topic: dict, chapter: dict, chap_num: int, total: int) -> list:
    prompt = f"""Write Chapter {chap_num} of {total} for a deeply informative, cinematic English documentary on "{topic['title_topic']}" ({topic['era']}).
Chapter: {chapter['title']} — {chapter['focus']}

STRICT RULES:
1. Target length: ~{WORDS_PER_CHAPTER} words in clean paragraphs of 2-4 sentences separated by a blank line.
2. Focus strongly on the REAL PEOPLE — the expedition crew, captain, daily life onboard and on the ice, equipment, rations, real quotes/logbooks, exact dates, temperatures, and human decisions.
3. Start EVERY paragraph with one exact mood tag matching its emotion:
   [MOOD: mystery] (unknown lands, fog, polar night, strange discoveries)
   [MOOD: tense] (storms, cracking ice, danger, blizzards, starvation, survival crisis)
   [MOOD: sad] (tragedy, loss, frostbite, farewell letters, grief)
   [MOOD: hopeful] (departure, ambition, teamwork, warmth of camp, discovery, rescue)
4. Outside that starting tag, write ONLY spoken narration prose. NO headings, NO other brackets, NO markdown, NO lists."""
    text = call_gemini(models, prompt, 0.76, 3200)
    result, cur_mood = [], "mystery"
    for p in re.split(r"\n\s*\n", text):
        p = p.strip()
        if not p:
            continue
        m = re.match(r"^\s*\[MOOD\s*:\s*(sad|tense|mystery|hopeful)\]\s*", p, flags=re.I)
        if m:
            cur_mood = m.group(1).lower()
            p = p[m.end():].strip()
        p = re.sub(r"\s+", " ", re.sub(r"[*_#>`]", "", re.sub(r"\[.*?\]", "", p))).strip()
        if len(p) < 20:
            continue
        if not result and ("chapter" in p.lower() or chapter["title"].lower() in p.lower()) and len(p) < 85:
            continue
        result.append((cur_mood, p))
    return result or [("mystery", f"In {topic['era']}, the expedition set out into the frozen unknown.")]


# ================= WIKIMEDIA ПОИСК + АНТИДУБЛЬ ПО ПИКСЕЛЯМ =================
def extract_topic_keywords(topic: dict) -> list:
    stop = {"the", "and", "for", "with", "into", "from", "that", "their", "lost", "last", "most", "famous", "how", "why", "who", "men", "years", "months", "hours", "story", "stories", "tragedy", "mystery", "voyage", "expedition", "race", "pole", "ice", "sea", "ship", "history"}
    words = re.findall(r"[a-zA-Z]{4,}", topic["title_topic"].lower())
    return list(dict.fromkeys(w for w in words if w not in stop))


def search_wikimedia(query: str, limit=35) -> list:
    params = {
        "action": "query", "format": "json", "generator": "search",
        "gsrsearch": f"filetype:bitmap {query}", "gsrnamespace": 6, "gsrlimit": limit,
        "prop": "imageinfo", "iiprop": "url|size|mime|extmetadata", "iiurlwidth": 1920
    }
    try:
        r = requests.get(WIKI_API, params=params, headers=HEADERS, timeout=25)
        r.raise_for_status()
        return list(r.json().get("query", {}).get("pages", {}).values())
    except Exception as e:
        log(f"Wikimedia error '{query}': {e}")
        return []


def score_wiki_item(page: dict, kind: str, topic_kw: list) -> tuple:
    info_list = page.get("imageinfo", [])
    if not info_list:
        return False, -999, ""
    info = info_list[0]
    if info.get("mime") not in ("image/jpeg", "image/png"):
        return False, -999, ""
    w, h = info.get("width", 0), info.get("height", 0)
    if w < 780 or h < 450:
        return False, -999, ""
    ratio = w / max(h, 1)
    if ratio < 1.05 or ratio > 2.50:
        return False, -999, ""

    title = page.get("title", "").lower()
    meta = info.get("extmetadata", {})
    desc = re.sub(r"<[^>]+>", " ", meta.get("ImageDescription", {}).get("value", "")).lower()
    td = f"{title} {desc}"
    if any(b in td for b in BAD_TD):
        return False, -999, ""

    sc = (22 if 1.30 <= ratio <= 1.95 else 0) + (18 if w >= 1400 else 10 if w >= 1000 else 0)
    kw_hits = sum(1 for kw in topic_kw if kw in td)
    sc += min(kw_hits, 3) * 24

    if kind == "cover":
        if w < 900 or ratio < 1.15 or any(b in td for b in BAD_COVER):
            return False, -999, ""
        if any(k in td for k in ("ship", "ice", "antarctic", "arctic", "expedition", "titanic", "ocean", "storm", "painting", "camp")):
            sc += 35
    elif kind == "expedition":
        if any(c in td for c in BAD_MODERN_CAM) and kw_hits == 0:
            return False, -999, ""
        if any(k in td for k in ("expedition", "crew", "ship", "captain", "hut", "camp", "sledge", "dogs", "deck", "party", "officer", "antarctic", "arctic", "18", "19")):
            sc += 26
        if "sketch" in td or "pencil" in td:
            sc -= 20
    elif kind == "painting":
        if any(k in td for k in ("painting", "oil", "canvas", "watercolor", "illustration", "lithograph", "engraving", "aivazovsky", "bradford", "friedrich")):
            sc += 38
        if any(k in td for k in ("ship", "sea", "ice", "storm", "arctic", "antarctic", "expedition", "ocean", "iceberg")):
            sc += 22
    else:
        if w < 1100:
            return False, -999, ""
        if any(k in td for k in ("ice", "glacier", "arctic", "antarctic", "sea", "ocean", "iceberg", "snow", "mountain", "fjord", "storm", "ship", "coast")):
            sc += 30
    return True, sc, info.get("thumburl") or info.get("url", "")


def image_dhash(img: Image.Image) -> int:
    small = np.asarray(img.convert("L").resize((9, 8), Image.Resampling.BILINEAR), dtype=np.int16)
    bits = (small[:, 1:] > small[:, :-1]).flatten()
    h = 0
    for b in bits:
        h = (h << 1) | int(b)
    return h


def is_duplicate_hash(h: int, seen_hashes: list, threshold=7) -> bool:
    return any((h ^ old).bit_count() <= threshold for old in seen_hashes)


def download_unique_image(url: str, dest: Path, seen_hashes: list) -> bool:
    try:
        r = requests.get(url, headers=HEADERS, timeout=25)
        r.raise_for_status()
        img = Image.open(BytesIO(r.content))
        img.load()
        img = img.convert("RGB")
        if img.width < 750 or img.height < 430:
            return False
        dh = image_dhash(img)
        if is_duplicate_hash(dh, seen_hashes):
            return False
        img.save(dest, "JPEG", quality=93)
        seen_hashes.append(dh)
        return True
    except Exception:
        return False


def cover_drama_score(path: Path) -> float:
    arr = np.asarray(Image.open(path).convert("RGB").resize((320, 180)), dtype=np.float32) / 255.0
    luma = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]
    mean_l, std_l = float(np.mean(luma)), float(np.std(luma))
    dark_r = float(np.mean(luma < 0.38))
    sat = float(np.mean(np.max(arr, axis=2) - np.min(arr, axis=2)))
    sc = std_l * 130.0 + dark_r * 45.0 + sat * 45.0
    if mean_l > 0.72:
        sc -= 60.0
    if mean_l < 0.08:
        sc -= 30.0
    return sc


def collect_media(topic: dict, extra_queries: list, img_dir: Path) -> dict:
    img_dir.mkdir(parents=True, exist_ok=True)
    used_urls, seen_hashes = set(), []
    topic_kw = extract_topic_keywords(topic)

    def gather(queries: list, kind: str, target: int) -> list:
        cands, seen_q = [], set()
        for q in queries:
            for p in search_wikimedia(q, 35):
                ok, sc, url = score_wiki_item(p, kind, topic_kw)
                if ok and url and url not in used_urls and url not in seen_q:
                    seen_q.add(url)
                    cands.append((sc, url))
            time.sleep(0.28)
        cands.sort(reverse=True)
        saved = []
        for sc, url in cands:
            if len(saved) >= target:
                break
            out = img_dir / f"{kind}_{len(saved):03d}.jpg"
            if download_unique_image(url, out, seen_hashes):
                used_urls.add(url)
                saved.append(out)
                log(f"  [{kind}] {out.name} (sc={sc})")
        return saved

    need_exp = 8 if MODE == "test" else 42
    need_paint = 4 if MODE == "test" else 18
    need_loc = 4 if MODE == "test" else 22

    cover_q = topic.get("cover_queries") or [topic.get("cover_query", topic["title_topic"])]
    exp_q = list(topic.get("expedition_queries") or topic.get("archive_queries") or []) + list(extra_queries or [])
    paint_q = list(topic.get("painting_queries") or []) + [
        "William Bradford Arctic ship painting",
        "Icebergs sailing ship oil painting",
        "19th century polar ship ice painting",
        "stormy sea sailing ship oil painting"
    ]
    loc_q = list(topic.get("location_queries") or topic.get("ambient_queries") or [])

    if MODE == "prod":
        exp_q += [
            "polar expedition crew ship 1910 photograph",
            "antarctic expedition explorers sledging camp 1912",
            "arctic expedition ship pack ice 1900 photograph"
        ]
        loc_q += [
            "Antarctica icebergs ocean dramatic light",
            "Arctic sea ice glacier dramatic landscape",
            "North Atlantic stormy waves dark ocean"
        ]

    cover_pool = gather(cover_q + paint_q[:2], "cover", 5)
    exp_list = gather(exp_q, "expedition", need_exp)
    paint_list = gather(paint_q, "painting", need_paint)
    loc_list = gather(loc_q, "location", need_loc)

    if cover_pool:
        scored = sorted([(cover_drama_score(p), p) for p in cover_pool], reverse=True)
        best_cover = scored[0][1]
        log(f"Cover picked: {best_cover.name} (drama={scored[0][0]:.1f})")
    else:
        best_cover = (exp_list or paint_list or loc_list)[0]

    return {"cover": best_cover, "expedition": exp_list, "painting": paint_list, "location": loc_list}


# ================= ПОКРАСКА + ТОПОВОЕ HIGH-CTR ПРЕВЬЮ =================
def fit_crop(img: Image.Image, tw: int, th: int) -> Image.Image:
    sr, dr = img.width / img.height, tw / th
    nw, nh = (int(round(th * sr)), th) if sr > dr else (tw, int(round(tw / sr)))
    img = img.resize((nw, nh), Image.Resampling.LANCZOS)
    return img.crop(((nw - tw) // 2, (nh - th) // 2, (nw + tw) // 2, (nh + th) // 2))


def grade_styled(src: Path, dst: Path, style: str, w=2304, h=1296):
    img = fit_crop(Image.open(src).convert("RGB"), w, h)
    probe = np.asarray(img.resize((120, 68)), dtype=np.float32) / 255.0
    is_bw = float(np.mean(np.max(probe, axis=2) - np.min(probe, axis=2))) < 0.065

    if style == "cover":
        img = img.filter(ImageFilter.UnsharpMask(radius=2.2, percent=155, threshold=3))
        img = ImageEnhance.Contrast(img).enhance(1.28)
        img = ImageEnhance.Color(img).enhance(1.12 if not is_bw else 0.5)
    elif style == "expedition":
        img = img.filter(ImageFilter.UnsharpMask(radius=1.8, percent=130, threshold=3))
        img = ImageEnhance.Contrast(img).enhance(1.16)
        if not is_bw:
            img = ImageEnhance.Color(img).enhance(1.06)
    elif style == "painting":
        img = img.filter(ImageFilter.UnsharpMask(radius=1.6, percent=115, threshold=3))
        img = ImageEnhance.Contrast(img).enhance(1.15)
        img = ImageEnhance.Color(img).enhance(1.08)
    else:
        img = img.filter(ImageFilter.UnsharpMask(radius=1.4, percent=105, threshold=4))
        img = ImageEnhance.Contrast(img).enhance(1.14)
        img = ImageEnhance.Color(img).enhance(0.90)

    arr = np.clip(np.asarray(img, dtype=np.float32) / 255.0, 0.0, 1.0)
    sm = 0.40 if style == "cover" else 0.26
    arr = arr * arr * (3.0 - 2.0 * arr) * sm + arr * (1.0 - sm)

    luma = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]
    sh = np.clip(1.0 - luma * 1.45, 0.0, 1.0)
    hi = np.clip((luma - 0.58) * 1.8, 0.0, 1.0)

    if style == "cover":
        # Ледяной сине-бирюзовый контраст в тенях + чистые яркие света (по стандарту топовых документалок)
        if is_bw:
            arr[:, :, 0] = luma * 0.84 + hi * 0.05
            arr[:, :, 1] = luma * 0.96 + sh * 0.02
            arr[:, :, 2] = luma * 1.08 + sh * 0.08
        else:
            arr[:, :, 0] += -sh * 0.055 + hi * 0.025
            arr[:, :, 1] += sh * 0.015 + hi * 0.015
            arr[:, :, 2] += sh * 0.095 + hi * 0.020
        arr *= 0.94
    elif style == "expedition" and is_bw:
        arr[:, :, 0] = luma - sh * 0.015 + hi * 0.012
        arr[:, :, 1] = luma + hi * 0.006
        arr[:, :, 2] = luma + sh * 0.022
        arr *= 0.93
    elif style == "location":
        arr[:, :, 0] += -sh * 0.045
        arr[:, :, 1] += sh * 0.008
        arr[:, :, 2] += sh * 0.055 + hi * 0.015
        arr *= 0.91
    else:
        arr[:, :, 0] += -sh * 0.02 + hi * 0.018
        arr[:, :, 2] += sh * 0.025
        arr *= 0.93

    yy, xx = np.ogrid[:h, :w]
    d2 = ((xx - w / 2.0) / (w / 2.0)) ** 2 + ((yy - h / 2.0) / (h / 2.0)) ** 2
    vig = np.clip(1.0 - (0.32 if style == "cover" else 0.28) * d2, 0.42, 1.0).astype(np.float32)
    arr *= vig[:, :, None]

    if style == "expedition":
        arr += np.random.default_rng(42).normal(0.0, 0.010, (h, w, 1)).astype(np.float32)

    out = (np.clip(arr, 0.0, 1.0) * 255.0).astype(np.uint8)
    Image.fromarray(out).save(dst, "JPEG", quality=93)


def make_chapter_card(num: int, title: str, era: str, dst: Path):
    w, h = 2304, 1296
    yy = np.linspace(0, 1, h, dtype=np.float32)[:, None]
    xx = np.linspace(0, 1, w, dtype=np.float32)[None, :]
    rad = np.sqrt((xx - 0.5) ** 2 + (yy - 0.5) ** 2)
    bg = np.stack([
        np.clip(14 - rad * 11, 4, 22),
        np.clip(24 - rad * 16, 8, 34),
        np.clip(36 - rad * 22, 14, 48)
    ], axis=2)
    bg = np.clip(bg + np.random.default_rng(num).normal(0, 2.4, (h, w, 1)), 0, 255).astype(np.uint8)

    img = Image.fromarray(bg)
    draw = ImageDraw.Draw(img)
    roman = ["I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X", "XI", "XII"]
    n_str = roman[num - 1] if num <= len(roman) else str(num)

    f_sub, f_main, f_era = load_font(40, False), load_font(86, True), load_font(32, False)
    gold, ice = (242, 208, 107), (178, 200, 218)

    top_txt = f"CHAPTER  {n_str}"
    b1 = draw.textbbox((0, 0), top_txt, font=f_sub)
    draw.text(((w - (b1[2] - b1[0])) // 2, 470), top_txt, font=f_sub, fill=ice)
    draw.line([(w // 2 - 170, 545), (w // 2 + 170, 545)], fill=gold, width=3)

    main_txt = title.upper()
    b2 = draw.textbbox((0, 0), main_txt, font=f_main)
    if (b2[2] - b2[0]) > 1880:
        f_main = load_font(66, True)
        b2 = draw.textbbox((0, 0), main_txt, font=f_main)
    draw.text(((w - (b2[2] - b2[0])) // 2, 588), main_txt, font=f_main, fill=gold)

    era_txt = f"THE FROZEN LOGBOOK  •  {era}"
    b3 = draw.textbbox((0, 0), era_txt, font=f_era)
    draw.text(((w - (b3[2] - b3[0])) // 2, 742), era_txt, font=f_era, fill=(130, 152, 168))
    img.save(dst, "JPEG", quality=93)


def make_thumbnail(cover_src: Path, line1: str, line2: str, badge_txt: str, dst: Path):
    """
    Превью по стандартам топовых YouTube-документалок (Timeline / Vox / Polar Outpost):
    - Полноэкранный сочный кадр без дешёвых рамок
    - Мягкий кино-градиент слева (справа чистая сцена + пустой угол под 1:00:00)
    - Огромный жирный Sans-Serif (белый + яркий жёлтый) с размытой глубокой тенью
    - Контрастная красная документальная плашка сверху слева
    """
    w, h = 1280, 720
    tmp = dst.parent / "_cover_graded.jpg"
    grade_styled(cover_src, tmp, style="cover", w=w, h=h)
    base = Image.open(tmp).convert("RGBA")

    # 1. Плавный градиент слева (под текст) и лёгкий снизу, правая часть остаётся яркой и чёткой
    xx = np.linspace(0.0, 1.0, w, dtype=np.float32)[None, :]
    yy = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]
    left_mask = np.clip((0.66 - xx) / 0.66, 0.0, 1.0) ** 1.45 * 225.0
    bot_mask = np.clip((yy - 0.55) / 0.45, 0.0, 1.0) ** 1.6 * 135.0
    alpha_arr = np.clip(np.maximum(left_mask, bot_mask), 0, 230).astype(np.uint8)
    grad_rgba = np.zeros((h, w, 4), dtype=np.uint8)
    grad_rgba[:, :, 0] = 6
    grad_rgba[:, :, 1] = 13
    grad_rgba[:, :, 2] = 22
    grad_rgba[:, :, 3] = alpha_arr
    img = Image.alpha_composite(base, Image.fromarray(grad_rgba, "RGBA"))

    # 2. Красная документальная плашка сверху слева
    badge = badge_txt.upper().strip()[:22]
    f_badge = load_font(30, bold=True, sans=True)
    tmp_draw = ImageDraw.Draw(img)
    bb = tmp_draw.textbbox((0, 0), badge, font=f_badge)
    bw, bh = bb[2] - bb[0], bb[3] - bb[1]
    bx, by = 64, 62
    badge_layer = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    bd = ImageDraw.Draw(badge_layer)
    bd.rounded_rectangle([(bx, by), (bx + bw + 36, by + bh + 22)], radius=6, fill=(198, 34, 34, 240))
    bd.text((bx + 18, by + 8), badge, font=f_badge, fill=(255, 255, 255, 255))
    img = Image.alpha_composite(img, badge_layer)

    # 3. Огромный 2-строчный заголовок Sans-Serif слева (макс. читаемость на экране телефона!)
    l1 = line1.upper().strip()[:14]
    l2 = line2.upper().strip()[:15]
    lines = [x for x in (l1, l2) if x]

    font_size = 118 if len(lines) == 2 else 128
    f_big = load_font(font_size, bold=True, sans=True)
    while font_size > 74:
        max_w = max(tmp_draw.textbbox((0, 0), ln, font=f_big)[2] for ln in lines)
        if max_w <= 760:
            break
        font_size -= 6
        f_big = load_font(font_size, bold=True, sans=True)

    line_step = int(font_size * 1.12)
    y_start = int(h * 0.52 - (len(lines) * line_step) * 0.35)
    x_text = 92

    # Вертикальная золотая акцент-полоса слева от заголовка
    accent = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    ad = ImageDraw.Draw(accent)
    bar_top = y_start + 12
    bar_bot = y_start + len(lines) * line_step - 10
    ad.rounded_rectangle([(64, bar_top), (76, bar_bot)], radius=4, fill=(255, 206, 52, 255))
    img = Image.alpha_composite(img, accent)

    # Мягкая глубокая тень (GaussianBlur) под текстом
    shadow = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    sd = ImageDraw.Draw(shadow)
    for i, ln in enumerate(lines):
        sd.text((x_text + 5, y_start + i * line_step + 7), ln, font=f_big, fill=(0, 0, 0, 235), stroke_width=8, stroke_fill=(0, 0, 0, 235))
    shadow = shadow.filter(ImageFilter.GaussianBlur(radius=7))
    img = Image.alpha_composite(img, shadow)

    # Чистый жирный текст с чёткой тёмной обводкой
    text_layer = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    td = ImageDraw.Draw(text_layer)
    for i, ln in enumerate(lines):
        col = (255, 255, 255, 255) if i == 0 else (255, 208, 56, 255)
        td.text((x_text, y_start + i * line_step), ln, font=f_big, fill=col, stroke_width=4, stroke_fill=(8, 14, 22, 255))
    img = Image.alpha_composite(img, text_layer)

    img.convert("RGB").save(dst, "JPEG", quality=94)


# ================= АДАПТИВНАЯ МУЗЫКА + "УУУУУХХХХ" + ВЕТЕР =================
def build_reverb_ir(sr: int, dur=2.0) -> tuple:
    n = int(sr * dur)
    env = np.exp(-np.linspace(0, dur, n, dtype=np.float32) * 3.1)
    rng = np.random.default_rng(777)
    sos = signal.butter(2, 1600 / (sr / 2.0), btype="low", output="sos")
    out = []
    for _ in range(2):
        ir = signal.sosfilt(sos, rng.normal(0, 1, n).astype(np.float32) * env).astype(np.float32)
        out.append(ir / (np.sqrt(np.sum(ir ** 2)) + 1e-8))
    return out[0], out[1]


def synth_whoosh_swell(sr: int, dur=4.6) -> tuple:
    n = int(sr * dur)
    t = np.linspace(0, dur, n, dtype=np.float32)
    pt = 1.9
    env = np.where(t < pt, (t / pt) ** 1.7, np.exp(-((t - pt) / 1.15) ** 1.4)).astype(np.float32)
    freq = 38.0 + 28.0 * np.exp(-((t - pt) / 1.1) ** 2)
    ph = 2.0 * np.pi * np.cumsum(freq) / sr
    sub = (np.sin(ph) * 0.65 + np.sin(2.0 * ph) * 0.22) * env

    wn = np.random.default_rng(101).normal(0, 1, n).astype(np.float32)
    w_lo = signal.sosfilt(signal.butter(3, 240 / (sr / 2.0), btype="low", output="sos"), wn).astype(np.float32)
    w_mid = signal.sosfilt(signal.butter(3, [220 / (sr / 2.0), 820 / (sr / 2.0)], btype="band", output="sos"), wn).astype(np.float32)
    pmask = np.exp(-((t - pt) / 0.75) ** 2).astype(np.float32)
    wl = (w_lo * 1.4 + w_mid * 2.2 * pmask) * env
    wr = np.roll(wl, int(sr * 0.018))
    shim = (np.sin(2 * np.pi * 110.0 * t) * 0.14 + np.sin(2 * np.pi * 164.81 * t) * 0.09) * (env ** 1.3)
    return ((sub + wl * 0.55 + shim) * 0.42).astype(np.float32), ((sub + wr * 0.55 + shim * 0.95) * 0.42).astype(np.float32)


def synth_mood_segment(mood: str, dur: float, sr: int, seed: int) -> tuple:
    n = max(1, int(round(dur * sr)))
    t = np.linspace(0, dur, n, dtype=np.float32)
    rng = np.random.default_rng(seed)
    MOODS = {
        "sad": ([(73.42, 146.83, 174.61, 220.0), (58.27, 116.54, 174.61, 220.0), (98.0, 146.83, 174.61, 233.08), (55.0, 110.0, 146.83, 220.0)],
                [293.66, 329.63, 349.23, 440.0, 523.25, 587.33], 620.0, 6.5, (3.2, 5.2), 0.0),
        "tense": ([(65.41, 130.81, 155.56, 196.0), (69.3, 138.59, 164.81, 207.65), (61.74, 123.47, 146.83, 185.0), (65.41, 130.81, 155.56, 196.0)],
                  [261.63, 277.18, 311.13, 392.0, 415.3], 500.0, 5.5, (3.8, 6.2), 0.28),
        "mystery": ([(55.0, 110.0, 164.81, 246.94), (87.31, 130.81, 164.81, 220.0), (82.41, 123.47, 164.81, 246.94), (73.42, 110.0, 164.81, 220.0)],
                    [329.63, 392.0, 440.0, 493.88, 587.33, 659.25], 680.0, 7.0, (2.8, 4.8), 0.0),
        "hopeful": ([(82.41, 123.47, 196.0, 246.94), (65.41, 130.81, 196.0, 246.94), (98.0, 146.83, 196.0, 246.94), (73.42, 146.83, 196.0, 220.0)],
                    [392.0, 440.0, 493.88, 587.33, 659.25, 783.99], 840.0, 6.0, (2.2, 3.8), 0.0)
    }
    chords, p_notes, lpf, step_s, p_gap, pulse = MOODS.get(mood, MOODS["mystery"])
    pad_l, pad_r = np.zeros(n, dtype=np.float32), np.zeros(n, dtype=np.float32)

    pos, ci = 0.0, 0
    while pos < dur:
        sl = min(step_s + 1.8, dur - pos)
        if sl < 0.3:
            break
        i0 = int(pos * sr)
        ml = min(int(sl * sr), n - i0)
        tt = np.linspace(0, ml / sr, ml, dtype=np.float32)
        fd = min(int(1.4 * sr), ml // 2)
        env = np.ones(ml, dtype=np.float32)
        if fd > 0:
            env[:fd], env[-fd:] = np.linspace(0, 1, fd, dtype=np.float32), np.linspace(1, 0, fd, dtype=np.float32)
        vib = 1.0 + 0.0018 * np.sin(2.0 * np.pi * 0.22 * tt)
        cvib = np.cumsum(vib) / sr
        s_l, s_r = np.zeros(ml, dtype=np.float32), np.zeros(ml, dtype=np.float32)
        for k, f0 in enumerate(chords[ci % len(chords)]):
            wa = 0.34 if k == 0 else 0.22
            pl, pr = 2.0 * np.pi * (f0 - 0.18) * cvib, 2.0 * np.pi * (f0 + 0.18) * cvib
            s_l += wa * (np.sin(pl) + 0.42 * np.sin(2 * pl) + 0.18 * np.sin(3 * pl) + 0.07 * np.sin(4 * pl))
            s_r += wa * (np.sin(pr) + 0.42 * np.sin(2 * pr) + 0.18 * np.sin(3 * pr) + 0.07 * np.sin(4 * pr))
        pad_l[i0:i0 + ml] += s_l * env
        pad_r[i0:i0 + ml] += s_r * env
        pos += step_s
        ci += 1

    if pulse > 0:
        pe = 1.0 - pulse * (0.5 + 0.5 * np.sin(2.0 * np.pi * 0.55 * t))
        pad_l *= pe
        pad_r *= pe

    sos_pad = signal.butter(3, lpf / (sr / 2.0), btype="low", output="sos")
    pad_l = signal.sosfilt(sos_pad, pad_l).astype(np.float32)
    pad_r = signal.sosfilt(sos_pad, pad_r).astype(np.float32)

    pn_l, pn_r = np.zeros(n, dtype=np.float32), np.zeros(n, dtype=np.float32)
    ppos = float(rng.uniform(0.6, 1.8))
    while ppos < dur - 0.8:
        nf = float(rng.choice(p_notes))
        i0 = int(ppos * sr)
        ml = min(int(min(3.4, dur - ppos) * sr), n - i0)
        tt = np.linspace(0, ml / sr, ml, dtype=np.float32)
        nev = (np.minimum(tt / 0.038, 1.0) * np.exp(-tt * 1.45)).astype(np.float32)
        wv = (np.sin(2 * np.pi * nf * tt) * 0.65 + np.sin(4 * np.pi * nf * tt) * 0.24 * np.exp(-tt * 2.8)) * nev * 0.30
        pan = float(rng.uniform(0.28, 0.72))
        pn_l[i0:i0 + ml] += wv * (1.0 - pan)
        pn_r[i0:i0 + ml] += wv * pan
        ppos += float(rng.uniform(p_gap[0], p_gap[1]))

    sos_p = signal.butter(2, 1350 / (sr / 2.0), btype="low", output="sos")
    pn_l = signal.sosfilt(sos_p, pn_l).astype(np.float32)
    pn_r = signal.sosfilt(sos_p, pn_r).astype(np.float32)
    return pad_l * 0.42 + pn_l * 0.85, pad_r * 0.42 + pn_r * 0.85


def build_soundscape(total_dur: float, card_dur: float, mood_tl: list, out_wav: Path, chap_idx: int):
    sr = 24000
    n = int(round(total_dur * sr))
    mix_l, mix_r = np.zeros(n, dtype=np.float32), np.zeros(n, dtype=np.float32)

    merged = []
    for st, en, md in mood_tl:
        if merged and merged[-1][2] == md:
            merged[-1] = (merged[-1][0], en, md)
        else:
            merged.append((st, en, md))

    xf = 2.4
    for idx, (st, en, md) in enumerate(merged):
        s0 = max(card_dur - 1.2, st - (xf * 0.5 if idx > 0 else 0.0))
        s1 = min(total_dur, en + (xf * 0.5 if idx < len(merged) - 1 else 1.5))
        if s1 - s0 < 0.5:
            continue
        sl, sr_c = synth_mood_segment(md, s1 - s0, sr, chap_idx * 100 + idx)
        i0 = int(s0 * sr)
        ml = min(len(sl), n - i0)
        sl, sr_c = sl[:ml], sr_c[:ml]
        fd = min(int(xf * sr), ml // 2)
        env = np.ones(ml, dtype=np.float32)
        if fd > 0:
            env[:fd], env[-fd:] = np.linspace(0, 1, fd, dtype=np.float32), np.linspace(1, 0, fd, dtype=np.float32)
        mix_l[i0:i0 + ml] += sl * env
        mix_r[i0:i0 + ml] += sr_c * env

    irl, irr = build_reverb_ir(sr, 2.0)
    ml_f = mix_l * 0.52 + signal.oaconvolve(mix_l, irl, mode="full")[:n].astype(np.float32) * 0.48
    mr_f = mix_r * 0.52 + signal.oaconvolve(mix_r, irr, mode="full")[:n].astype(np.float32) * 0.48
    pk = max(float(np.max(np.abs(ml_f))), float(np.max(np.abs(mr_f))), 1e-6)
    ml_f, mr_f = ml_f / pk * 0.24, mr_f / pk * 0.24

    whl, whr = synth_whoosh_swell(sr, min(4.6, card_dur + 0.3))
    wn = min(len(whl), n)
    ml_f[:wn] += whl[:wn]
    mr_f[:wn] += whr[:wn]

    rng = np.random.default_rng(chap_idx + 500)
    t = np.linspace(0, total_dur, n, dtype=np.float32)
    sos_w = signal.butter(3, [48 / (sr / 2.0), 330 / (sr / 2.0)], btype="band", output="sos")
    gust = (0.62 + 0.24 * np.sin(2 * np.pi * 0.11 * t) + 0.14 * np.sin(2 * np.pi * 0.067 * t + 1.2)).astype(np.float32)
    wl = signal.sosfilt(sos_w, rng.normal(0, 1, n).astype(np.float32)).astype(np.float32)
    wr = signal.sosfilt(sos_w, rng.normal(0, 1, n).astype(np.float32)).astype(np.float32)
    wl = wl / (np.std(wl) + 1e-6) * 0.048 * gust
    wr = wr / (np.std(wr) + 1e-6) * 0.048 * gust

    fl, fr = np.clip(ml_f + wl, -0.95, 0.95), np.clip(mr_f + wr, -0.95, 0.95)
    fe = min(int(1.2 * sr), n // 4)
    fl[:fe] *= np.linspace(0, 1, fe, dtype=np.float32)
    fr[:fe] *= np.linspace(0, 1, fe, dtype=np.float32)
    fl[-fe:] *= np.linspace(1, 0, fe, dtype=np.float32)
    fr[-fe:] *= np.linspace(1, 0, fe, dtype=np.float32)
    wavfile.write(str(out_wav), sr, (np.stack([fl, fr], axis=1) * 32767.0).astype(np.int16))


# ================= ОЗВУЧКА + ЖЁЛТЫЕ СУБТИТРЫ =================
async def synth_paragraph_tts(text: str, mp3_path: Path) -> list:
    kwargs = {"text": text, "voice": VOICE_NAME, "rate": VOICE_RATE, "pitch": VOICE_PITCH}
    if "boundary" in inspect.signature(edge_tts.Communicate.__init__).parameters:
        kwargs["boundary"] = "WordBoundary"

    we, se = [], []
    for attempt in range(4):
        try:
            we.clear()
            se.clear()
            comm = edge_tts.Communicate(**kwargs)
            with open(mp3_path, "wb") as f:
                async for ch in comm.stream():
                    tp = ch.get("type")
                    if tp == "audio":
                        f.write(ch["data"])
                    elif tp == "WordBoundary":
                        st = ch["offset"] / 1e7
                        we.append((st, st + ch["duration"] / 1e7, ch["text"]))
                    elif tp == "SentenceBoundary":
                        st = ch["offset"] / 1e7
                        se.append((st, st + ch["duration"] / 1e7, ch["text"]))
            if mp3_path.exists() and mp3_path.stat().st_size > 1000:
                break
        except Exception:
            if attempt == 3:
                raise
            await asyncio.sleep(3 * (attempt + 1))

    if we:
        blocks, cw, cs, ce = [], [], None, 0.0
        for st, en, w in we:
            if cs is None:
                cs = st
            cw.append(w)
            ce = max(en, st + 0.15)
            if len(cw) >= 8 or (w.endswith((".", "!", "?", ";", ",")) and len(cw) >= 5):
                blocks.append((cs, ce, " ".join(cw)))
                cw, cs = [], None
        if cw and cs is not None:
            blocks.append((cs, ce, " ".join(cw)))
        return blocks
    if se:
        return se
    dur = get_duration(mp3_path)
    words = text.split()
    parts = [" ".join(words[i:i + 8]) for i in range(0, len(words), 8)] or [text]
    slot = dur / len(parts)
    return [(i * slot, (i + 1) * slot, p) for i, p in enumerate(parts)]


def build_chapter_audio_and_subs(paragraphs: list, chap_dir: Path, card_dur: float, chap_idx: int) -> tuple:
    pause_sec = 0.95
    pause_wav = chap_dir / "pause.wav"
    run_cmd(["ffmpeg", "-y", "-f", "lavfi", "-i", "anullsrc=r=48000:cl=stereo", "-t", str(pause_sec), "-c:a", "pcm_s16le", str(pause_wav)])

    concat_list = chap_dir / "voice_concat.txt"
    all_subs, mood_tl, cursor = [], [], card_dur

    with open(concat_list, "w", encoding="utf-8") as cf:
        for idx, (mood, para) in enumerate(paragraphs):
            raw_mp3, wav_p = chap_dir / f"p_{idx:03d}.mp3", chap_dir / f"p_{idx:03d}.wav"
            events = asyncio.run(synth_paragraph_tts(para, raw_mp3))
            run_cmd(["ffmpeg", "-y", "-i", str(raw_mp3), "-ar", "48000", "-ac", "2", "-c:a", "pcm_s16le", str(wav_p)])
            dur = get_duration(wav_p)
            for st, en, txt in events:
                clean = txt.replace("\n", " ").replace("\r", " ").replace("{", "").replace("}", "").strip()
                if clean:
                    all_subs.append((cursor + st, cursor + min(en, dur), clean))
            mood_tl.append((cursor, cursor + dur + pause_sec, mood))
            cf.write(f"file '{wav_p.name}'\n")
            cursor += dur
            if idx < len(paragraphs) - 1:
                cf.write(f"file '{pause_wav.name}'\n")
                cursor += pause_sec

    raw_voice, master_voice = chap_dir / "voice_raw.wav", chap_dir / "voice_master.wav"
    run_cmd(["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", "voice_concat.txt", "-c", "copy", raw_voice.name], cwd=chap_dir)
    af = "equalizer=f=120:t=q:w=1.2:g=3.5,equalizer=f=6500:t=q:w=1.5:g=-3.0,acompressor=threshold=-18dB:ratio=2.4:attack=15:release=160,loudnorm=I=-16:TP=-1.5:LRA=11"
    run_cmd(["ffmpeg", "-y", "-i", raw_voice.name, "-af", af, "-ar", "48000", "-ac", "2", "-c:a", "pcm_s16le", master_voice.name], cwd=chap_dir)

    total_dur = card_dur + get_duration(master_voice) + 2.2
    sc_wav = chap_dir / "soundscape.wav"
    log(f"Chapter {chap_idx}: composing adaptive music ({len(mood_tl)} mood blocks) + whoosh...")
    build_soundscape(total_dur, card_dur, mood_tl, sc_wav, chap_idx)

    mixed_m4a = chap_dir / "chapter_audio.m4a"
    d_ms = int(card_dur * 1000)
    run_cmd([
        "ffmpeg", "-y", "-i", master_voice.name, "-i", sc_wav.name,
        "-filter_complex", f"[0:a]adelay={d_ms}|{d_ms},apad=whole_dur={total_dur:.3f}[v];[1:a]aresample=48000[bg];[v][bg]amix=inputs=2:duration=first:dropout_transition=2:normalize=0[aout]",
        "-map", "[aout]", "-t", f"{total_dur:.3f}", "-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-ac", "2", mixed_m4a.name
    ], cwd=chap_dir)

    ass_path = chap_dir / "subs.ass"
    ass_hdr = (
        "[Script Info]\nScriptType: v4.00+\nPlayResX: 1920\nPlayResY: 1080\nWrapStyle: 0\n\n"
        "[V4+ Styles]\nFormat: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding\n"
        "Style: Default,Liberation Serif,48,&H006BD0F2,&H006BD0F2,&H00101418,&H88000000,1,0,0,0,100,100,0.5,0,1,2.6,1.8,2,140,140,68,1\n\n"
        "[Events]\nFormat: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n"
    )
    with open(ass_path, "w", encoding="utf-8") as sf:
        sf.write(ass_hdr)
        for st, en, txt in all_subs:
            sf.write(f"Dialogue: 0,{format_ts_ass(st)},{format_ts_ass(max(en, st + 0.4))},Default,,0,0,0,,{txt}\n")
    return mixed_m4a, ass_path, total_dur


# ================= ПЛАВНАЯ КАМЕРА 24 FPS В ОДИН ПРОХОД =================
def warp_frame(img_bgr: np.ndarray, zoom: float, px: float, py: float) -> np.ndarray:
    sh, sw = img_bgr.shape[:2]
    ow, oh = 1920, 1080
    sc = (ow / float(sw)) * zoom
    dx, dy = max(0.0, (sw * sc - ow) * 0.5), max(0.0, (sh * sc - oh) * 0.5)
    tx, ty = (ow - sw * sc) * 0.5 - px * dx, (oh - sh * sc) * 0.5 - py * dy
    mat = np.array([[sc, 0.0, tx], [0.0, sc, ty]], dtype=np.float32)
    return cv2.warpAffine(img_bgr, mat, (ow, oh), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)


def motion_at(mot: str, u: float) -> tuple:
    if mot == "zoom_in":
        return 1.02 + 0.10 * u, 0.0, 0.0
    if mot == "zoom_out":
        return 1.12 - 0.10 * u, 0.0, 0.0
    if mot == "pan_up":
        return 1.09 + 0.04 * u, 0.0, 0.85 - 1.70 * u
    if mot == "pan_down":
        return 1.09 + 0.04 * u, 0.0, -0.85 + 1.70 * u
    if mot == "pan_right":
        return 1.09 + 0.04 * u, -0.85 + 1.70 * u, 0.0
    return 1.09 + 0.04 * u, 0.85 - 1.70 * u, 0.0


def render_chapter(chap_idx: int, title: str, era: str, paragraphs: list, img_cycle: list, offset: int, work_dir: Path) -> tuple:
    chap_dir = work_dir / f"chap_{chap_idx:02d}"
    chap_dir.mkdir(parents=True, exist_ok=True)
    card_dur = 4.6

    log(f"Chapter {chap_idx}: voice + yellow subtitles...")
    audio_m4a, ass_path, total_dur = build_chapter_audio_and_subs(paragraphs, chap_dir, card_dur, chap_idx)

    card_jpg = chap_dir / "card.jpg"
    make_chapter_card(chap_idx, title, era, card_jpg)
    card_bgr = cv2.imread(str(card_jpg))

    total_frames = int(round(total_dur * FPS))
    card_frames = min(int(round(card_dur * FPS)), total_frames - FPS)
    body_frames = total_frames - card_frames
    n_scenes = max(2, int(round((body_frames / FPS) / SCENE_TARGET_SEC)))
    motions = ["zoom_in", "pan_up", "zoom_out", "pan_down", "pan_right", "pan_left"]
    xf = min(FPS, max(10, body_frames // (n_scenes * 3)))

    bounds = [int(round(s * body_frames / n_scenes)) for s in range(n_scenes + 1)]
    vis_start = [0 if s == 0 else max(0, bounds[s] - xf) for s in range(n_scenes)]
    vis_end = [bounds[s + 1] for s in range(n_scenes)]

    final_chap = work_dir / f"chapter_{chap_idx:02d}_final.mp4"
    ff_log = chap_dir / "ffmpeg_render.log"

    log(f"Chapter {chap_idx}: rendering {total_frames} smooth frames ({n_scenes} scenes)...")
    with open(ff_log, "wb") as lf:
        proc = subprocess.Popen([
            "ffmpeg", "-y",
            "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", "1920x1080", "-r", str(FPS), "-i", "pipe:0",
            "-i", audio_m4a.name,
            "-vf", f"subtitles={ass_path.name}",
            "-map", "0:v:0", "-map", "1:a:0",
            "-c:v", "libx264", "-preset", "superfast", "-crf", "21",
            "-pix_fmt", "yuv420p", "-r", str(FPS), "-video_track_timescale", "24000",
            "-c:a", "copy", "-shortest",
            str(final_chap.resolve())
        ], stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=lf, cwd=chap_dir)

        try:
            fi_c, fo_c = int(0.8 * FPS), int(0.75 * FPS)
            for f in range(card_frames):
                u = f / float(max(1, card_frames - 1))
                frame = warp_frame(card_bgr, 1.00 + 0.15 * u, 0.0, 0.0)
                if f < fi_c:
                    frame = cv2.convertScaleAbs(frame, alpha=f / float(fi_c))
                elif f > card_frames - fo_c:
                    frame = cv2.convertScaleAbs(frame, alpha=max(0.0, (card_frames - f) / float(fo_c)))
                proc.stdin.write(frame.tobytes())

            del card_bgr
            s = 0
            cur_img = cv2.imread(str(img_cycle[(offset + s) % len(img_cycle)]))
            nxt_img = cv2.imread(str(img_cycle[(offset + s + 1) % len(img_cycle)])) if n_scenes > 1 else None
            fi_b, fo_b = int(0.7 * FPS), int(1.1 * FPS)

            for f in range(body_frames):
                while s < n_scenes - 1 and f >= bounds[s + 1]:
                    s += 1
                    cur_img = nxt_img
                    nxt_img = cv2.imread(str(img_cycle[(offset + s + 1) % len(img_cycle)])) if s < n_scenes - 1 else None

                u_c = (f - vis_start[s]) / float(max(1, vis_end[s] - vis_start[s]))
                fr = warp_frame(cur_img, *motion_at(motions[(offset + s) % len(motions)], u_c))

                if s < n_scenes - 1 and f >= bounds[s + 1] - xf and nxt_img is not None:
                    a = (f - (bounds[s + 1] - xf)) / float(xf)
                    u_n = (f - vis_start[s + 1]) / float(max(1, vis_end[s + 1] - vis_start[s + 1]))
                    fr_n = warp_frame(nxt_img, *motion_at(motions[(offset + s + 1) % len(motions)], u_n))
                    fr = cv2.addWeighted(fr, 1.0 - a, fr_n, a, 0.0)

                if f < fi_b:
                    fr = cv2.convertScaleAbs(fr, alpha=f / float(fi_b))
                elif f > body_frames - fo_b:
                    fr = cv2.convertScaleAbs(fr, alpha=max(0.0, (body_frames - f) / float(fo_b)))
                proc.stdin.write(fr.tobytes())
        finally:
            if proc.stdin:
                proc.stdin.close()
        ret = proc.wait()

    if ret != 0:
        err_tail = ff_log.read_text(encoding="utf-8", errors="ignore")[-1500:]
        raise RuntimeError(f"FFmpeg chapter {chap_idx} failed:\n{err_tail}")

    shutil.rmtree(chap_dir, ignore_errors=True)
    gc.collect()
    dur = get_duration(final_chap)
    log(f"Chapter {chap_idx} done: {dur:.1f}s")
    return final_chap, dur, offset + n_scenes


# ================= YOUTUBE ЗАГРУЗКА =================
def upload_to_youtube(video_path: Path, thumb_path: Path, title: str, desc: str, tags: list) -> str:
    creds = Credentials(
        token=None, refresh_token=YT_REFRESH_TOKEN,
        token_uri="https://oauth2.googleapis.com/token",
        client_id=YT_CLIENT_ID, client_secret=YT_CLIENT_SECRET,
        scopes=["https://www.googleapis.com/auth/youtube.upload"]
    )
    creds.refresh(Request())
    yt = build("youtube", "v3", credentials=creds)

    body = {
        "snippet": {
            "title": title[:95], "description": desc[:4900], "tags": tags[:15],
            "categoryId": "27", "defaultLanguage": "en", "defaultAudioLanguage": "en"
        },
        "status": {"privacyStatus": PRIVACY_STATUS, "selfDeclaredMadeForKids": False}
    }
    media = MediaFileUpload(str(video_path), chunksize=10 * 1024 * 1024, resumable=True, mimetype="video/mp4")
    req = yt.videos().insert(part="snippet,status", body=body, media_body=media)
    resp = None
    while resp is None:
        status, resp = req.next_chunk()
        if status:
            log(f"YouTube upload: {int(status.progress() * 100)}%")

    vid_id = resp["id"]
    try:
        yt.thumbnails().set(videoId=vid_id, media_body=MediaFileUpload(str(thumb_path), mimetype="image/jpeg")).execute()
        log("Thumbnail OK")
    except Exception as e:
        log(f"Thumbnail warning: {e}")
    return vid_id


# ================= ГЛАВНЫЙ ПАЙПЛАЙН =================
def main():
    t0 = time.time()
    log(f"=== THE FROZEN LOGBOOK v2.3 | MODE={MODE} | PRIVACY={PRIVACY_STATUS} ===")
    if WORK_DIR.exists():
        shutil.rmtree(WORK_DIR)
    WORK_DIR.mkdir(parents=True)

    topics = json.loads(TOPICS_FILE.read_text(encoding="utf-8"))
    t_idx = next((i for i, t in enumerate(topics) if not t.get("done")), None)
    if t_idx is None:
        send_telegram("⚠️ В topics.json закончились темы! Добавь новые экспедиции.")
        sys.exit(0)
    topic = topics[t_idx]

    models = pick_gemini_models()
    bp = generate_blueprint(models, topic)
    chapters = bp["chapters"][:CHAPTERS_COUNT]
    c_l1 = bp.get("cover_line1", "FROZEN")
    c_l2 = bp.get("cover_line2", "NO ESCAPE")
    c_badge = bp.get("cover_badge", f"{topic['era']} • TRUE STORY")
    log(f"Title: {bp['yt_title']} | Cover: {c_l1} / {c_l2}")

    media = collect_media(topic, bp.get("extra_wiki_queries", []), WORK_DIR / "raw_img")
    g_dir = WORK_DIR / "graded_img"
    g_dir.mkdir(parents=True)

    g_exp, g_paint, g_loc = [], [], []
    for i, p in enumerate(media["expedition"]):
        out = g_dir / f"exp_{i:03d}.jpg"
        grade_styled(p, out, "expedition")
        g_exp.append(out)
    for i, p in enumerate(media["painting"]):
        out = g_dir / f"paint_{i:03d}.jpg"
        grade_styled(p, out, "painting")
        g_paint.append(out)
    for i, p in enumerate(media["location"]):
        out = g_dir / f"loc_{i:03d}.jpg"
        grade_styled(p, out, "location")
        g_loc.append(out)

    cycle = []
    e_i = p_i = l_i = 0
    order = ["e", "l", "e", "p"]
    step = 0
    while e_i < len(g_exp) or p_i < len(g_paint) or l_i < len(g_loc):
        slot = order[step % 4]
        step += 1
        if slot == "e" and e_i < len(g_exp):
            cycle.append(g_exp[e_i])
            e_i += 1
        elif slot == "l" and l_i < len(g_loc):
            cycle.append(g_loc[l_i])
            l_i += 1
        elif slot == "p" and p_i < len(g_paint):
            cycle.append(g_paint[p_i])
            p_i += 1
        else:
            if e_i < len(g_exp):
                cycle.append(g_exp[e_i])
                e_i += 1
            elif l_i < len(g_loc):
                cycle.append(g_loc[l_i])
                l_i += 1
            elif p_i < len(g_paint):
                cycle.append(g_paint[p_i])
                p_i += 1

    if not cycle:
        raise RuntimeError("No images available for rendering!")

    thumb = WORK_DIR / "thumbnail.jpg"
    make_thumbnail(media["cover"], c_l1, c_l2, c_badge, thumb)

    chap_mp4s, stamps, cur_t, total_scenes = [], [], 0.0, 0
    for i, ch in enumerate(chapters):
        num = i + 1
        log(f"Writing Chapter {num}: {ch['title']}...")
        time.sleep(2.5)
        paras = generate_chapter_paragraphs(models, topic, ch, num, len(chapters))
        mp4, dur, total_scenes = render_chapter(num, ch["title"], topic["era"], paras, cycle, total_scenes, WORK_DIR)
        stamps.append(f"{format_ts_yt(cur_t)} — {ch['title']}")
        cur_t += dur
        chap_mp4s.append(mp4)

    flist = WORK_DIR / "final_concat.txt"
    flist.write_text("\n".join(f"file '{p.name}'" for p in chap_mp4s) + "\n", encoding="utf-8")
    final_mp4 = WORK_DIR / "final_documentary.mp4"
    run_cmd(["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", flist.name, "-c", "copy", final_mp4.name], cwd=WORK_DIR)
    total_dur = get_duration(final_mp4)

    desc = (
        f"{bp['yt_description_intro']}\n\nCHAPTERS:\n" + "\n".join(stamps) +
        "\n\nSubscribe to The Frozen Logbook for daily polar & maritime history documentaries.\n"
        "#history #documentary #antarctica #arctic #maritimehistory #expedition"
    )
    vid_id = upload_to_youtube(final_mp4, thumb, bp["yt_title"], desc, bp["tags"])

    if MODE == "prod":
        topics[t_idx]["done"] = True
        TOPICS_FILE.write_text(json.dumps(topics, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    repeats = max(0, total_scenes - len(cycle))
    mins = (time.time() - t0) / 60.0
    send_telegram(
        f"✅ The Frozen Logbook v2.3 [{MODE.upper()}]\n"
        f"🎬 {bp['yt_title']}\n"
        f"🏷 Превью: {c_l1} / {c_l2} ({c_badge})\n"
        f"⏱ Длительность: {format_ts_yt(total_dur)} (сборка {mins:.1f} мин)\n"
        f"🔒 Статус: {PRIVACY_STATUS}\n"
        f"🖼 Уникальных кадров: {len(cycle)} (док. {len(g_exp)} + картины {len(g_paint)} + природа {len(g_loc)}), повторов: {repeats}\n"
        f"🔗 https://youtu.be/{vid_id}"
    )
    log("ALL DONE!")


if __name__ == "__main__":
    try:
        main()
    except Exception as err:
        send_telegram(f"❌ Ошибка завода v2.3 [{MODE}]: {err}")
        raise
