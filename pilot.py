import asyncio
import json
import os
import re
import subprocess
import sys
import textwrap
import traceback
from pathlib import Path

import edge_tts
import requests
from PIL import Image, ImageDraw, ImageEnhance, ImageFont, ImageOps

VOICE = "en-US-ChristopherNeural"
UA = {"User-Agent": "FrozenLogbookBot/1.0 (https://github.com/frozenlogbook26/frozen-logbook)"}
WORK = Path("work")
WORK.mkdir(exist_ok=True)


def send_tg(text: str):
    token = os.environ.get("TG_BOT_TOKEN", "").strip()
    chat_id = os.environ.get("TG_CHAT_ID", "").strip()
    if not token or not chat_id:
        return
    try:
        requests.post(
            f"https://api.telegram.org/bot{token}/sendMessage",
            data={"chat_id": chat_id, "text": text[:4000]},
            timeout=20,
        )
    except Exception as e:
        print("Telegram send error:", e)


def discover_gemini_models(api_key: str) -> list:
    candidates = []
    try:
        r = requests.get(
            "https://generativelanguage.googleapis.com/v1beta/models",
            params={"key": api_key},
            timeout=20,
        )
        if r.status_code == 200:
            skip = ("embedding", "imagen", "veo", "tts", "audio", "live", "aqa", "robotics", "computer", "image")
            scored = []
            for m in r.json().get("models", []):
                if "generateContent" not in m.get("supportedGenerationMethods", []):
                    continue
                name = m.get("name", "").replace("models/", "")
                low = name.lower()
                if "gemini" not in low or any(s in low for s in skip):
                    continue
                ver_match = re.search(r"gemini-(\d+(?:\.\d+)?)", low)
                ver = float(ver_match.group(1)) if ver_match else 0.0
                is_flash = 1 if "flash" in low else 0
                is_clean = 1 if not any(x in low for x in ("lite", "preview", "exp", "thinking", "8b")) else 0
                scored.append((is_flash, is_clean, ver, name))
            scored.sort(reverse=True)
            candidates = [x[3] for x in scored]
    except Exception as e:
        print("Model discovery error:", e)

    for fallback in ("gemini-3.8-flash", "gemini-2.5-flash"):
        if fallback not in candidates:
            candidates.append(fallback)
    return candidates[:6]


def generate_script() -> dict:
    api_key = os.environ["GEMINI_API_KEY"].strip()
    prompt = """
You are the writer for an atmospheric English historical documentary YouTube channel called "The Frozen Logbook".
Write a short 1.5-minute pilot episode about Ernest Shackleton's ship HMS Endurance becoming trapped in the pack ice of the Weddell Sea in 1915.

Return STRICT JSON with this exact schema:
{
  "title": "Compelling documentary YouTube title (max 75 chars, no clickbait caps)",
  "thumb_title": "Short 3-5 word dramatic title for thumbnail",
  "description": "Atmospheric 3-4 sentence YouTube description with relevant hashtags",
  "tags": ["shackleton", "endurance", "antarctica", "polar expedition", "maritime history", "documentary"],
  "scenes": [
    {
      "narration": "2 to 3 evocative documentary sentences (35-48 words). Plain spoken English only, no brackets, no markdown, no sound effects.",
      "image_query": "Specific Wikimedia Commons search query for a real 1915 archival photograph (e.g. 'Endurance ship Shackleton ice 1915')"
    }
  ]
}

Rules:
- Exactly 5 scenes.
- Total narration length: 200 to 240 words.
- Tone: calm, literary, immersive ship's logbook documentary.
- Image queries must target real historical photographs from the 1914-1917 Imperial Trans-Antarctic Expedition (Frank Hurley photos, Endurance, Shackleton, Weddell Sea ice, Elephant Island).
"""
    errors = []
    for model in discover_gemini_models(api_key):
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
        payload = {
            "contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {"responseMimeType": "application/json", "temperature": 0.7},
        }
        r = requests.post(url, params={"key": api_key}, json=payload, timeout=60)
        if r.status_code == 200:
            parts = r.json()["candidates"][0]["content"]["parts"]
            text_parts = [p["text"] for p in parts if "text" in p and not p.get("thought")]
            raw = (text_parts[-1] if text_parts else parts[0]["text"]).strip()
            raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw)
            s_idx, e_idx = raw.find("{"), raw.rfind("}")
            if s_idx != -1 and e_idx != -1:
                raw = raw[s_idx : e_idx + 1]
            print(f"Script generated with {model}")
            return json.loads(raw)
        errors.append(f"{model}: {r.status_code} {r.text[:140]}")
    raise RuntimeError("Gemini API failed:\n" + "\n".join(errors[:4]))


def fetch_archival_photo(query: str, used_urls: set, out_path: Path) -> bool:
    fallback_queries = [
        query,
        "Endurance Shackleton ice 1915",
        "Frank Hurley Endurance Antarctic",
        "Imperial Trans-Antarctic Expedition ship",
        "Ernest Shackleton Weddell Sea",
    ]
    bad_words = ("icon", "logo", "flag", "map_of", "signature", "stamp", "coat_of_arms", "diagram")
    for q in fallback_queries:
        try:
            r = requests.get(
                "https://commons.wikimedia.org/w/api.php",
                params={
                    "action": "query",
                    "generator": "search",
                    "gsrsearch": f"{q} filetype:bitmap",
                    "gsrnamespace": 6,
                    "gsrlimit": 15,
                    "prop": "imageinfo",
                    "iiprop": "url|size|mime",
                    "iiurlwidth": 1920,
                    "format": "json",
                },
                headers=UA,
                timeout=25,
            )
            pages = r.json().get("query", {}).get("pages", {}).values()
            candidates = []
            for p in pages:
                title = p.get("title", "").lower()
                if any(b in title for b in bad_words):
                    continue
                infos = p.get("imageinfo", [])
                if not infos:
                    continue
                info = infos[0]
                mime = info.get("mime", "")
                w, h = info.get("width", 0), info.get("height", 0)
                dl_url = info.get("thumburl") or info.get("url")
                if mime not in ("image/jpeg", "image/png") or not dl_url or dl_url in used_urls:
                    continue
                if w < 700 or h < 450 or (w / max(h, 1)) < 0.85:
                    continue
                score = (1 if w >= h else 0) * 10000 + min(w, 2500)
                candidates.append((score, dl_url))

            candidates.sort(reverse=True)
            for _, dl_url in candidates[:4]:
                try:
                    img_r = requests.get(dl_url, headers=UA, timeout=30)
                    if img_r.status_code != 200:
                        continue
                    tmp = out_path.with_suffix(".tmp")
                    tmp.write_bytes(img_r.content)
                    with Image.open(tmp) as im:
                        im = ImageOps.exif_transpose(im).convert("RGB")
                        im = ImageOps.fit(im, (2304, 1296), method=Image.Resampling.LANCZOS)
                        im.save(out_path, "JPEG", quality=92)
                    tmp.unlink(missing_ok=True)
                    used_urls.add(dl_url)
                    return True
                except Exception:
                    continue
        except Exception:
            continue

    im = Image.new("RGB", (2304, 1296), (18, 24, 32))
    im.save(out_path, "JPEG", quality=90)
    return False


async def tts_scene(text: str, mp3_path: Path):
    last_exc = None
    for attempt in range(3):
        try:
            try:
                comm = edge_tts.Communicate(text, voice=VOICE, rate="-6%", pitch="-2Hz", boundary="WordBoundary")
            except TypeError:
                comm = edge_tts.Communicate(text, voice=VOICE, rate="-6%", pitch="-2Hz")

            words = []
            with open(mp3_path, "wb") as f:
                async for chunk in comm.stream():
                    ctype = chunk.get("type")
                    if ctype == "audio":
                        f.write(chunk["data"])
                    elif ctype == "WordBoundary":
                        words.append((chunk["offset"] / 1e7, chunk["duration"] / 1e7, chunk["text"]))
            if mp3_path.exists() and mp3_path.stat().st_size > 1000:
                return words
        except Exception as e:
            last_exc = e
            await asyncio.sleep(2 * (attempt + 1))
    raise RuntimeError(f"Edge TTS failed: {last_exc}")


def probe_duration(path: Path) -> float:
    out = subprocess.check_output(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "default=nw=1:nk=1", str(path)],
        text=True,
    ).strip()
    return float(out)


def fmt_ass_time(sec: float) -> str:
    cs = int(round(max(0.0, sec) * 100))
    h, rem = divmod(cs, 360000)
    m, rem = divmod(rem, 6000)
    s, c = divmod(rem, 100)
    return f"{h}:{m:02d}:{s:02d}.{c:02d}"


def build_cues_for_scene(narration: str, words: list, offset: float, dur: float) -> list:
    cues = []
    if words:
        buf = []
        for start, wdur, wtext in words:
            buf.append((start, wdur, wtext))
            joined = " ".join(x[2] for x in buf)
            ends_punct = bool(re.search(r"[.,;:!?—-]$", wtext))
            if len(joined) >= 48 or len(buf) >= 8 or (ends_punct and len(buf) >= 4):
                c_start = offset + buf[0][0]
                c_end = offset + buf[-1][0] + max(buf[-1][1], 0.25)
                cues.append((c_start, c_end, joined))
                buf = []
        if buf:
            c_start = offset + buf[0][0]
            c_end = offset + buf[-1][0] + max(buf[-1][1], 0.25)
            cues.append((c_start, c_end, " ".join(x[2] for x in buf)))
    else:
        raw_words = narration.split()
        chunks = [" ".join(raw_words[i : i + 7]) for i in range(0, len(raw_words), 7)]
        total_chars = max(1, sum(len(c) for c in chunks))
        cur = offset
        for ch in chunks:
            part_dur = dur * (len(ch) / total_chars)
            cues.append((cur, cur + part_dur, ch))
            cur += part_dur
    return cues


def write_ass(cues: list, ass_path: Path):
    header = """[Script Info]
ScriptType: v4.00+
PlayResX: 1920
PlayResY: 1080
WrapStyle: 2

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: DocuSub,Liberation Serif,48,&H00D8EAF5,&H000000FF,&H30120E0B,&H8506080A,0,0,0,0,100,100,0.4,0,1,2.2,1.8,2,150,150,68,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    lines = [header]
    for i, (st, en, txt) in enumerate(cues):
        if i + 1 < len(cues) and en > cues[i + 1][0] - 0.04:
            en = max(st + 0.2, cues[i + 1][0] - 0.04)
        clean = txt.replace("{", "").replace("}", "").strip()
        wrapped = "\\N".join(textwrap.wrap(clean, width=46))
        lines.append(
            f"Dialogue: 0,{fmt_ass_time(st)},{fmt_ass_time(en)},DocuSub,,0,0,0,,{{\\fad(120,120)}}{wrapped}\n"
        )
    ass_path.write_text("".join(lines), encoding="utf-8")


def find_serif_font() -> str:
    for root in ("/usr/share/fonts/truetype/liberation", "/usr/share/fonts/truetype/liberation2", "/usr/share/fonts/truetype/dejavu"):
        p = Path(root)
        if p.exists():
            for name in ("LiberationSerif-Bold.ttf", "DejaVuSerif-Bold.ttf"):
                fp = p / name
                if fp.exists():
                    return str(fp)
    return ""


def make_thumbnail(bg_path: Path, thumb_title: str, out_path: Path):
    im = Image.open(bg_path).convert("RGB")
    im = ImageOps.fit(im, (1280, 720), method=Image.Resampling.LANCZOS)
    im = ImageEnhance.Color(im).enhance(0.55)
    im = ImageEnhance.Contrast(im).enhance(1.15)
    im = ImageEnhance.Brightness(im).enhance(0.75)

    overlay = Image.new("RGBA", (1280, 720), (0, 0, 0, 0))
    odraw = ImageDraw.Draw(overlay)
    for y in range(280, 720):
        alpha = int(215 * ((y - 280) / 440) ** 1.3)
        odraw.line([(0, y), (1280, y)], fill=(8, 12, 18, alpha))
    im = Image.alpha_composite(im.convert("RGBA"), overlay).convert("RGB")

    draw = ImageDraw.Draw(im)
    font_path = find_serif_font()
    title_font = ImageFont.truetype(font_path, 74) if font_path else ImageFont.load_default()
    badge_font = ImageFont.truetype(font_path, 28) if font_path else ImageFont.load_default()

    draw.text((64, 52), "THE FROZEN LOGBOOK  •  1915", font=badge_font, fill=(215, 200, 175))
    wrapped = textwrap.wrap(thumb_title.upper(), width=20)[:3]
    y = 720 - 85 - len(wrapped) * 84
    for line in wrapped:
        draw.text((66, y + 4), line, font=title_font, fill=(0, 0, 0))
        draw.text((64, y), line, font=title_font, fill=(245, 234, 216))
        y += 84

    im.save(out_path, "JPEG", quality=92)


def get_yt_token() -> str:
    r = requests.post(
        "https://oauth2.googleapis.com/token",
        data={
            "client_id": os.environ["YT_CLIENT_ID"].strip(),
            "client_secret": os.environ["YT_CLIENT_SECRET"].strip(),
            "refresh_token": os.environ["YT_REFRESH_TOKEN"].strip(),
            "grant_type": "refresh_token",
        },
        timeout=30,
    )
    if r.status_code != 200:
        raise RuntimeError(f"YouTube OAuth failed ({r.status_code}): {r.text[:250]}")
    return r.json()["access_token"]


def upload_youtube(video_path: Path, thumb_path: Path, script: dict):
    token = get_yt_token()
    meta = {
        "snippet": {
            "title": script["title"][:100],
            "description": script["description"][:4900],
            "tags": script.get("tags", [])[:15],
            "categoryId": "27",
            "defaultLanguage": "en",
            "defaultAudioLanguage": "en",
        },
        "status": {
            "privacyStatus": "unlisted",
            "selfDeclaredMadeForKids": False,
        },
    }
    size = video_path.stat().st_size
    init_r = requests.post(
        "https://www.googleapis.com/upload/youtube/v3/videos?uploadType=resumable&part=snippet,status",
        headers={
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/json; charset=UTF-8",
            "X-Upload-Content-Length": str(size),
            "X-Upload-Content-Type": "video/mp4",
        },
        json=meta,
        timeout=30,
    )
    if init_r.status_code not in (200, 201):
        raise RuntimeError(f"YouTube init failed ({init_r.status_code}): {init_r.text[:300]}")
    upload_url = init_r.headers["Location"]

    with open(video_path, "rb") as vf:
        up_r = requests.put(
            upload_url,
            headers={"Content-Type": "video/mp4", "Content-Length": str(size)},
            data=vf,
            timeout=300,
        )
    if up_r.status_code not in (200, 201):
        raise RuntimeError(f"YouTube upload failed ({up_r.status_code}): {up_r.text[:300]}")

    data = up_r.json()
    vid = data["id"]
    privacy = data.get("status", {}).get("privacyStatus", "unknown")

    thumb_status = "OK"
    try:
        with open(thumb_path, "rb") as tf:
            tr = requests.post(
                f"https://www.googleapis.com/upload/youtube/v3/thumbnails/set?videoId={vid}",
                headers={"Authorization": f"Bearer {token}", "Content-Type": "image/jpeg"},
                data=tf,
                timeout=30,
            )
        if tr.status_code not in (200, 201):
            thumb_status = f"пропущена ({tr.status_code} — нужна верификация номера на канале)"
    except Exception as e:
        thumb_status = f"ошибка: {e}"

    return vid, privacy, thumb_status


def main():
    print("1/6 Generating documentary script...")
    script = generate_script()
    scenes = script["scenes"]
    print(f"Title: {script['title']} ({len(scenes)} scenes)")

    used_urls = set()
    all_cues = []
    clip_list = []
    wav_list = []
    offset = 0.0
    photos_found = 0

    for idx, sc in enumerate(scenes):
        print(f"Processing scene {idx + 1}/{len(scenes)}...")
        img_path = WORK / f"img_{idx}.jpg"
        mp3_path = WORK / f"voice_{idx}.mp3"
        wav_path = WORK / f"voice_{idx}.wav"
        clip_path = WORK / f"clip_{idx}.mp4"

        if fetch_archival_photo(sc["image_query"], used_urls, img_path):
            photos_found += 1

        words = asyncio.run(tts_scene(sc["narration"], mp3_path))
        speech_dur = probe_duration(mp3_path)
        pause = 0.75
        clip_dur = speech_dur + pause

        subprocess.run(
            [
                "ffmpeg", "-y", "-i", str(mp3_path),
                "-af", f"apad=pad_dur={pause}",
                "-t", f"{clip_dur:.3f}",
                "-ar", "44100", "-ac", "2", str(wav_path),
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        wav_list.append(f"file '{wav_path.resolve()}'\n")

        all_cues.extend(build_cues_for_scene(sc["narration"], words, offset, speech_dur))
        offset += clip_dur

        frames = max(24, int(round(clip_dur * 24)))
        if idx % 2 == 0:
            z_expr = f"1+0.10*on/{frames}"
        else:
            z_expr = f"1.10-0.10*on/{frames}"
        fade_out = max(0.0, clip_dur - 0.6)
        vf = (
            f"zoompan=z='{z_expr}':d={frames}:x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':s=1920x1080:fps=24,"
            f"eq=contrast=1.06:saturation=0.55,vignette=PI/4.5,"
            f"fade=t=in:st=0:d=0.6,fade=t=out:st={fade_out:.3f}:d=0.6,format=yuv420p"
        )
        subprocess.run(
            [
                "ffmpeg", "-y", "-i", str(img_path),
                "-vf", vf, "-t", f"{clip_dur:.3f}",
                "-c:v", "libx264", "-preset", "veryfast", "-crf", "21", str(clip_path),
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        clip_list.append(f"file '{clip_path.resolve()}'\n")

    print("4/6 Building subtitles & mixing final video...")
    ass_path = Path("subtitles.ass")
    write_ass(all_cues, ass_path)

    clips_txt = WORK / "clips.txt"
    wavs_txt = WORK / "wavs.txt"
    clips_txt.write_text("".join(clip_list), encoding="utf-8")
    wavs_txt.write_text("".join(wav_list), encoding="utf-8")

    voice_all = WORK / "voice_all.wav"
    subprocess.run(
        ["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", str(wavs_txt), "-c", "copy", str(voice_all)],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )

    total_dur = offset
    out_mp4 = WORK / "pilot_final.mp4"
    amb_fade_out = max(0.0, total_dur - 2.0)
    filter_complex = (
        f"[0:v]ass=subtitles.ass,format=yuv420p[v];"
        f"[1:a]volume=1.05[vo];"
        f"[2:a]afade=t=in:st=0:d=2,afade=t=out:st={amb_fade_out:.2f}:d=2[amb];"
        f"[vo][amb]amix=inputs=2:duration=first:dropout_transition=2:normalize=0[a]"
    )
    subprocess.run(
        [
            "ffmpeg", "-y",
            "-f", "concat", "-safe", "0", "-i", str(clips_txt),
            "-i", str(voice_all),
            "-f", "lavfi", "-t", f"{total_dur:.2f}",
            "-i", "anoisesrc=color=brown:sample_rate=44100,lowpass=f=280,highpass=f=45,tremolo=f=0.14:d=0.45,volume=0.065",
            "-filter_complex", filter_complex,
            "-map", "[v]", "-map", "[a]",
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "20",
            "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart",
            str(out_mp4),
        ],
        check=True,
    )

    print("5/6 Creating thumbnail...")
    thumb_path = WORK / "thumb.jpg"
    make_thumbnail(WORK / "img_0.jpg", script.get("thumb_title", script["title"]), thumb_path)

    print("6/6 Uploading to YouTube...")
    vid, privacy, thumb_status = upload_youtube(out_mp4, thumb_path, script)

    report = (
        f"🚢 Пилот The Frozen Logbook готов!\n\n"
        f"🎬 {script['title']}\n"
        f"⏱ Длина: {int(total_dur // 60)}м {int(total_dur % 60)}с\n"
        f"🖼 Архивных фото найдено: {photos_found}/{len(scenes)}\n"
        f"🔒 Доступ на YouTube: {privacy}\n"
        f"🖼 Обложка: {thumb_status}\n\n"
        f"🔗 https://youtu.be/{vid}"
    )
    print(report)
    send_tg(report)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        err_msg = f"❌ Пилот упал:\n{exc}\n\n{traceback.format_exc()[-600:]}"
        print(err_msg)
        send_tg(err_msg)
        sys.exit(1)
