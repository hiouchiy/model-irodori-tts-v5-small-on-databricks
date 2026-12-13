"""Build the emotion demo video (MP4) from the emotion samples (standard library + ffmpeg + headless Chromium).

    python3 guide/exp/make_video.py --chrome <chrome-headless-shell> [--ffmpeg ffmpeg]

Title cards are HTML rendered to PNG by headless Chromium (the local ffmpeg has no drawtext); each segment is the
card plus the audio waveform. Writes guide/samples/emotions/video/{irodori_v5_emotions.mp4, chapters.txt}.
"""
from __future__ import annotations

import argparse
import html
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "samples" / "emotions"
OUT = ROOT / "video"
W, H, FPS = 1920, 1080, 30
REF_F0 = 118
MIN_CHAPTER = 10.3  # YouTube chapters must be >= 10 s

# (chapter title, heading, sub heading, wav stem, text shown, note)
SEGMENTS = [
    ("参照音声（元の声）", "参照音声", "これ 1 本だけを手本にします（音声合成で作った声）", "ref_copy",
     "お客様への見積もり資料がインターネットに公開されていた情報漏洩だ", "落ち着いた低めの声 ／ 声の高さ 118 Hz"),
    ("① 普通", "① 普通", "cfg_scale_speaker = 5（既定）", "emo_01_normal__spk5__c0", None, None),
    ("② 笑い", "② 笑い", "cfg_scale_speaker = 5（既定）", "emo_02_laughing__spk5__c1", None, None),
    ("③ 喜び", "③ 喜び", "cfg_scale_speaker = 5（既定）", "emo_03_joy__spk5__c1", None, None),
    ("④ 怒鳴り", "④ 怒鳴り", "cfg_scale_speaker = 3（参照音声に寄せる力を弱める）", "emo_04_shouting__spk3__c0", None, None),
    ("⑤ 低く怒る", "⑤ 低く怒る", "cfg_scale_speaker = 5（既定）", "emo_05_angry_low__spk5__c2", None, None),
    ("⑥ 悲しみ", "⑥ 悲しみ", "cfg_scale_speaker = 5（既定）", "emo_06_sad__spk5__c2", None, None),
    ("⑦ くつろぎ", "⑦ くつろぎ", "cfg_scale_speaker = 5（既定）", "emo_07_relaxed__spk5__c3", None, None),
    ("比較: 怒鳴りを既定値で", "比較　怒鳴り（既定値）", "cfg_scale_speaker = 5 ── ④ より参照音声の落ち着きが残る",
     "emo_04_shouting__spk5__c0", None, None),
    ("比較: Style caption を足すと弱くなる", "比較　怒鳴り＋Style caption", "Style caption「激しく怒鳴る。大きな声で、力強く、早口に詰め寄る。」を追加",
     "emo_04_shouting__spk3_style__c0", None, "タグだけの ④ より弱く出た"),
]

TEXTS = {
    "01_normal": "[calm, matter-of-fact]本日のセキュリティ点検の結果をお伝えします。大きな問題は見つかりませんでした。",
    "02_laughing": "[laughing]あははは![laughing through speech]いやあ、まさかそんな理由だったとはね。[soft breathy chuckle][amused, smiling tone]……はあ、笑った。",
    "03_joy": "[cheerful, energetic]やった!監査、一発で通ったぞ![breathy chuckle]みんな、本当によくやってくれた。",
    "04_shouting": "[furious, shouting]<forceful>ふざけるな!</forceful>[sharp inhale]<forceful>誰の権限でこのエージェントを本番につないだんだ!</forceful>",
    "05_angry_low": "[low, menacing]……もう一度だけ聞く。[pause]誰の権限で、動かしたんだ。",
    "06_sad": "[tearful, trembling]すまない……[shaky inhale]私が、もっと早く気づいていれば……",
    "07_relaxed": "[relaxed, conversational]まあ、今日くらいはのんびりしようか。[soft breathy chuckle]たまにはね。",
}

CSS = """
*{margin:0;padding:0;box-sizing:border-box}
body{width:1920px;height:1080px;background:#10141c;color:#e8ecf3;font-family:'Hiragino Sans','Hiragino Kaku Gothic ProN',sans-serif;
     position:relative;overflow:hidden}
.top{position:absolute;top:44px;left:90px;right:90px;display:flex;justify-content:space-between;font-size:30px;color:#8f9bb0}
.ai{border:2px solid #f0b429;color:#f0b429;border-radius:8px;padding:4px 16px;font-size:28px}
.main{position:absolute;top:150px;left:90px;right:90px}
h1{font-size:104px;font-weight:800;letter-spacing:2px}
h2{font-size:40px;font-weight:500;color:#7fc8ff;margin-top:18px}
.text{margin-top:48px;font-size:40px;line-height:1.6;background:#1b2230;border-left:8px solid #7fc8ff;padding:26px 34px;
      border-radius:8px}
.tag{color:#f0b429;font-family:Menlo,monospace;font-size:34px}
.note{margin-top:34px;font-size:38px;color:#c5cede}
.center{position:absolute;inset:0;display:flex;flex-direction:column;justify-content:center;align-items:center;text-align:center}
.big{font-size:84px;font-weight:800;line-height:1.35}
.sub{font-size:44px;color:#7fc8ff;margin-top:36px;line-height:1.5}
.small{font-size:32px;color:#8f9bb0;margin-top:56px;line-height:1.7}
"""

HEADER = ('<div class="top"><span>Irodori-TTS v5 × Databricks AI Runtime（サーバーレス GPU）</span>'
          '<span class="ai">AI で生成した音声です</span></div>')


def colorize(text: str) -> str:
    out, i = [], 0
    import re
    for m in re.finditer(r"\[[^\]]*\]|</?[a-z]+>", text):
        out.append(html.escape(text[i:m.start()]))
        out.append(f'<span class="tag">{html.escape(m.group())}</span>')
        i = m.end()
    out.append(html.escape(text[i:]))
    return "".join(out)


def page(body: str) -> str:
    return f"<!doctype html><html><head><meta charset='utf-8'><style>{CSS}</style></head><body>{body}</body></html>"


def render(chrome: str, html_text: str, png: Path):
    src = png.with_suffix(".html")
    src.write_text(html_text, encoding="utf-8")
    subprocess.run([chrome, "--headless", "--disable-gpu", "--hide-scrollbars", f"--window-size={W},{H}",
                    f"--screenshot={png}", src.as_uri()], check=True, capture_output=True)


def feats():
    d = {}
    for line in open(ROOT / "results.jsonl", encoding="utf-8"):
        r = json.loads(line)
        d[Path(r["path"]).stem] = (r.get("feat") or {}, r.get("sim_to_val"))
    return d


def ff(ffmpeg, *args):
    subprocess.run([ffmpeg, "-hide_banner", "-loglevel", "error", "-y", *args], check=True)


def duration(ffmpeg, wav: Path) -> float:
    out = subprocess.run([ffmpeg.replace("ffmpeg", "ffprobe"), "-v", "error", "-show_entries", "format=duration",
                          "-of", "default=nw=1:nk=1", str(wav)], check=True, capture_output=True, text=True)
    return float(out.stdout)


def still(ffmpeg, png: Path, sec: float, out: Path):
    ff(ffmpeg, "-loop", "1", "-framerate", str(FPS), "-i", str(png), "-f", "lavfi", "-i",
       "anullsrc=r=48000:cl=stereo", "-t", f"{sec:.3f}", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-r", str(FPS),
       "-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-ac", "2", str(out))


def segment(ffmpeg, png: Path, wav: Path, lead: float, tail: float, out: Path):
    total = lead + duration(ffmpeg, wav) + tail
    ms = int(lead * 1000)
    fc = (f"[1:a]aresample=48000,aformat=channel_layouts=stereo,adelay={ms}|{ms},apad,atrim=0:{total:.3f},"
          f"asplit[a][w];[w]showwaves=s={W - 180}x220:mode=cline:scale=cbrt:draw=full:rate={FPS}:colors=0x7fc8ff[wv];"
          f"[0:v][wv]overlay=90:{H - 300}:shortest=1,format=yuv420p[v]")
    ff(ffmpeg, "-loop", "1", "-framerate", str(FPS), "-i", str(png), "-i", str(wav), "-filter_complex", fc,
       "-map", "[v]", "-map", "[a]", "-t", f"{total:.3f}", "-c:v", "libx264", "-r", str(FPS), "-c:a", "aac",
       "-b:a", "192k", "-ar", "48000", "-ac", "2", str(out))
    return total


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--chrome", required=True)
    ap.add_argument("--ffmpeg", default="ffmpeg")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    work = OUT / "work"
    work.mkdir(exist_ok=True)
    fe = feats()
    parts, chapters, t = [], [], 0.0

    intro = page(HEADER + '<div class="center"><div class="big">参照音声 1 本で<br>7 つの感情を演じ分ける</div>'
                 '<div class="sub">Irodori-TTS v5-Small ／ 本文に英語のタグを書くだけ</div>'
                 '<div class="small">声はすべて音声合成で作ったものです（実在の人物の声ではありません）<br>'
                 '生成: Databricks AI Runtime（NVIDIA A10G x1）</div></div>')
    render(a.chrome, intro, work / "00_intro.png")
    still(a.ffmpeg, work / "00_intro.png", 5.0, work / "00_intro.mp4")
    parts.append(work / "00_intro.mp4")
    chapters.append((t, "オープニング"))
    t += 5.0

    for i, (chap, head, sub, stem, text, note) in enumerate(SEGMENTS, 1):
        wav = ROOT / "wav" / f"{stem}.wav"
        if text is None:
            key = stem.split("__")[0].replace("emo_", "")
            text = TEXTS[key]
        f, sim = fe.get(stem, ({}, None))
        if note is None or stem.startswith("emo_"):
            bits = []
            if f.get("f0_med_hz"):
                bits.append(f"声の高さ {REF_F0} Hz → {f['f0_med_hz']:.0f} Hz")
            if sim:
                bits.append(f"参照音声との声の似かた {sim:.2f}")
            note = " ／ ".join(bits) + (f"　── {note}" if note else "")
        body = (HEADER + f'<div class="main"><h1>{html.escape(head)}</h1><h2>{html.escape(sub)}</h2>'
                f'<div class="text">{colorize(text)}</div><div class="note">{html.escape(note)}</div></div>')
        png = work / f"{i:02d}.png"
        render(a.chrome, page(body), png)
        dur = duration(a.ffmpeg, wav)
        lead = 2.0
        tail = max(2.5, MIN_CHAPTER - lead - dur)
        total = segment(a.ffmpeg, png, wav, lead, tail, work / f"{i:02d}.mp4")
        parts.append(work / f"{i:02d}.mp4")
        chapters.append((t, chap))
        t += total

    outro = page(HEADER + '<div class="center"><div class="big">まとめ</div>'
                 '<div class="sub">落ち着いた参照音声 1 本からでも、タグだけで感情を変えられる<br>'
                 '激しい感情は cfg_scale_speaker を 3 に ／ Style caption は足さない</div>'
                 '<div class="small">解説記事: Zenn「日本語TTS Irodori-TTS v5をDatabricksのサーバーレスGPUで動かしてみた」<br>'
                 'リンクは概要欄にあります</div></div>')
    render(a.chrome, outro, work / "99_outro.png")
    still(a.ffmpeg, work / "99_outro.png", 7.0, work / "99_outro.mp4")
    parts.append(work / "99_outro.mp4")
    chapters.append((t, "まとめ"))
    t += 7.0

    lst = work / "list.txt"
    lst.write_text("".join(f"file '{p}'\n" for p in parts))
    mp4 = OUT / "irodori_v5_emotions.mp4"
    ff(a.ffmpeg, "-f", "concat", "-safe", "0", "-i", str(lst), "-c", "copy", "-movflags", "+faststart", str(mp4))
    (OUT / "chapters.txt").write_text(
        "".join(f"{int(s // 60)}:{int(s % 60):02d} {c}\n" for s, c in chapters), encoding="utf-8")
    print(mp4, f"{t:.1f}s")
    print((OUT / "chapters.txt").read_text())


if __name__ == "__main__":
    main()
