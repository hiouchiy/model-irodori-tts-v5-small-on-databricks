"""Irodori-TTS v5 text preprocessor: rewrite text into a form the model reads correctly (standard library only).

Irodori-TTS reads the text as written: it has no reading dictionary and no number/date expansion (upstream only
applies NFKC and a few symbol replacements; it even turns 〜 into ー). The rules below rewrite the cases that were
misread in our measurements (guide/IRODORI_V5_GUIDE.md, section 3) and leave everything else untouched.
Tags ([...] and the seven scoped tags) are protected and never changed.

    from irodori_text_prep import prepare
    text, notes = prepare("締め切りは2026/12/12、費用は¥1,980です。", reading_dict={"Databricks": "データブリックス"})

`notes` lists every rewrite (and every thing it could not decide, such as URLs), so a person can review them.
"""
from __future__ import annotations

import re
import unicodedata

# ----------------------------------------------------------------------------------------------- dictionaries

# Words that were misread as written in our tests, with the rewrite that was read correctly.
# Extend with your own domain words (product names, people, places, jargon) via reading_dict=.
DEFAULT_READINGS = {
    # Latin product names misread as written
    "Databricks": "データブリックス",
    "Irodori-TTS": "イロドリ・ティーティーエス",
    "Irodori": "イロドリ",
    "ChatGPT": "チャット・ジー・ピー・ティー",
    "GPT-4o": "ジー・ピー・ティー・フォー・オー",
    # kanji misread as written (confirmed by Whisper scoring against spelled-out controls)
    "嚥下": "えんげ",
    "出納": "すいとう",
    "凡例": "はんれい",
    "放出駅": "はなてん駅",
    "東海林": "しょうじ",
    "等々力": "とどろき",
    "ドアが開く": "ドアがあく",
}

# Readings of counters whose sound changes (used only with counters_to_kana=True; the model read them correctly).
_COUNTER_READINGS = {
    "本": {1: "いっぽん", 2: "にほん", 3: "さんぼん", 4: "よんほん", 5: "ごほん", 6: "ろっぽん", 7: "ななほん",
          8: "はっぽん", 9: "きゅうほん", 10: "じゅっぽん"},
    "匹": {1: "いっぴき", 2: "にひき", 3: "さんびき", 4: "よんひき", 5: "ごひき", 6: "ろっぴき", 7: "ななひき",
          8: "はっぴき", 9: "きゅうひき", 10: "じゅっぴき"},
    "杯": {1: "いっぱい", 2: "にはい", 3: "さんばい", 4: "よんはい", 5: "ごはい", 6: "ろっぱい", 7: "ななはい",
          8: "はっぱい", 9: "きゅうはい", 10: "じゅっぱい"},
    "分": {1: "いっぷん", 2: "にふん", 3: "さんぷん", 4: "よんぷん", 5: "ごふん", 6: "ろっぷん", 7: "ななふん",
          8: "はっぷん", 9: "きゅうふん", 10: "じゅっぷん"},
    "泊": {1: "いっぱく", 2: "にはく", 3: "さんぱく", 4: "よんはく", 5: "ごはく", 6: "ろっぱく", 7: "ななはく",
          8: "はっぱく", 9: "きゅうはく", 10: "じゅっぱく"},
    "時": {4: "よじ", 7: "しちじ", 9: "くじ"},
    "人": {1: "ひとり", 2: "ふたり"},
}

_UNITS = [  # (pattern after a number, reading); longest first
    (r"km2(?!\d)|km²|㎢", "平方キロメートル"), (r"㎡|m²|m\^2|m2(?!\d)|平米", "平方メートル"),
    (r"㎥|m³|m3(?!\d)", "立方メートル"),
    (r"km/h", "キロメートル毎時"), (r"km", "キロメートル"), (r"cm", "センチメートル"), (r"mm", "ミリメートル"),
    (r"kg", "キログラム"), (r"mg", "ミリグラム"), (r"ms", "ミリ秒"), (r"μs|us", "マイクロ秒"),
    (r"TB", "テラバイト"), (r"GB", "ギガバイト"), (r"MB", "メガバイト"), (r"KB|kB", "キロバイト"),
    (r"GHz", "ギガヘルツ"), (r"MHz", "メガヘルツ"), (r"kHz", "キロヘルツ"), (r"Hz", "ヘルツ"),
    (r"kWh", "キロワット時"), (r"kW", "キロワット"), (r"mL|ml", "ミリリットル"), (r"L(?![A-Za-z])", "リットル"),
    (r"℃|°C", "度"), (r"%|％", "パーセント"), (r"m(?![A-Za-z])", "メートル"), (r"g(?![A-Za-z])", "グラム"),
]

_LETTERS = {c: r for c, r in zip("ABCDEFGHIJKLMNOPQRSTUVWXYZ",
                                 ["エー", "ビー", "シー", "ディー", "イー", "エフ", "ジー", "エイチ", "アイ", "ジェー",
                                  "ケー", "エル", "エム", "エヌ", "オー", "ピー", "キュー", "アール", "エス", "ティー",
                                  "ユー", "ブイ", "ダブリュー", "エックス", "ワイ", "ゼット"])}
_DIGIT_EN = {"0": "ゼロ", "1": "ワン", "2": "ツー", "3": "スリー", "4": "フォー", "5": "ファイブ", "6": "シックス",
             "7": "セブン", "8": "エイト", "9": "ナイン"}

_TAG = re.compile(r"\[[^\[\]]*\]|</?(?:soft|whisper|slow|fast|forceful|emphasis|stress)>")
_EMOJI = re.compile("[\U0001F000-\U0001FAFF☀-➿️‍]")


def _protect(text):
    tags = []

    def keep(m):
        tags.append(m.group())
        return f"{len(tags) - 1}"
    return _TAG.sub(keep, text), tags


def _restore(text, tags):
    return re.sub(r"(\d+)", lambda m: tags[int(m.group(1))], text)


def _man(n: int) -> str:
    """12345678 -> 1234万5678 (digits kept; the model reads 万/億 forms correctly, comma groups it does not)."""
    if n < 10000:
        return str(n)
    parts, units = [], ["", "万", "億", "兆"]
    i = 0
    while n and i < len(units):
        n, r = divmod(n, 10000)
        if r:
            parts.append(f"{r}{units[i]}")
        i += 1
    return "".join(reversed(parts))


def spell_letters(word: str) -> str:
    """API -> エーピーアイ (letter by letter, digits in English)."""
    return "".join(_LETTERS.get(c.upper(), _DIGIT_EN.get(c, c)) for c in word)


def prepare(text: str, reading_dict: dict | None = None, url_mode: str = "omit", url_phrase: str = "リンク先",
            spell_acronyms: bool = False, counters_to_kana: bool = False):
    """Return (rewritten text, notes). url_mode: omit (replace by url_phrase) | spell | keep.
    counters_to_kana: write 1-10 + 本/匹/杯/分/泊/時/人 in kana. Off by default: the model read these correctly as
    written in our tests (6本 ろっぽん, 1匹 いっぴき, 4時 よじ); turn it on only if you hear a wrong reading."""
    notes = []
    t, tags = _protect(unicodedata.normalize("NFKC", text))

    def sub(pattern, repl, label, flags=0):
        nonlocal t
        new = re.sub(pattern, repl, t, flags=flags)
        if new != t:
            notes.append(label)
            t = new

    # 1. URLs and e-mail addresses
    if url_mode != "keep":
        def url(m):
            if url_mode == "spell":
                host = re.sub(r"^https?://", "", m.group()).split("/")[0]
                return "、".join(spell_letters(p) if len(p) <= 3 else p for p in host.split(".")).replace("、", "、ドット、")
            return url_phrase
        sub(r"https?://[^\s、。]+|www\.[^\s、。]+", url, f"URL→{url_mode}")

    def mail(m):
        local, dom = m.group(1), m.group(2)
        return f"{local}、アットマーク、" + "、ドット、".join(dom.split("."))
    sub(r"([A-Za-z0-9._+-]+)@([A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+)", mail, "メール→読み上げ形")

    # 2. user / default reading dictionary (longest key first)
    rd = dict(DEFAULT_READINGS)
    rd.update(reading_dict or {})
    for k in sorted(rd, key=len, reverse=True):
        if k in t:
            t = t.replace(k, rd[k])
            notes.append(f"辞書: {k}→{rd[k]}")

    # 3. company marks, symbols
    sub(r"[\(（]株[\)）]|㈱", "株式会社", "(株)→株式会社")
    sub(r"[\(（]有[\)）]|㈲", "有限会社", "(有)→有限会社")
    sub(r"※\s*", "", "※を削除")
    sub(_EMOJI, "", "絵文字を削除")
    sub(r"[♪♫☆★◆◇■□▲△]", "", "装飾記号を削除")
    sub(r"\s*[→⇒]\s*", "から", "→→から")

    # 4. dates and times (before numbers lose their slashes)
    sub(r"(\d{4})[/\-.](\d{1,2})[/\-.](\d{1,2})", lambda m: f"{int(m[1])}年{int(m[2])}月{int(m[3])}日", "日付Y/M/D→年月日")
    sub(r"(?<![\d/])(\d{1,2})/(\d{1,2})(?![\d/])(?=\s*(?:[(（]|に|の|ま|か|は|を|、|。|$))",
        lambda m: f"{int(m[1])}月{int(m[2])}日", "日付M/D→月日")
    sub(r"(?<!\d)(\d{1,2}):(\d{2})(?!\d)", lambda m: f"{int(m[1])}時" + (f"{int(m[2])}分" if int(m[2]) else ""),
        "時刻H:MM→時分")

    # 5. money and grouped numbers
    sub(r"[¥￥]\s?([\d,]+)", lambda m: m[1] + "円", "¥→円")
    sub(r"\$\s?([\d,.]+)", lambda m: m[1] + "ドル", "$→ドル")
    sub(r"€\s?([\d,.]+)", lambda m: m[1] + "ユーロ", "€→ユーロ")
    sub(r"(?<![\d.])(\d{1,3}(?:,\d{3})+)(?![\d])", lambda m: _man(int(m[1].replace(",", ""))), "桁区切り→万億")
    sub(r"(?<![\d.,])(\d{5,})(?![\d.])", lambda m: _man(int(m[1])) if not re.match(r"0", m[1]) else m[1],
        "大きな数→万億")

    # 6. ranges A〜B: upstream turns 〜 into ー, which was misread ("3〜5日" -> "3から1日")
    unit = r"(時間|週間|か月|ヶ月|カ月|日|人|個|回|件|分|秒|年|円|ドル|度|歳|倍|割|台|社|名|本|枚|%|パーセント)?"
    sub(rf"(\d+(?:\.\d+)?)\s*[〜～~]\s*(\d+(?:\.\d+)?){unit}",
        lambda m: f"{m[1]}{m[3] or ''}から{m[2]}{m[3] or ''}", "範囲〜→から")
    sub(r"\s*[〜～]\s*", "から", "〜→から")

    # 7. units after numbers (m², ms ... were garbled), negative numbers
    for pat, rep in _UNITS:
        sub(rf"(\d)\s?(?:{pat})", lambda m, rep=rep: m[1] + rep, f"単位→{rep}")
    sub(r"(?<![A-Za-z0-9])-(\d)", r"マイナス\1", "-→マイナス")
    # (fractions like 1/3 were read correctly as written: left alone)

    # 8. counters whose sound changes (only 1-10), opt-in
    kanji_num = {"一": 1, "二": 2, "三": 3, "四": 4, "五": 5, "六": 6, "七": 7, "八": 8, "九": 9, "十": 10}
    for counter, table in (_COUNTER_READINGS.items() if counters_to_kana else []):
        def rep(m, table=table):
            n = int(m[1]) if m[1].isdigit() else kanji_num[m[1]]
            return table.get(n, m.group())
        guard = {"分": r"(?!の)", "人": r"(?!前|分|称)", "時": r"(?!間|代)"}.get(counter, "")
        sub(rf"(?<![\d一二三四五六七八九十百千万])(10|[1-9]|[一二三四五六七八九十]){counter}{guard}", rep,
            f"助数詞{counter}→かな")

    # 9. Latin: hyphen inside names is read "ハイフン"; lowercase acronyms are misread (api -> エーピー)
    sub(r"(?<=[A-Za-z]{3})-(?=[A-Z]{2,}(?![a-z]))", "・", "英字の-→・")
    if spell_acronyms:
        sub(r"\b([A-Z]{2,5})\b", lambda m: spell_letters(m[1]), "略語→カナ")
    sub(r"\b(api|aws|gpu|cpu|sql|pdf|url|kpi|llm|ai)\b", lambda m: m[1].upper(), "小文字の略語→大文字")

    # 10. parenthesized readings 漢字（かな）: keep the reading only (the pair is sometimes read twice)
    sub(r"[一-龥々]+[（(]([ぁ-ゖァ-ヺー]+)[）)]", r"\1", "ルビ括弧→かな")
    sub(r"[《》]", "", "《》を削除")
    # other parentheses: read as an aside
    sub(r"[（(]([^()（）]{1,30})[）)]", r"、\1", "括弧→読点")
    sub(r"、{2,}", "、", "読点の重複を整理")
    sub(r"、([。!?])", r"\1", "読点+句点を整理")
    return _restore(t, tags), notes


if __name__ == "__main__":
    import sys
    for line in sys.stdin:
        out, ns = prepare(line.rstrip("\n"))
        print(out)
        if ns:
            print("  #", " / ".join(ns), file=sys.stderr)
