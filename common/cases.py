"""Smoke cases and the fixed benchmark set (standard library only, shared by AI Runtime and Serving checks)."""

VOICE_F = "落ち着いた響きの、澄んだ声の大人の女性。"
STYLE_NARR = "落ち着いたナレーション。一定のペースで、明瞭に話す。"

# name, params (SamplingRequest fields; "<from:NAME>" means: use the audio of an earlier case), reference text for CER
SMOKE = [
    ("voice_design_ja",
     {"text": "[calm, measured narration]本日は、新しいデータ基盤の導入について説明します。",
      "voice_caption": VOICE_F, "style_caption": STYLE_NARR, "seed": 1234},
     "本日は、新しいデータ基盤の導入について説明します。"),
    ("style_and_tags",
     {"text": "[cheerful, animated]おはようございます！[soft breathy giggle]今日は<emphasis>とても</emphasis>いい天気ですね。",
      "voice_caption": "明るく元気な若い女性の声。", "style_caption": "明るく弾んだ話し方。テンポはやや速め。",
      "seed": 1234},
     "おはようございます今日はとてもいい天気ですね"),
    ("english_caption",
     {"text": "[calm, matter-of-fact]手続きは以上です。何かあれば、いつでも聞いてください。",
      "voice_caption": "A deep, warm voice of a middle-aged man.",
      "style_caption": "Calm and polite, at a steady pace.", "seed": 1234},
     "手続きは以上です何かあればいつでも聞いてください"),
    ("voice_clone",
     {"text": "参照音声と同じ声で、別の文章を読み上げます。", "ref_wav": "<from:voice_design_ja>",
      "style_caption": STYLE_NARR, "seed": 1234},
     "参照音声と同じ声で別の文章を読み上げます"),
    ("continuation",
     {"text": "まずは、現在の課題から見ていきましょう。", "continuation_wav": "<from:voice_design_ja>",
      "original_text": "[calm, measured narration]本日は、新しいデータ基盤の導入について説明します。", "seed": 1234},
     "まずは現在の課題から見ていきましょう"),
]

# Fixed benchmark set: 12 Japanese sentences of 30-40 characters, one fixed voice/style, fixed seed.
BENCH_TEXTS = [
    "当社のデータ基盤は、日々増え続けるログを安全に保管しています。",
    "次の四半期では、問い合わせ対応の自動化を重点的に進めます。",
    "会議の議事録は、終了後すぐに関係者全員へ共有してください。",
    "新しい検索機能により、必要な資料を数秒で見つけられます。",
    "本日の東京は晴れ、最高気温は十八度の予報となっています。",
    "システムの定期メンテナンスは、毎週日曜日の深夜に行います。",
    "ご注文の商品は、明日の午前中にお届けする予定でございます。",
    "この手順書では、初期設定から運用開始までの流れを説明します。",
    "売上の推移を見ると、前年同月比で一割ほど増加しています。",
    "セキュリティ研修は、全社員が年に一度受講する決まりです。",
    "ご不明な点がございましたら、お気軽にお問い合わせください。",
    "モデルの評価結果は、来週の定例会で改めて報告いたします。",
]
BENCH_PARAMS = {"voice_caption": VOICE_F, "style_caption": STYLE_NARR, "seed": 42}
CONCURRENCY = [1, 4, 16]
