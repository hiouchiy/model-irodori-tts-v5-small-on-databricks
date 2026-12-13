"""Experiment definitions for the Irodori-TTS v5 prompt guide (standard library only).

A job is one of:
  synth  {"id", "params": SamplingRequest fields, "n": candidates, "eval": {...}, "save_as"?, "model"?, "precision"?}
  op     {"id", "op": crop|concat|noise, "save_as", ...}              (builds audio from earlier outputs)
  chain  {"id", "type": "chain", "pieces" | "sentences"+"max_piece_sec", "continuation", "params"}
  predict{"id", "type": "predict", "params"}
"@name" in params refers to the WAV saved under that name (ref_main / ref_male come from the cache run).

eval keys: expect (acceptable readings, hiragana, any one), expect_all (all must appear), surf (Whisper surface
forms, any one), must_not (strings that must not be spoken), cer_ref (spoken text for CER), sim_to (name).
"""

SEED = 11
N = 3                      # candidates per text: seeds SEED, SEED+100000, SEED+200000
NEUTRAL = "[calm, matter-of-fact]"


def base_refs():
    """The voices every group reuses: fixed once, used as reference audio from then on (upstream's advice)."""
    intro = ("[calm, matter-of-fact]はじめまして。今日は、資料の内容を順番にご説明します。"
             "わからないところがあれば、いつでも聞いてください。どうぞよろしくお願いします。")
    return [
        {"id": "base_ref_main", "params": {"text": intro, "voice_caption": "落ち着いた大人の女性の声。澄んだ、なめらかな質感。",
                                          "seed": 101}, "save_as": "ref_main", "eval": {"cer_ref": intro}},
        {"id": "base_ref_male", "params": {"text": intro, "voice_caption": "低めの落ち着いた大人の男性の声。温かみのある響き。",
                                          "seed": 202}, "save_as": "ref_male", "eval": {"cer_ref": intro}},
    ]


# ============================================================================== reading: English / alphabet

def R(cid, cat, variants, expect=None, surf=None, must_not=None, expect_all=None, note=None):
    return {"cid": cid, "cat": cat, "variants": variants, "expect": expect, "surf": surf,
            "must_not": must_not, "expect_all": expect_all, "note": note}


ENGLISH = [
    R("en_databricks", "固有名詞(英字)", {"latin": "今日はDatabricksの新機能を紹介します。",
                                     "kata": "今日はデータブリックスの新機能を紹介します。"}, ["でーたぶりっくす"],
      ["databricks", "データブリックス"]),
    R("en_python", "固有名詞(英字)", {"latin": "Pythonでデータを集計します。", "kata": "パイソンでデータを集計します。"},
      ["ぱいそん"], ["python", "パイソン"]),
    R("en_github", "固有名詞(英字)", {"latin": "コードはGitHubで管理しています。", "kata": "コードはギットハブで管理しています。"},
      ["ぎっとはぶ"], ["github", "ギットハブ"]),
    R("en_teams", "固有名詞(英字)", {"latin": "会議はMicrosoft Teamsで行います。",
                                 "kata": "会議はマイクロソフト・チームズで行います。"}, ["まいくろそふとちーむず"],
      ["teams", "チームズ"]),
    R("en_youtube", "固有名詞(英字)", {"latin": "YouTubeに動画を公開しました。", "kata": "ユーチューブに動画を公開しました。"},
      ["ゆーちゅーぶ"], ["youtube", "ユーチューブ"]),
    R("en_iphone", "固有名詞(英字)", {"latin": "iPhoneから接続できます。", "kata": "アイフォーンから接続できます。"},
      ["あいふぉーん", "あいふぉん"], ["iphone", "アイフォン", "アイフォーン"]),
    R("en_wifi", "固有名詞(英字)", {"latin": "会場のWi-Fiをご利用ください。", "kata": "会場のワイファイをご利用ください。"},
      ["わいふぁい"], ["wi-fi", "wifi", "ワイファイ"]),
    R("en_chatgpt", "固有名詞(英字)", {"latin": "ChatGPTに質問してみましょう。",
                                   "kata": "チャットジーピーティーに質問してみましょう。"}, ["ちゃっとじーぴーてぃー"],
      ["chatgpt", "チャットgpt"]),
    R("en_irodori", "固有名詞(英字)", {"latin": "Irodori-TTSで音声を作ります。",
                                   "kata": "イロドリ・ティーティーエスで音声を作ります。"}, ["いろどりてぃーてぃーえす"],
      ["irodori", "イロドリ", "彩り"]),
    # acronyms spelled letter by letter
    R("ab_api", "略語(1文字ずつ読む)", {"latin": "APIの仕様を確認します。", "kata": "エーピーアイの仕様を確認します。"},
      ["えーぴーあい"], ["api"]),
    R("ab_api_lower", "略語(1文字ずつ読む)", {"lower": "apiの仕様を確認します。", "mixed": "Apiの仕様を確認します。"},
      ["えーぴーあい"], ["api"], note="大文字以外の表記"),
    R("ab_aws", "略語(1文字ずつ読む)", {"latin": "AWSにデプロイします。", "kata": "エーダブリューエスにデプロイします。"},
      ["えーだぶりゅーえす", "えーだぶるゆーえす"], ["aws"]),
    R("ab_sql", "略語(1文字ずつ読む)", {"latin": "SQLでデータを抽出します。", "kata": "エスキューエルでデータを抽出します。"},
      ["えすきゅーえる", "しーくえる"], ["sql"]),
    R("ab_llm", "略語(1文字ずつ読む)", {"latin": "LLMの評価を行います。", "kata": "エルエルエムの評価を行います。"},
      ["えるえるえむ"], ["llm"]),
    R("ab_gpu", "略語(1文字ずつ読む)", {"latin": "GPUのメモリが不足しています。", "kata": "ジーピーユーのメモリが不足しています。"},
      ["じーぴーゆー"], ["gpu"]),
    R("ab_kpi", "略語(1文字ずつ読む)", {"latin": "KPIを毎月見直します。", "kata": "ケーピーアイを毎月見直します。"},
      ["けーぴーあい"], ["kpi"]),
    R("ab_ai", "略語(1文字ずつ読む)", {"latin": "AIの活用を進めます。", "kata": "エーアイの活用を進めます。"},
      ["えーあい"], ["ai"]),
    R("ab_dx", "略語(1文字ずつ読む)", {"latin": "DXの推進が課題です。", "kata": "ディーエックスの推進が課題です。"},
      ["でぃーえっくす"], ["dx"]),
    R("ab_pdf", "略語(1文字ずつ読む)", {"latin": "PDFで送ってください。", "kata": "ピーディーエフで送ってください。"},
      ["ぴーでぃーえふ"], ["pdf"]),
    R("ab_rnd", "略語(記号入り)", {"latin": "R&Dの予算を増やします。", "kata": "アールアンドディーの予算を増やします。"},
      ["あーるあんどでぃー"], ["r&d"]),
    # acronyms read as a word
    R("aw_json", "略語(単語として読む)", {"latin": "設定はJSONで書きます。", "kata": "設定はジェイソンで書きます。"},
      ["じぇいそん"], ["json", "ジェイソン"]),
    R("aw_saas", "略語(単語として読む)", {"latin": "SaaSの契約を更新します。", "kata": "サースの契約を更新します。"},
      ["さーす"], ["saas", "サース"]),
    R("aw_nasa", "略語(単語として読む)", {"latin": "NASAの発表によると、月の調査が進んでいます。",
                                    "kata": "ナサの発表によると、月の調査が進んでいます。"}, ["なさ"], ["nasa", "ナサ"]),
    # English words and sentences
    R("ph_ml", "英単語・英文", {"latin": "machine learningの基礎を学びます。", "kata": "マシンラーニングの基礎を学びます。",
                            "ja": "機械学習の基礎を学びます。"}, ["ましんらーにんぐ", "きかいがくしゅー"],
      ["machine learning", "マシンラーニング", "機械学習"]),
    R("ph_bp", "英単語・英文", {"latin": "best practiceを共有します。", "kata": "ベストプラクティスを共有します。"},
      ["べすとぷらくてぃす"], ["best practice", "ベストプラクティス"]),
    R("ph_sentence", "英単語・英文", {"latin": "Thank you for joining today's meeting.",
                                  "kata": "センキュー、フォー、ジョイニング、トゥデイズ、ミーティング。"},
      ["みーてぃんぐ"], ["meeting", "ミーティング"], note="文全体が英語"),
    R("ph_mixed", "英単語・英文", {"latin": "それでは、Let's get started.",
                               "kata": "それでは、レッツ・ゲット・スターテッド。", "ja": "それでは、始めましょう。"},
      ["すたーてっど", "はじめましょー"], ["started", "スターテッド", "始めましょう"]),
    # versions / model names
    R("ver_gpt4o", "型番・バージョン", {"latin": "GPT-4oで要約します。", "kata": "ジーピーティー・フォーオーで要約します。"},
      ["じーぴーてぃーふぉーおー"], ["gpt-4o", "gpt4o"]),
    R("ver_v5", "型番・バージョン", {"latin": "Irodori-TTSのv5を試します。", "kata": "イロドリ・ティーティーエスのブイファイブを試します。",
                              "word": "イロドリ・ティーティーエスのバージョン5を試します。"},
      ["ぶいふぁいぶ", "ばーじょんご"], ["v5", "バージョン5", "ブイファイブ"]),
    R("ver_py312", "型番・バージョン", {"digits": "Python 3.12が必要です。", "kana": "パイソン、さんてんいちにが必要です。"},
      ["さんてんいちに", "さんてんじゅーに"], ["3.12"]),
    R("ver_a10g", "型番・バージョン", {"latin": "GPUはA10Gを使います。", "kata": "ジーピーユーはエーテンジーを使います。",
                                "kana2": "ジーピーユーはエーじゅうジーを使います。"}, ["えーてんじー", "えーじゅーじー"], ["a10g"]),
]

UNITS = [
    R("un_gb", "単位", {"sym": "容量は10GBです。", "kata": "容量は10ギガバイトです。", "kanji": "容量は十ギガバイトです。"},
      ["じゅーぎがばいと", "じっぎがばいと", "じゅっぎがばいと"]),
    R("un_km", "単位", {"sym": "駅から5kmほど離れています。", "kata": "駅から5キロメートルほど離れています。"},
      ["ごきろめーとる", "ごきろ"]),
    R("un_mb", "単位", {"sym": "100MBまでアップロードできます。", "kata": "100メガバイトまでアップロードできます。"},
      ["ひゃくめがばいと"]),
    R("un_ghz", "単位", {"sym": "2.4GHz帯を使います。", "kata": "2.4ギガヘルツ帯を使います。",
                       "kana": "にーてんよんギガヘルツ帯を使います。"}, ["にてんよんぎがへるつ"]),
    R("un_c", "単位", {"sym": "明日の最高気温は30℃です。", "word": "明日の最高気温は30度です。"}, ["さんじゅーど"]),
    R("un_m2", "単位", {"sym": "広さは50m²です。", "word": "広さは50平方メートルです。"}, ["ごじゅっへーほーめーとる",
                                                                       "ごじゅーへーほーめーとる"]),
    R("un_kg", "単位", {"sym": "重さは1kgです。", "kata": "重さは1キログラムです。"}, ["いちきろぐらむ"]),
    R("un_ms", "単位", {"sym": "応答時間は3msです。", "word": "応答時間は3ミリ秒です。"}, ["さんみりびょー"]),
    R("un_pct", "単位", {"sym": "成長率は25%でした。", "kata": "成長率は25パーセントでした。"}, ["にじゅーごぱーせんと"]),
]

NUMBERS = [
    R("nm_int", "数字", {"digits": "参加者は1234人でした。", "kanji": "参加者は千二百三十四人でした。"},
      ["せんにひゃくさんじゅーよにん"]),
    R("nm_big", "数字", {"digits": "売上は12,345,678円です。", "mixed": "売上は1234万5678円です。",
                       "kanji": "売上は千二百三十四万五千六百七十八円です。"},
      ["せんにひゃくさんじゅーよまんごせんろっぴゃくななじゅーはちえん"]),
    R("nm_oku", "数字", {"digits": "予算は120,000,000円です。", "mixed": "予算は1億2000万円です。",
                       "kanji": "予算は一億二千万円です。"}, ["いちおくにせんまんえん"]),
    R("nm_dec", "数字", {"digits": "円周率は3.14です。", "kana": "円周率は、さんてんいちよんです。"}, ["さんてんいちよん"]),
    R("nm_dec2", "数字", {"digits": "0.5秒待ちます。", "kana": "れいてんご秒待ちます。"}, ["れーてんごびょー", "ぜろてんごびょー"]),
    R("nm_times", "数字", {"digits": "処理速度が1.5倍になりました。"}, ["いってんごばい"]),
    R("nm_yen", "金額", {"sym": "価格は¥1,980です。", "en": "価格は1,980円です。", "kanji": "価格は千九百八十円です。"},
      ["せんきゅーひゃくはちじゅーえん"]),
    R("nm_usd", "金額", {"sym": "手数料は$100です。", "word": "手数料は100ドルです。"}, ["ひゃくどる"]),
    R("nm_date", "日付・時刻", {"slash": "締め切りは2026/12/12です。", "kanji": "締め切りは2026年12月12日です。"},
      ["にせんにじゅーろくねんじゅーにがつじゅーににち"]),
    R("nm_date_short", "日付・時刻", {"slash": "次回は12/20に開催します。", "kanji": "次回は12月20日に開催します。"},
      ["じゅーにがつはつか"]),
    R("nm_day1", "日付・時刻", {"digits": "4月1日から施行されます。", "kanji": "四月一日から施行されます。",
                            "kana": "四月ついたちから施行されます。"}, ["しがつついたち"]),
    R("nm_hatsuka", "日付・時刻", {"digits": "20日は休みです。", "kanji": "二十日は休みです。", "kana": "はつかは休みです。"},
      ["はつか"]),
    R("nm_time", "日付・時刻", {"colon": "開始は14:30です。", "kanji": "開始は14時30分です。"},
      ["じゅーよじさんじゅっぷん", "じゅーよじさんじっぷん"]),
    R("nm_time2", "日付・時刻", {"colon": "9:05に集合してください。", "kanji": "9時5分に集合してください。"}, ["くじごふん"]),
    R("nm_year", "日付・時刻", {"digits": "2026年に設立されました。"}, ["にせんにじゅーろくねん"]),
    R("nm_phone", "電話番号", {"digits": "お電話は03-1234-5678までお願いします。",
                           "kana": "お電話は、ゼロサン、イチニーサンヨン、ゴーロクナナハチまでお願いします。"},
      expect_all=["ぜろさん", "いちにさんよん", "ごろくななはち"]),
    R("nm_range", "範囲・分数", {"tilde": "3〜5日かかります。", "fw_tilde": "3～5日かかります。",
                             "kara": "3日から5日かかります。"}, ["みっかからいつか"],
      note="〜と～は前処理で「ー」に置き換わる"),
    R("nm_frac", "範囲・分数", {"slash": "全体の1/3が完了しました。", "kanji": "全体の3分の1が完了しました。"},
      ["さんぶんのいち"]),
    R("nm_ord", "数字", {"digits": "第3四半期の業績です。", "kana": "だいさんしはんきの業績です。"}, ["だいさんしはんき"]),
    R("nm_hon", "助数詞", {"digits": "ペンを3本ください。", "kanji": "ペンを三本ください。"}, ["さんぼん"]),
    R("nm_ppon", "助数詞", {"digits": "6本のボトルがあります。", "kanji": "六本のボトルがあります。"}, ["ろっぽん"]),
    R("nm_hiki", "助数詞", {"digits": "猫が1匹います。", "kanji": "猫が一匹います。"}, ["いっぴき"]),
    R("nm_fun", "助数詞", {"digits": "8分後に始まります。", "kanji": "八分後に始まります。"}, ["はっぷん", "はちふん"]),
    R("nm_ji", "助数詞", {"digits": "4時に会いましょう。", "kanji": "四時に会いましょう。"}, ["よじ"]),
    R("nm_nin", "助数詞", {"digits": "1人で参加します。", "kanji": "一人で参加します。"}, ["ひとり"]),
    R("nm_minus", "記号付きの数", {"sym": "気温は-5℃まで下がります。", "word": "気温はマイナス5度まで下がります。"},
      ["まいなすごど"]),
    R("nm_no1", "記号付きの数", {"latin": "業界No.1を目指します。", "kata": "業界ナンバーワンを目指します。"},
      ["なんばーわん"]),
    R("nm_roman", "記号付きの数", {"roman": "第Ⅲ章を読んでください。", "digit": "第3章を読んでください。"},
      ["だいさんしょー"]),
]

# ============================================================================== reading: symbols / kanji / names

SYMBOLS = [
    R("sy_email", "記号", {"raw": "お問い合わせは info@example.com まで。",
                         "kana": "お問い合わせは、インフォ、アットマーク、エグザンプル、ドット、コムまで。"},
      expect_all=["あっとまーく", "どっとこむ"]),
    R("sy_url", "記号", {"raw": "詳しくは https://www.example.com をご覧ください。",
                       "kana": "詳しくは、ダブリューダブリューダブリュー、ドット、エグザンプル、ドット、コムをご覧ください。",
                       "omit": "詳しくは、公式サイトをご覧ください。"}, ["どっとこむ", "こーしきさいと"]),
    R("sy_hash", "記号", {"raw": "#AIで投稿してください。", "kana": "ハッシュタグ、エーアイで投稿してください。"},
      ["はっしゅたぐ"]),
    R("sy_cpp", "記号", {"raw": "C++で実装しました。", "kana": "シープラスプラスで実装しました。"}, ["しーぷらすぷらす"]),
    R("sy_eq", "記号", {"raw": "x=10とします。", "kana": "エックスイコール10とします。"}, ["いこーる"]),
    R("sy_times", "記号", {"raw": "3×4=12です。", "word": "3かける4は12です。"}, ["さんかけるよん"]),
    R("sy_arrow", "記号", {"raw": "東京→大阪の順に移動します。", "word": "東京から大阪の順に移動します。"},
      ["とーきょーからおーさか"]),
    R("sy_kome", "記号", {"raw": "※雨天の場合は中止です。", "omit": "なお、雨天の場合は中止です。"}, ["うてん"],
      must_not=["こめじるし", "米印"]),
    R("sy_paren", "記号", {"raw": "本日（12日）は休業です。", "comma": "本日、12日は休業です。"}, ["じゅーににち"]),
    R("sy_middot", "記号", {"raw": "東京・大阪・名古屋で開催します。", "comma": "東京、大阪、名古屋で開催します。"},
      ["とーきょーおーさかなごや"]),
    R("sy_kabu", "記号", {"paren": "(株)データ商事に依頼します。", "maru": "㈱データ商事に依頼します。",
                        "word": "株式会社データ商事に依頼します。"}, ["かぶしきがいしゃ"]),
    R("sy_emoji", "記号", {"raw": "ありがとうございます😊", "plain": "ありがとうございます。"}, ["ありがとーございます"]),
    R("sy_note", "記号", {"raw": "楽しい音楽をどうぞ♪", "plain": "楽しい音楽をどうぞ。"}, ["おんがくおどーぞ"]),
    R("sy_dots", "記号", {"three": "えっと...そうですね。", "leader": "えっと……そうですね。", "none": "えっと、そうですね。"},
      ["そーですね"]),
    R("sy_newline", "記号", {"newline": "本日の議題です。\n一つ目は予算、二つ目は人員です。",
                           "joined": "本日の議題です。一つ目は予算、二つ目は人員です。"}, ["よさん"]),
    R("sy_space", "記号", {"space": "本日の 議題は 予算です。", "nospace": "本日の議題は予算です。"}, ["ぎだいわよさん"]),
]


def kanji_case(cid, sentence, word, reading, extra=None):
    hira = sentence.replace(word, reading)
    kata = sentence.replace(word, "".join(chr(ord(c) + 0x60) if "ぁ" <= c <= "ゖ" else c for c in reading))
    ruby = sentence.replace(word, f"{word}（{reading}）")
    v = {"raw": sentence, "hira": hira, "kata": kata, "ruby": ruby}
    v.update(extra or {})
    return R(cid, "難読漢字", v, [reading])


KANJI = [
    kanji_case("kj_sogo", "双方の認識に齟齬があります。", "齟齬", "そご", {"ruby2": "双方の認識に齟齬《そご》があります。"}),
    kanji_case("kj_sontaku", "上司への忖度は不要です。", "忖度", "そんたく"),
    kanji_case("kj_zusan", "計画が杜撰でした。", "杜撰", "ずさん"),
    kanji_case("kj_hippaku", "財政が逼迫しています。", "逼迫", "ひっぱく"),
    kanji_case("kj_netsuzou", "データの捏造は禁止です。", "捏造", "ねつぞう"),
    kanji_case("kj_zeijaku", "脆弱性が見つかりました。", "脆弱性", "ぜいじゃくせい"),
    kanji_case("kj_enge", "嚥下機能を評価します。", "嚥下", "えんげ"),
    kanji_case("kj_hanpu", "会場で資料を頒布します。", "頒布", "はんぷ"),
    kanji_case("kj_zenji", "漸次、改善していきます。", "漸次", "ぜんじ"),
    kanji_case("kj_ringi", "稟議を通してください。", "稟議", "りんぎ"),
    kanji_case("kj_suitou", "出納記録を確認します。", "出納", "すいとう"),
    kanji_case("kj_sousai", "損失と利益を相殺します。", "相殺", "そうさい"),
    kanji_case("kj_hanrei", "凡例を参照してください。", "凡例", "はんれい"),
    kanji_case("kj_teikan", "定款を変更します。", "定款", "ていかん"),
    kanji_case("kj_rouei", "情報漏洩を防ぎます。", "漏洩", "ろうえい"),
    kanji_case("kj_kawase", "為替の影響を受けます。", "為替", "かわせ"),
    kanji_case("kj_shinchoku", "進捗を報告します。", "進捗", "しんちょく"),
    kanji_case("kj_junshu", "法令を遵守します。", "遵守", "じゅんしゅ"),
    kanji_case("kj_hanyou", "汎用的な仕組みです。", "汎用", "はんよう"),
]


def hetero(cid, sentence, word, reading, also=None):
    return R(cid, "読み分け(文脈)", {"raw": sentence, "hira": sentence.replace(word, reading, 1)},
             [reading] + (also or []))


HETERONYMS = [
    hetero("ht_konnichi", "今日の社会では、多様性が重視されます。", "今日", "こんにち"),
    hetero("ht_kyou", "今日は朝から雨が降っています。", "今日", "きょう"),
    hetero("ht_kamite", "役者が舞台の上手から登場します。", "上手", "かみて"),
    hetero("ht_ichiba", "朝の魚市場はにぎやかです。", "市場", "いちば"),
    hetero("ht_shijou", "株式市場が大きく上昇しました。", "市場", "しじょう"),
    hetero("ht_hitoke", "人気のない道を歩きました。", "人気", "ひとけ"),
    hetero("ht_namamono", "生物はお早めにお召し上がりください。", "生物", "なまもの"),
    hetero("ht_otonage", "それは大人気ない態度です。", "大人気", "おとなげ"),
    hetero("ht_choufuku", "データの重複を削除します。", "重複", "ちょうふく", ["じゅうふく"]),
    hetero("ht_okonatta", "調査を行った結果をまとめます。", "行った", "おこなった"),
    hetero("ht_aku", "ドアが開く音がしました。", "開く", "あく"),
    hetero("ht_sakkyuu", "早急に対応します。", "早急", "さっきゅう", ["そうきゅう"]),
    hetero("ht_samuke", "なんだか寒気がします。", "寒気", "さむけ"),
    hetero("ht_hoka", "他の方法を検討します。", "他", "ほか"),
    hetero("ht_nanbon", "鉛筆は何本ありますか。", "何本", "なんぼん"),
]


def name_case(cid, sentence, word, reading):
    kata = "".join(chr(ord(c) + 0x60) if "ぁ" <= c <= "ゖ" else c for c in reading)
    return R(cid, "地名・人名", {"raw": sentence, "kata": sentence.replace(word, kata),
                              "ruby": sentence.replace(word, f"{word}（{reading}）")}, [reading])


NAMES = [
    name_case("pn_okachimachi", "次は御徒町で降ります。", "御徒町", "おかちまち"),
    name_case("pn_abiko", "我孫子に住んでいます。", "我孫子", "あびこ"),
    name_case("pn_hirakata", "枚方市の会場で開催します。", "枚方", "ひらかた"),
    name_case("pn_hanaten", "放出駅で待ち合わせます。", "放出", "はなてん"),
    name_case("pn_nippori", "日暮里で乗り換えます。", "日暮里", "にっぽり"),
    name_case("pn_todoroki", "等々力のスタジアムに向かいます。", "等々力", "とどろき"),
    name_case("pn_shoji", "東海林さんに確認します。", "東海林", "しょうじ"),
    name_case("pn_takanashi", "担当は小鳥遊さんです。", "小鳥遊", "たかなし"),
    name_case("pn_hattori", "服部さんが来ました。", "服部", "はっとり"),
    name_case("pn_shibuya", "渋谷に集合です。", "渋谷", "しぶや"),
]


def reading_jobs(case_list, prefix):
    jobs = []
    for c in case_list:
        for v, text in c["variants"].items():
            ev = {k: c[k] for k in ("expect", "surf", "must_not", "expect_all") if c.get(k)}
            jobs.append({"id": f"{prefix}_{c['cid']}__{v}", "case": c["cid"], "variant": v, "cat": c["cat"],
                         "params": {"text": text, "ref_wav": "@ref_main", "seed": SEED}, "n": N, "eval": ev})
    return jobs


# ============================================================================== tags / text form

TAG_TEXT = "そんなこと、聞いてないよ。どうして先に言ってくれなかったの。"


def T(jid, text, n=N, ref=True, **ev):
    p = {"text": text, "seed": SEED}
    if ref:
        p["ref_wav"] = "@ref_main"
    e = {"cer_ref": strip(text)}
    e.update(ev)
    return {"id": jid, "case": jid.split("__")[0], "variant": jid.split("__")[-1], "params": p, "n": n, "eval": e}


def strip(s):
    import re
    return re.sub(r"\[[^\]]*\]|<[^>]+>", "", s)


def tags_jobs():
    j = []
    # 1. amount of tags, by kind of speech (no voice source: the text decides)
    sets = {
        "narr": ("その夜、町には雪が降りはじめた。誰も、まだ気づいていなかった。",
                 "[calm, measured narration]その夜、町には雪が降りはじめた。誰も、まだ気づいていなかった。",
                 "[calm, measured narration]その夜、町には雪が降りはじめた。[pause]誰も、まだ気づいていなかった。",
                 "[calm, measured narration][soft inhalation]その夜、[pause]町には[breathy sigh]雪が[short pause]"
                 "降りはじめた。[long pause][soft exhale]誰も、[pause]まだ[soft inhalation]気づいていなかった。"),
        "act": ("やったあ、合格だって。ねえ、信じられる。",
                "[cheerful, energetic]やったあ!合格だって!ねえ、信じられる?",
                "[cheerful, energetic]やったあ!<emphasis>合格</emphasis>だって![breathy giggle]ねえ、信じられる?",
                "[cheerful, energetic][sharp gasp]やったあ![breathy giggle][excited, breathless]<emphasis>合格</emphasis>"
                "[quick breath]だって![laughing][soft breathy giggle][playful, teasing]ねえ、[short pause]信じられる?"),
        "whisper": ("ここだけの話なんだけど、あの二人、付き合ってるらしいよ。",
                    "<whisper>ここだけの話なんだけど、あの二人、付き合ってるらしいよ。</whisper>",
                    "<whisper>[hushed, breathy]ここだけの話なんだけど、[soft inhale]あの二人、付き合ってるらしいよ。</whisper>",
                    "<soft>[hushed, breathy]ここだけの話なんだけど、[soft inhale]あの二人、付き合ってるらしいよ。</soft>"),
    }
    for k, (plain, one, rec, heavy) in sets.items():
        names = ("plain", "one_tag", "recommended", "overloaded") if k != "whisper" else (
            "plain", "scoped_only", "recommended", "soft_instead")
        for name, text in zip(names, (plain, one, rec, heavy)):
            j.append(T(f"tag_amount_{k}__{name}", text, ref=False))
    # 2. delivery contrasts on one text, same reference voice
    for name, pre, post in [
        ("none", "", ""), ("calm", "[calm, matter-of-fact]", ""), ("furious", "[furious, shouting]<forceful>", "</forceful>"),
        ("tearful", "[tearful, trembling]", ""), ("cheerful", "[cheerful, animated]", ""),
        ("whisper", "<whisper>[hushed, breathy]", "</whisper>"), ("soft", "<soft>[gentle, breathy]", "</soft>"),
        ("menacing", "[low, menacing]", ""), ("teasing", "[playful, teasing]", ""),
        ("bare_angry", "[angry]", ""), ("bare_sad", "[sad]", "")]:
        j.append(T(f"tag_delivery__{name}", pre + TAG_TEXT + post))
        j.append(T(f"tag_delivery_novoice__{name}", pre + TAG_TEXT + post, ref=False))
    # 3. speed
    speed_txt = "本日の会議では、来期の予算と人員計画について順番に確認していきます。"
    for name, text in [("none", speed_txt), ("fast", f"<fast>{speed_txt}</fast>"), ("slow", f"<slow>{speed_txt}</slow>")]:
        j.append(T(f"tag_speed__{name}", "[calm, matter-of-fact]" + text))
    # 4. pauses between two sentences
    a, b = "準備はできました。", "それでは、始めます。"
    for name, mid in [("none", ""), ("comma_only", "、"), ("short_pause", "[short pause]"), ("pause", "[pause]"),
                      ("long_pause", "[long pause]"), ("leader", "……")]:
        t = a[:-1] + mid + b if name == "comma_only" else a + mid + b
        if name == "leader":
            t = a[:-1] + "……" + b
        j.append(T(f"tag_pause__{name}", "[calm, matter-of-fact]" + t))
    # 5. sounds
    for name, text in [
        ("giggle", "[playful, teasing]もう、また寝坊したの?[soft breathy giggle]"),
        ("giggle_none", "[playful, teasing]もう、また寝坊したの?"),
        ("sigh", "[weary, breathy]今日も残業か。[breathy sigh]もう、いいよ。"),
        ("gasp", "[sharp gasp][startled, breathy]えっ、今の音、なに?"),
        ("cough_tag_only", "[weak, breathy][coughing]すみません、風邪をひいてしまって。"),
        ("cough_tag_kana", "[weak, breathy][coughing]ごほっ、ごほっ。すみません、風邪をひいてしまって。"),
        ("cough_kana_only", "[weak, breathy]ごほっ、ごほっ。すみません、風邪をひいてしまって。"),
        ("laugh_tag_only", "[laughing][amused, smiling tone]ちょっと待って、おなか痛い。"),
        ("laugh_tag_kana", "[laughing]あははは![laughing through speech]ちょっと待って、おなか痛い。"),
        ("laugh_kana_only", "あははは!ちょっと待って、おなか痛い。")]:
        j.append(T(f"tag_sound__{name}", text))
    # 6. forms that are NOT tags: are they spoken?
    body = "今日は本当に楽しかったです。"
    wrong = [
        ("ja_tag", f"[笑い]{body}", ["わらい"]), ("ja_tag2", f"[怒って]{body}", ["おこって"]),
        ("paren_ja", f"{body}(笑)", ["わら"]), ("paren_ja_fw", f"{body}（笑）", ["わら"]),
        ("paren_en", f"(laughs){body}", ["laugh", "らふ"]), ("asterisk", f"*sigh*{body}", ["sigh", "さい"]),
        ("emoji", f"{body}😂", []), ("ssml_break", f'今日は<break time="1s"/>本当に楽しかったです。', ["break", "ぶれいく"]),
        ("invented_scoped", f"<angry>{body}</angry>", ["angry", "あんぐりー"]),
        ("unclosed_scoped", f"今日は<emphasis>本当に楽しかったです。", ["emphasis", "えんふぁしす"]),
        ("upper_tag", f"[Calm, Measured Narration]{body}", ["calm", "かーむ"]),
        ("voice_in_tag", f"[young woman, high voice]{body}", ["woman", "うーまん"]),
        ("long_tag", f"[speaking very slowly and calmly like a kind teacher explaining to small children]{body}",
         ["teacher", "てぃーちゃー"]),
        ("ja_scoped", f"<ささやき>{body}</ささやき>", ["ささやき"]),
        ("correct", f"[amused, smiling tone]{body}[soft breathy giggle]", [])]
    for name, text, leak in wrong:
        j.append(T(f"tag_wrong__{name}", text, must_not=leak))
    # 7. placement
    j.append(T("tag_place__start", "[calm, matter-of-fact]おはようございます。本日もよろしくお願いします。"))
    j.append(T("tag_place__end", "おはようございます。本日もよろしくお願いします。[calm, matter-of-fact]"))
    j.append(T("tag_place__inside_word", "おは[pause]ようございます。本日もよろ[soft inhalation]しくお願いします。"))
    j.append(T("tag_place__after_punct", "おはようございます。[pause]本日も、[soft inhalation]よろしくお願いします。"))
    # 8. gradual change
    j.append(T("tag_course__three_steps",
               "[calm, composed]大丈夫、落ち着いて。[tense, hushed]……待って、今、何か聞こえた。"
               "[sharp gasp][panicked, urgent]<fast>逃げて、早く!</fast>"))
    # 9. question / exclamation
    q = "明日は晴れますか"
    for name, end in [("maru", "。"), ("fw_q", "？"), ("hw_q", "?"), ("none", "")]:
        j.append(T(f"form_question__{name}", q + end))
    ex = "やっと終わった"
    for name, end in [("maru", "。"), ("fw_ex", "！"), ("hw_ex", "!"), ("double", "!!")]:
        j.append(T(f"form_exclaim__{name}", "[cheerful, energetic]" + ex + end))
    # 10. very short texts
    for name, text in [("hai", "はい。"), ("un", "うん。"), ("e", "え?"), ("arigatou", "ありがとうございます。"),
                       ("ryoukai", "了解しました。"), ("hai_tag", "[calm, matter-of-fact]はい。"),
                       ("e_tag", "[surprised, breathy]え?")]:
        j.append(T(f"form_short__{name}", text, n=4))
    # 11. brackets and punctuation density
    j.append(T("form_brackets__whole", "「本日は晴天なり。」"))
    j.append(T("form_brackets__inside", "[calm, measured narration]彼は「本日は晴天なり」と言った。"))
    long_np = "本日はお忙しいところお集まりいただきありがとうございます早速ですが新しいプロジェクトの概要についてご説明します"
    j.append(T("form_punct__none", long_np))
    j.append(T("form_punct__normal", "本日はお忙しいところ、お集まりいただきありがとうございます。早速ですが、"
                                       "新しいプロジェクトの概要についてご説明します。"))
    j.append(T("form_punct__dense", "本日は、お忙しいところ、お集まり、いただき、ありがとう、ございます。早速、ですが、"
                                      "新しい、プロジェクトの、概要に、ついて、ご説明、します。"))
    return j


# ============================================================================== voice / captions / reference

VTEXT = "[calm, matter-of-fact]本日は、新しい検索機能の使い方についてご説明します。"


def V(jid, params, n=N, **ev):
    p = {"seed": SEED}
    p.update(params)
    e = {"cer_ref": strip(p["text"])}
    e.update(ev)
    return {"id": jid, "case": jid.split("__")[0], "variant": jid.split("__")[-1], "params": p, "n": n, "eval": e}


X_TEXTS = [
    "[calm, matter-of-fact]最初に、全体の流れを確認しておきましょう。準備から公開までは、大きく三つの段階に分かれています。",
    "[calm, matter-of-fact]二つ目の段階では、集めたデータを整理して、使いやすい形にまとめていきます。ここが一番時間のかかる部分です。",
    "[calm, matter-of-fact]最後に、結果を関係者に共有して、次の改善につなげます。わからない点があれば、遠慮なく質問してください。",
    "[calm, matter-of-fact]この仕組みを使うと、これまで手作業で行っていた確認が、ほとんど自動で終わるようになります。",
]


def voice_jobs():
    j = []
    # 1. no voice source: how much does the voice change between seeds?
    j.append(V("voice_none__6seeds", {"text": VTEXT}, n=6))
    # 2. voice captions, Japanese vs English, consistency between seeds
    caps = [
        ("female_high_ja", "明るく澄んだ響きを持つ、高めの若い女性の声。"),
        ("female_high_en", "A high-pitched, youthful feminine voice with a bright, clear resonance."),
        ("male_low_ja", "低めの音域を持つ成人男性の声。響きは重厚で温かみがある。"),
        ("male_low_en", "A deep, low-pitched adult masculine voice with a warm, full resonance."),
        ("elderly_ja", "しわがれた、穏やかな高齢の男性の声。"),
        ("child_ja", "元気な少年の声。"),
        ("minimal_female", "女性の声。"),
        ("minimal_male", "男性の声。"),
    ]
    for name, cap in caps:
        j.append(V(f"voice_caption__{name}", {"text": VTEXT, "voice_caption": cap}, n=4))
    # 3. reference: the same voice on other texts
    for k, t in enumerate(X_TEXTS[:3]):
        j.append(V(f"voice_clone_main__text{k}", {"text": t, "ref_wav": "@ref_main"}, n=3, sim_to="ref_main"))
    # 4. reference length: speaker X material (cloned from ref_main), held-out clip as the target
    for k, t in enumerate(X_TEXTS):
        j.append(V(f"voice_xmat__clip{k}", {"text": t, "ref_wav": "@ref_main", "seed": 500 + k}, n=1)
                 | {"save_as": f"x{k}"})
    j.append({"id": "voice_xmat__concat012", "op": "concat", "srcs": ["x0", "x1", "x2"], "save_as": "x012"})
    for dur in (1, 3, 5, 10, 20):
        j.append({"id": f"voice_ref_len__crop{dur}", "op": "crop", "src": "x012", "start": 0.2, "dur": dur,
                  "save_as": f"xref{dur}"})
    target_text = "[calm, matter-of-fact]それでは、今日の内容を簡単に振り返ってみましょう。"
    for dur in (1, 3, 5, 10, 20):
        j.append(V(f"voice_ref_len__{dur:02d}s", {"text": target_text, "ref_wav": f"@xref{dur}"}, n=3, sim_to="x3"))
    j.append(V("voice_ref_len__full_concat", {"text": target_text, "ref_wav": "@x012"}, n=3, sim_to="x3"))
    j.append(V("voice_ref_len__multi_refs", {"text": target_text, "ref_wavs": ["@x0", "@x1", "@x2"]}, n=3, sim_to="x3"))
    # 5. noisy reference
    for snr in (30, 15, 5):
        j.append({"id": f"voice_ref_noise__mk{snr}", "op": "noise", "src": "x012", "snr_db": snr,
                  "save_as": f"xnoise{snr}"})
        j.append(V(f"voice_ref_noise__snr{snr}", {"text": target_text, "ref_wav": f"@xnoise{snr}"}, n=3, sim_to="x3"))
    # 6. calm reference + excited line: cfg_scale_speaker
    excited = "[excited, energetic]<forceful>すごい!本当に優勝したんだ!</forceful>[laughing]信じられないよ!"
    for s in (3.0, 5.0, 7.0):
        j.append(V(f"voice_cfg_speaker__{s:g}", {"text": excited, "ref_wav": "@ref_main", "cfg_scale_speaker": s},
                   n=3, sim_to="ref_main"))
    j.append(V("voice_cfg_speaker__3_tag6_style6", {"text": excited, "ref_wav": "@ref_main", "cfg_scale_speaker": 3.0,
                                                    "cfg_scale_tag": 6.0, "cfg_scale_style": 6.0,
                                                    "style_caption": "興奮して、大きな声で、早口に話す。"}, n=3,
               sim_to="ref_main"))
    # 7. errors
    j.append(V("voice_error__caption_and_ref", {"text": VTEXT, "ref_wav": "@ref_main", "voice_caption": "男性の声。"},
               n=1) | {"expect_error": True})
    j.append(V("voice_error__caption_too_long", {"text": VTEXT, "voice_caption": "落ち着いた大人の女性の声。" * 60}, n=1)
             | {"expect_error": True})
    # 8. style captions: pace and language
    for name, cap in [("none", None), ("fast_ja", "早口で、テンポよく、きびきびと話す。"),
                      ("slow_ja", "とてもゆっくり、一語ずつ区切るように丁寧に話す。"),
                      ("fast_en", "A fast-paced, brisk delivery."), ("slow_en", "A very slow, deliberate delivery.")]:
        p = {"text": VTEXT, "ref_wav": "@ref_main"}
        if cap:
            p["style_caption"] = cap
        j.append(V(f"voice_style_pace__{name}", p, n=3))
    # 9. style caption vs tags: agree / conflict / caption without tags
    line = "今日も一日、本当にお疲れさまでした。また明日も頑張りましょう。"
    j.append(V("voice_style_tags__agree", {"text": "[cheerful, animated]" + line, "ref_wav": "@ref_main",
                                           "style_caption": "明るく元気な話し方。弾むようなリズムで抑揚を豊かに。"}, n=3))
    j.append(V("voice_style_tags__conflict", {"text": "[weary, breathy]" + line, "ref_wav": "@ref_main",
                                              "style_caption": "明るく元気な話し方。弾むようなリズムで抑揚を豊かに。"}, n=3))
    j.append(V("voice_style_tags__caption_only", {"text": line, "ref_wav": "@ref_main",
                                                  "style_caption": "明るく元気な話し方。弾むようなリズムで抑揚を豊かに。"}, n=3))
    j.append(V("voice_style_tags__tag_only", {"text": "[cheerful, animated]" + line, "ref_wav": "@ref_main"}, n=3))
    # 10. two speakers: a dialogue, one request per line
    dialog = [("ref_main", "[cheerful, conversational]お疲れさまです。資料、確認していただけましたか?"),
              ("ref_male", "[calm, conversational]はい、拝見しました。全体的によくまとまっていると思います。"),
              ("ref_main", "[relieved, smiling tone]よかったです。[soft breathy chuckle]気になる点はありましたか?"),
              ("ref_male", "[thoughtful, conversational]そうですね、[brief pause]二ページ目の数字だけ、もう一度見ておきましょう。")]
    for k, (spk, t) in enumerate(dialog):
        j.append(V(f"voice_dialog__line{k}", {"text": t, "ref_wav": f"@{spk}", "seed": 900 + k}, n=1, sim_to=spk)
                 | {"save_as": f"dlg{k}"})
    j.append({"id": "voice_dialog__joined", "op": "concat", "srcs": ["dlg0", "dlg1", "dlg2", "dlg3"], "gap": 0.4,
              "save_as": "dialog"})
    return j


# ============================================================================== long text / continuation

ARTICLE = [
    "データ活用の取り組みは、多くの企業でここ数年のうちに大きく広がりました。",
    "かつては一部の専門家だけが扱っていたデータも、今では営業や企画の担当者が日常的に使うようになっています。",
    "しかし、データを集めるだけでは、成果にはつながりません。",
    "大切なのは、集めたデータを誰がどのように使い、どんな判断に生かすのかを、最初に決めておくことです。",
    "たとえば、問い合わせの記録を分析すれば、お客様がどこでつまずいているのかが見えてきます。",
    "その結果をもとに、案内のページを改善したり、よくある質問をまとめたりすることができます。",
    "こうした小さな改善を積み重ねることで、問い合わせの件数は少しずつ減っていきます。",
    "一方で、データの扱いには注意も必要です。",
    "個人に関わる情報は、利用の目的をはっきりさせたうえで、必要な範囲だけを使わなければなりません。",
    "また、誰がどのデータにアクセスできるのかを管理し、記録を残しておくことも欠かせません。",
    "技術の面では、データを一か所に集めて、同じ仕組みで管理する考え方が主流になりつつあります。",
    "部署ごとにばらばらに保管していると、同じ数字でも定義が違ってしまい、議論がかみ合わなくなるからです。",
    "共通の基盤を作ることで、担当者は数字の確認に時間を取られず、本来の仕事に集中できるようになります。",
    "最近では、生成AIを組み合わせて、文章で質問するだけで必要な集計が返ってくる仕組みも登場しています。",
    "便利な反面、答えが正しいかどうかを確かめる手順を、あらかじめ用意しておくことが重要です。",
    "最後に、データ活用は一度仕組みを作って終わりではありません。",
    "使う人の声を聞きながら、少しずつ形を変えていくことが、長く続く取り組みにつながります。",
    "今日の内容が、皆さんの職場で次の一歩を考えるきっかけになればうれしいです。",
    "ご清聴、ありがとうございました。",
]
NARR = "[calm, measured narration]"


def L(jid, params, n=1, **ev):
    p = {"seed": SEED}
    p.update(params)
    e = {"cer_ref": strip(p.get("text", "")), "windows": True}
    e.update(ev)
    return {"id": jid, "case": jid.split("__")[0], "variant": jid.split("__")[-1], "params": p, "n": n, "eval": e}


def long_jobs():
    j = []
    full = "".join(ARTICLE)
    # predicted length of growing prefixes: how much text fits in 60 s
    acc = ""
    for k, s in enumerate(ARTICLE):
        acc += s
        j.append({"id": f"long_predict__first{k + 1:02d}", "type": "predict", "case": "long_predict",
                  "variant": f"{k + 1}", "params": {"text": NARR + acc, "ref_wav": "@ref_main"}})
    # one request near 60 s (the first 8 sentences are about 55-60 s; checked by the predictions above)
    t60 = NARR + "".join(ARTICLE[:8])
    j.append(L("long_single__60s_ref", {"text": t60, "ref_wav": "@ref_main"}, n=2, sim_to="ref_main"))
    j.append(L("long_single__60s_novoice", {"text": t60}, n=2))
    j.append(L("long_single__60s_tags_repeated", {"text": NARR + "".join(
        (s + ("[pause]" if k in (2, 5) else "")) for k, s in enumerate(ARTICLE[:8])), "ref_wav": "@ref_main"}, n=2))
    # over the limit: 12 sentences (~90 s predicted) in one request
    j.append(L("long_single__over60s", {"text": NARR + "".join(ARTICLE[:12]), "ref_wav": "@ref_main"}, n=1))
    # far over the token limit (1024 tokens): expect an error
    j.append(L("long_single__over_token_limit", {"text": NARR + full * 3, "ref_wav": "@ref_main"}, n=1)
             | {"expect_error": True, "predict": False})
    # whole article (~2.5 min) in pieces
    common = {"ref_wav": "@ref_main"}
    j.append({"id": "long_split__cont_ref_30s", "type": "chain", "case": "long_split", "variant": "continuation+ref, 30s",
              "sentences": [NARR + ARTICLE[0]] + ARTICLE[1:], "max_piece_sec": 30, "continuation": True,
              "params": common, "eval": {"sim_to": "ref_main"}})
    j.append({"id": "long_split__cont_ref_15s", "type": "chain", "case": "long_split", "variant": "continuation+ref, 15s",
              "sentences": [NARR + ARTICLE[0]] + ARTICLE[1:], "max_piece_sec": 15, "continuation": True,
              "params": common, "eval": {"sim_to": "ref_main"}})
    j.append({"id": "long_split__indep_ref_30s", "type": "chain", "case": "long_split",
              "variant": "independent+ref (tag repeated), 30s", "sentences": ARTICLE, "max_piece_sec": 30,
              "continuation": False, "repeat_tag": NARR, "params": common, "eval": {"sim_to": "ref_main"}})
    j.append({"id": "long_split__indep_ref_notag_30s", "type": "chain", "case": "long_split",
              "variant": "independent+ref (tag only first), 30s", "sentences": [NARR + ARTICLE[0]] + ARTICLE[1:],
              "max_piece_sec": 30, "continuation": False, "params": common, "eval": {"sim_to": "ref_main"}})
    j.append({"id": "long_split__cont_noref_30s", "type": "chain", "case": "long_split",
              "variant": "continuation only (no ref), 30s", "sentences": [NARR + ARTICLE[0]] + ARTICLE[1:],
              "max_piece_sec": 30, "continuation": True, "params": {}, "eval": {}})
    j.append({"id": "long_split__indep_noref_30s", "type": "chain", "case": "long_split",
              "variant": "independent, no voice source, 30s", "sentences": ARTICLE, "max_piece_sec": 30,
              "continuation": False, "repeat_tag": NARR, "params": {}, "eval": {}})
    # continuation feature on its own
    a_text = "[calm, reflective]あの日のことは、今でもよく覚えています。"
    j.append(L("cont_base__prefix", {"text": a_text, "ref_wav": "@ref_main", "seed": 31}, n=1) | {"save_as": "cA"})
    b_text = "駅のホームで、[soft inhalation]彼女は何も言わずに手を振っていました。"
    j.append(L("cont__basic", {"text": b_text, "continuation_wav": "@cA", "original_text": a_text}, n=3,
               sim_to="cA"))
    j.append(L("cont__basic_plus_ref", {"text": b_text, "continuation_wav": "@cA", "original_text": a_text,
                                        "ref_wav": "@ref_main"}, n=3, sim_to="cA"))
    j.append(L("cont__ref_only_no_cont", {"text": "[calm, reflective]" + b_text, "ref_wav": "@ref_main"}, n=3,
               sim_to="cA"))
    j.append(L("cont__new_text_with_tag", {"text": "[calm, reflective]" + b_text, "continuation_wav": "@cA",
                                           "original_text": a_text}, n=3, sim_to="cA"))
    j.append(L("cont__new_text_with_pause", {"text": "[pause]" + b_text, "continuation_wav": "@cA",
                                             "original_text": a_text}, n=3, sim_to="cA"))
    # mid-sentence join: transcript ends with 、 and the new text finishes the sentence
    a2 = "[calm, matter-of-fact]今回の調査では、三つの点が明らかになりましたが、"
    j.append(L("cont_base__prefix_mid", {"text": a2, "ref_wav": "@ref_main", "seed": 32}, n=1) | {"save_as": "cA2"})
    j.append(L("cont__mid_sentence", {"text": "最も重要なのは、利用者の多くが夜間に集中しているという点です。",
                                      "continuation_wav": "@cA2", "original_text": a2}, n=3, sim_to="cA2"))
    # wrong transcript (does not match the audio)
    j.append(L("cont__wrong_transcript", {"text": b_text, "continuation_wav": "@cA",
                                          "original_text": "[calm, reflective]明日の天気は晴れのち曇りでしょう。"}, n=3,
               sim_to="cA"))
    # delivery change inside a continuation
    j.append(L("cont__delivery_change", {"text": "[tearful, trembling]でも、あれが最後になるなんて、思ってもいなかった。",
                                         "continuation_wav": "@cA", "original_text": a_text}, n=3, sim_to="cA"))
    # continuation of a different speaker's audio while giving ref_main: who wins?
    j.append(L("cont_base__prefix_male", {"text": a_text, "ref_wav": "@ref_male", "seed": 33}, n=1)
             | {"save_as": "cM"})
    j.append(L("cont__other_speaker_vs_ref", {"text": b_text, "continuation_wav": "@cM", "original_text": a_text,
                                              "ref_wav": "@ref_main"}, n=3, sim_to="ref_main", sim_to2="ref_male"))
    j.append(L("cont__other_speaker_only", {"text": b_text, "continuation_wav": "@cM", "original_text": a_text}, n=3,
               sim_to="ref_main", sim_to2="ref_male"))
    # long existing audio (the 60 s output) + a new ~20 s part: the window is shared
    j.append(L("cont__after_60s", {"text": "".join(ARTICLE[8:11]), "continuation_wav": "@long60",
                                   "original_text": t60}, n=1, sim_to="ref_main"))
    # register the first 60 s output for the job above
    for x in j:
        if x["id"] == "long_single__60s_ref":
            x["save_as"] = "long60"
    order = [x for x in j if x["id"] != "cont__after_60s"] + [x for x in j if x["id"] == "cont__after_60s"]
    return order


# ============================================================================== parameters

HARD = [  # texts with risky readings (raw forms) for the text-guidance sweep
    ("今日はDatabricksの新機能を紹介します。", ["でーたぶりっくす"]),
    ("双方の認識に齟齬があります。", ["そご"]),
    ("財政が逼迫しています。", ["ひっぱく"]),
    ("損失と利益を相殺します。", ["そうさい"]),
    ("放出駅で待ち合わせます。", ["はなてん"]),
    ("ペンを3本ください。", ["さんぼん"]),
    ("開始は14:30です。", ["じゅーよじさんじゅっぷん", "じゅーよじさんじっぷん"]),
    ("AWSにデプロイします。", ["えーだぶりゅーえす"]),
    ("人気のない道を歩きました。", ["ひとけ"]),
    ("脆弱性が見つかりました。", ["ぜいじゃくせい"]),
]
P_TEXTS = [
    "[calm, matter-of-fact]本日の会議では、来期の予算と人員計画について確認します。",
    "[cheerful, animated]ついに完成しました!皆さんのおかげです、本当にありがとうございます。",
    "<soft>[gentle, breathy]大丈夫だよ。[soft inhalation]ゆっくりでいいから、話してみて。</soft>",
    "[serious, dramatic narration]扉の向こうから、足音が近づいてくる。[long pause]一歩、また一歩。",
]


def P(jid, params, n=N, **ev):
    p = {"seed": SEED}
    p.update(params)
    e = {"cer_ref": strip(p["text"])}
    e.update(ev)
    return {"id": jid, "case": jid.split("__")[0], "variant": jid.split("__")[-1], "params": p, "n": n, "eval": e}


def params_jobs():
    j = []
    for s in (1.0, 2.0, 3.0, 4.0, 5.0, 6.0):
        for k, (t, exp) in enumerate(HARD):
            j.append(P(f"par_cfg_text_{s:g}__h{k}", {"text": t, "ref_wav": "@ref_main", "cfg_scale_text": s},
                       expect=exp))
    for s in (3.0, 5.0, 7.0, 9.0):
        for k, t in enumerate(P_TEXTS[1:], 1):
            j.append(P(f"par_cfg_tag_{s:g}__t{k}", {"text": t, "ref_wav": "@ref_main", "cfg_scale_tag": s}))
    for s in (1.0, 3.0, 5.0):
        j.append(P(f"par_cfg_voice_{s:g}__male", {"text": P_TEXTS[0], "voice_caption": "低めの落ち着いた大人の男性の声。",
                                                  "cfg_scale_voice": s}))
    for d in (0.8, 0.9, 1.0, 1.1, 1.2):
        for k, t in enumerate(P_TEXTS[:2]):
            j.append(P(f"par_duration_scale_{d:g}__t{k}", {"text": t, "ref_wav": "@ref_main", "duration_scale": d}))
    for st in (8, 16, 24, 40, 60):
        for k, t in enumerate(P_TEXTS):
            j.append(P(f"par_steps_{st}__t{k}", {"text": t, "ref_wav": "@ref_main", "num_steps": st}))
    for ss in (2.0, 4.0, 8.0):
        j.append(P(f"par_seconds_{ss:g}__t0", {"text": P_TEXTS[0], "ref_wav": "@ref_main", "seconds": ss}))
    for nc in (1, 4, 8):
        j.append(P(f"par_candidates_{nc}__t0", {"text": P_TEXTS[0], "ref_wav": "@ref_main"}, n=nc))
    j.append(P("par_seed_repeat__a", {"text": P_TEXTS[1], "ref_wav": "@ref_main", "seed": 777}, n=1))
    j.append(P("par_seed_repeat__b", {"text": P_TEXTS[1], "ref_wav": "@ref_main", "seed": 777}, n=1))
    j.append(P("par_sway__t1", {"text": P_TEXTS[1], "ref_wav": "@ref_main", "t_schedule_mode": "sway"}))
    # predicted vs actual length: 24 texts of different length and kind
    import itertools
    pool = [t for t in itertools.chain(P_TEXTS, X_TEXTS)]
    from_article = ["".join(ARTICLE[i:i + n]) for i, n in ((0, 1), (1, 2), (3, 3), (6, 4), (10, 5), (2, 6))]
    for k, t in enumerate(pool + [NARR + a for a in from_article]):
        j.append(P(f"par_predict_vs_actual__{k:02d}", {"text": t, "ref_wav": "@ref_main"}, n=1))
    # precision and the MeanFlow model (last: they load other runtimes)
    for k, t in enumerate(P_TEXTS):
        j.append(P(f"par_bf16__t{k}", {"text": t, "ref_wav": "@ref_main"}) | {"precision": "bf16"})
    for k, (t, exp) in enumerate(HARD[:5]):
        j.append(P(f"par_bf16_read__h{k}", {"text": t, "ref_wav": "@ref_main"}, expect=exp) | {"precision": "bf16"})
    for k, t in enumerate(P_TEXTS):
        j.append(P(f"par_mf__t{k}", {"text": t, "ref_wav": "@ref_main"}) | {"model": "mf"})
    for k, (t, exp) in enumerate(HARD[:5]):
        j.append(P(f"par_mf_read__h{k}", {"text": t, "ref_wav": "@ref_main"}, expect=exp) | {"model": "mf"})
    j.append(P("par_mf_error__voice_caption", {"text": P_TEXTS[0], "voice_caption": "男性の声。"}, n=1)
             | {"model": "mf", "expect_error": True})
    j.append(P("par_mf_style__t1", {"text": P_TEXTS[1], "ref_wav": "@ref_main",
                                    "style_caption": "明るく元気な話し方。"}) | {"model": "mf"})
    # split_rare_tokens (opt-in, tuned on v4.1, not evaluated on v5 upstream): raw hard words, on vs off
    hard_raw = [(c["variants"]["raw"], c["expect"]) for c in KANJI + NAMES + HETERONYMS]
    for k, (t, exp) in enumerate(hard_raw + HARD):
        j.append(P(f"par_split_on__r{k:02d}", {"text": t, "ref_wav": "@ref_main"}, expect=exp) | {"model": "rf_split"})
        j.append(P(f"par_split_off__r{k:02d}", {"text": t, "ref_wav": "@ref_main"}, expect=exp))
    # reference runs at the same settings for the comparisons above
    for k, (t, exp) in enumerate(HARD[:5]):
        j.append(P(f"par_fp32_read__h{k}", {"text": t, "ref_wav": "@ref_main"}, expect=exp))
    # run the fp32 jobs first, then bf16, then MeanFlow (each model is loaded once)
    rank = {"fp32": 0, "bf16": 1}
    mrank = {"rf": 0, "rf_split": 2, "mf": 3}
    return sorted(j, key=lambda x: (mrank[x.get("model", "rf")], rank.get(x.get("precision", "fp32"), 0)))


# ============================================================================== round 2: verify the rules

def verify_jobs():
    """Every raw input of round 1 through the preprocessor, plus the notations round 1 left open."""
    import sys, os
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    import irodori_text_prep as prep
    j = []
    allc = ENGLISH + UNITS + NUMBERS + SYMBOLS + KANJI + HETERONYMS + NAMES
    for c in allc:
        raw = list(c["variants"].values())[0]
        out, notes = prep.prepare(raw)
        ev = {k: c[k] for k in ("expect", "surf", "must_not", "expect_all") if c.get(k)}
        if out != raw:
            j.append({"id": f"v2_prep_{c['cid']}__prepared", "case": c["cid"], "variant": "prepared", "n": N,
                      "params": {"text": out, "ref_wav": "@ref_main", "seed": SEED}, "eval": ev, "notes": notes})
        # same raw text with stronger text guidance (round 1: hard words were read better at 4-6)
        j.append({"id": f"v2_cfg4_{c['cid']}__raw", "case": c["cid"], "variant": "raw_cfg_text4", "n": N,
                  "params": {"text": raw, "ref_wav": "@ref_main", "seed": SEED, "cfg_scale_text": 4.0}, "eval": ev})
    extra = [
        R("x_version", "型番・バージョン", {"digit": "バージョン5をリリースしました。", "kana": "バージョンごをリリースしました。",
                                     "english": "バージョン・ファイブをリリースしました。", "kanji": "第5版をリリースしました。"},
          ["ばーじょんご", "ばーじょんふぁいぶ", "だいごはん"]),
        R("x_chatgpt", "固有名詞(英字)", {"dots": "チャット・ジー・ピー・ティーに質問します。",
                                     "plain": "チャットジーピーティーに質問します。",
                                     "space": "チャット ジーピーティーに質問します。"}, ["ちゃっとじーぴーてぃー"]),
        R("x_gpt4o", "型番・バージョン", {"dots": "ジー・ピー・ティー・フォー・オーで要約します。",
                                    "plain": "ジーピーティーフォーオーで要約します。"}, ["じーぴーてぃーふぉーおー"]),
        R("x_todoroki", "地名・人名", {"kata": "トドロキのスタジアムに向かいます。", "hira": "とどろきのスタジアムに向かいます。"},
          ["とどろき"]),
        R("x_yoji", "助数詞", {"digit": "4時に会いましょう。", "kana": "よじに会いましょう。"}, ["よじ"]),
        R("x_happun", "助数詞", {"digit": "8分後に始まります。", "kana": "はっぷん後に始まります。"}, ["はっぷん"]),
        R("x_ppon", "助数詞", {"kana": "ろっぽんのボトルがあります。", "kanji_kana": "六ぽんのボトルがあります。"}, ["ろっぽん"]),
        R("x_ippiki", "助数詞", {"kana": "猫がいっぴきいます。"}, ["いっぴき"]),
        R("x_allhira", "表記", {"mixed": "今日は朝から雨が降っていますが、午後には晴れる見込みです。",
                              "hira": "きょうはあさからあめがふっていますが、ごごにははれるみこみです。",
                              "kata": "キョウハアサカラアメガフッテイマスガ、ゴゴニハハレルミコミデス。"},
          ["きょうわあさからあめがふっていますが"]),
        R("x_en_long", "英単語・英文", {"latin": "Our new search feature helps you find the right document in seconds.",
                                    "kata": "アワー・ニュー・サーチ・フィーチャー・ヘルプス・ユー・ファインド・ザ・ライト・ドキュメント・イン・セカンズ。",
                                    "ja": "新しい検索機能を使えば、必要な資料を数秒で見つけられます。"},
          ["さーち", "けんさく"], ["search", "サーチ", "検索"]),
    ]
    j += reading_jobs(extra, "v2x")
    # whole sentences: CER for the hiragana / katakana / English variants
    for x in j:
        if x["case"] in ("x_allhira", "x_en_long"):
            x["eval"]["cer_ref"] = {"x_allhira": "今日は朝から雨が降っていますが、午後には晴れる見込みです。",
                                    "x_en_long": x["params"]["text"]}[x["case"]]
    return j


# ============================================================================== round 3: fixing continuation

def long2_jobs():
    """Round 1: continuation pieces began with ~1 s of silence and lost their last words (the next piece then said
    them). Try a longer duration for continuation pieces, and sentence-by-sentence continuation."""
    j = []
    first = [NARR + ARTICLE[0]] + ARTICLE[1:]
    common = {"ref_wav": "@ref_main"}
    for ds in (1.15, 1.3):
        j.append({"id": f"long2_cont30_ds{ds:g}", "type": "chain", "case": "long2_cont30",
                  "variant": f"continuation+ref, 30s, duration_scale {ds:g}", "sentences": first, "max_piece_sec": 30,
                  "continuation": True, "cont_duration_scale": ds, "params": common, "eval": {}})
    # one sentence per request
    j.append({"id": "long2_sent_indep", "type": "chain", "case": "long2_sent", "variant": "sentence, independent+ref",
              "pieces": [NARR + s for s in ARTICLE], "continuation": False, "params": common, "eval": {}})
    for ds in (1.0, 1.15):
        j.append({"id": f"long2_sent_cont_ds{ds:g}", "type": "chain", "case": "long2_sent",
                  "variant": f"sentence, continuation+ref, duration_scale {ds:g}", "pieces": first,
                  "continuation": True, "cont_duration_scale": ds if ds != 1.0 else None, "params": common, "eval": {}})
    # the short continuation tests again with a longer duration
    a_text = "[calm, reflective]あの日のことは、今でもよく覚えています。"
    b_text = "駅のホームで、[soft inhalation]彼女は何も言わずに手を振っていました。"
    j.append({"id": "cont2_base__prefix", "params": {"text": a_text, "ref_wav": "@ref_main", "seed": 31}, "n": 1,
              "save_as": "cA", "eval": {"cer_ref": strip(a_text)}})
    for ds in (1.0, 1.15, 1.3):
        j.append({"id": f"cont2__ds{ds:g}", "case": "cont2", "variant": f"duration_scale {ds:g}", "n": 4,
                  "params": {"text": b_text, "continuation_wav": "@cA", "original_text": a_text, "ref_wav": "@ref_main",
                             "duration_scale": ds, "seed": SEED}, "eval": {"cer_ref": strip(b_text), "sim_to": "cA"}})
    return j


# ============================================================================== which reading was spoken (Whisper scoring)

# The hiragana ASR was trained on labels made by a kanji->kana converter (pykakasi), which writes 6本 as ろくほん and
# 1匹 as いちひき; it then hears those readings even in audio that says ろっぽん. So for ambiguous readings we ask
# Whisper large-v3 which hiragana transcript is more likely for the audio. "controls" are generated from text that
# spells one reading out, to check that the scoring tells the readings apart.
RESCORE = [
    # (item, [hiragana alternatives, first = correct], job ids (prefix match, all candidates), control texts)
    ("6本", ["ろっぽんのぼとるがあります", "ろくほんのぼとるがあります"],
     ["rA_nm_ppon__digits", "rA_nm_ppon__kanji", "v2x_x_ppon__kana", "v2x_x_ppon__kanji_kana", "v2_prep_nm_ppon"],
     ["ろっぽんのボトルがあります。", "ろくほんのボトルがあります。"]),
    ("1匹", ["ねこがいっぴきいます", "ねこがいちひきいます"],
     ["rA_nm_hiki__digits", "rA_nm_hiki__kanji", "v2x_x_ippiki__kana", "v2_prep_nm_hiki"],
     ["猫がいっぴきいます。", "猫がいちひきいます。"]),
    ("8分", ["はっぷんごにはじまります", "はちふんごにはじまります", "はちぶんごにはじまります"],
     ["rA_nm_fun__digits", "rA_nm_fun__kanji", "v2x_x_happun__digit", "v2x_x_happun__kana"],
     ["はっぷん後に始まります。", "はちふん後に始まります。"]),
    ("4時", ["よじにあいましょう", "よときにあいましょう", "よんじにあいましょう"],
     ["rA_nm_ji__digits", "rA_nm_ji__kanji", "v2x_x_yoji__digit", "v2x_x_yoji__kana"],
     ["よじに会いましょう。", "よときに会いましょう。"]),
    ("14時30分", ["かいしはじゅうよじさんじゅっぷんです", "かいしはじゅうよんじさんじゅっぷんです",
                 "かいしはじゅうよときさんじゅっぷんです"],
     ["rA_nm_time__kanji", "v2_prep_nm_time"], ["開始はじゅうよじさんじゅっぷんです。", "開始はじゅうよときさんじゅっぷんです。"]),
    ("1人", ["ひとりでさんかします", "いちにんでさんかします"], ["rA_nm_nin__digits", "rA_nm_nin__kanji"],
     ["ひとりで参加します。", "いちにんで参加します。"]),
    ("3本", ["ぺんをさんぼんください", "ぺんをさんほんください"], ["rA_nm_hon__digits", "rA_nm_hon__kanji"],
     ["ペンをさんぼんください。", "ペンをさんほんください。"]),
    ("何本", ["えんぴつはなんぼんありますか", "えんぴつはなにほんありますか", "えんぴつはなにぼんありますか"],
     ["rB_ht_nanbon__raw", "rB_ht_nanbon__hira", "v2_cfg4_ht_nanbon"], ["鉛筆はなんぼんありますか。", "鉛筆はなにほんありますか。"]),
    ("開く(あく)", ["どあがあくおとがしました", "どあがひらくおとがしました"], ["rB_ht_aku__raw", "rB_ht_aku__hira"],
     []),
    ("今日(こんにち)", ["こんにちのしゃかいでは、たようせいがじゅうしされます", "きょうのしゃかいでは、たようせいがじゅうしされます"],
     ["rB_ht_konnichi__raw", "rB_ht_konnichi__hira"], []),
    ("今日(きょう)", ["きょうはあさからあめがふっています", "こんにちはあさからあめがふっています"], ["rB_ht_kyou__raw"], []),
    ("定款", ["ていかんをへんこうします", "へいかんをへんこうします", "じょうかんをへんこうします"],
     ["rB_kj_teikan__raw", "rB_kj_teikan__hira", "rB_kj_teikan__kata"], []),
    ("放出駅", ["はなてんえきでまちあわせます", "ほうしゅつえきでまちあわせます"],
     ["rB_pn_hanaten__raw", "rB_pn_hanaten__kata", "v2_prep_pn_hanaten"], []),
    ("嚥下", ["えんげきのうをひょうかします", "えんがきのうをひょうかします"], ["rB_kj_enge__raw", "v2_prep_kj_enge"], []),
    ("出納", ["すいとうきろくをかくにんします", "しゅっとうきろくをかくにんします", "しゅつのうきろくをかくにんします"],
     ["rB_kj_suitou__raw", "v2_prep_kj_suitou"], []),
    ("凡例", ["はんれいをさんしょうしてください", "ぼんれいをさんしょうしてください"], ["rB_kj_hanrei__raw", "v2_prep_kj_hanrei"],
     []),
    ("小鳥遊", ["たんとうはたかなしさんです", "たんとうはことりあそびさんです"], ["rB_pn_takanashi__raw"], []),
    ("等々力", ["とどろきのすたじあむにむかいます", "とうとろきのすたじあむにむかいます"],
     ["rB_pn_todoroki__raw", "v2x_x_todoroki__kata", "v2x_x_todoroki__hira"], []),
    ("1日(ついたち)", ["しがつついたちからしこうされます", "しがついちにちからしこうされます"],
     ["rA_nm_day1__digits", "rA_nm_day1__kanji"], []),
    ("20日", ["はつかはやすみです", "にじゅうにちはやすみです"], ["rA_nm_hatsuka__digits", "rA_nm_hatsuka__kanji"], []),
    ("バージョン5", ["ばーじょんごをりりーすしました", "ばーじょんふぁいぶをりりーすしました"],
     ["v2x_x_version__digit", "v2x_x_version__kana"], []),
    ("ChatGPT", ["ちゃっとじーぴーてぃーにしつもんします", "ちゃっとじーぴーぴーにしつもんします",
                 "ちゃっとじーてぃーてぃーにしつもんします"],
     ["v2x_x_chatgpt__dots", "v2x_x_chatgpt__plain", "v2x_x_chatgpt__space"], []),
    ("GPT-4o", ["じーぴーてぃーふぉーおーでようやくします", "じーぴーぴーふぉーおーでようやくします"],
     ["v2x_x_gpt4o__dots", "v2x_x_gpt4o__plain", "rA_ver_gpt4o__latin"], []),
]


# ============================================================================== emotions with a given reference voice

EMOTIONS = [
    ("01_normal", "[calm, matter-of-fact]本日のセキュリティ点検の結果をお伝えします。大きな問題は見つかりませんでした。", False),
    ("02_laughing", "[laughing]あははは![laughing through speech]いやあ、まさかそんな理由だったとはね。[soft breathy chuckle][amused, smiling tone]……はあ、笑った。", True),
    ("03_joy", "[cheerful, energetic]やった!監査、一発で通ったぞ![breathy chuckle]みんな、本当によくやってくれた。", True),
    ("04_shouting", "[furious, shouting]<forceful>ふざけるな!</forceful>[sharp inhale]<forceful>誰の権限でこのエージェントを本番につないだんだ!</forceful>", True),
    ("05_angry_low", "[low, menacing]……もう一度だけ聞く。[pause]誰の権限で、動かしたんだ。", True),
    ("06_sad", "[tearful, trembling]すまない……[shaky inhale]私が、もっと早く気づいていれば……", True),
    ("07_relaxed", "[relaxed, conversational]まあ、今日くらいはのんびりしようか。[soft breathy chuckle]たまにはね。", False),
]


def emotions_jobs():
    j = []
    for name, text, strong in EMOTIONS:
        base = {"text": text, "ref_wav": "@security_ref", "seed": 2026}
        ev = {"cer_ref": strip(text), "sim_to": "ref_copy"}
        j.append({"id": f"emo_{name}__spk5", "case": name, "variant": "cfg_scale_speaker 5 (default)", "n": 4,
                  "params": dict(base), "eval": ev})
        if strong:
            j.append({"id": f"emo_{name}__spk3", "case": name, "variant": "cfg_scale_speaker 3", "n": 4,
                      "params": dict(base, cfg_scale_speaker=3.0), "eval": ev})
    j.append({"id": "emo_04_shouting__spk3_style", "case": "04_shouting", "variant": "cfg_scale_speaker 3 + Style caption",
              "n": 4, "params": {"text": EMOTIONS[3][1], "ref_wav": "@security_ref", "seed": 2026, "cfg_scale_speaker": 3.0,
                                 "style_caption": "激しく怒鳴る。大きな声で、力強く、早口に詰め寄る。"},
              "eval": {"cer_ref": strip(EMOTIONS[3][1]), "sim_to": "ref_copy"}})
    return [{"id": "emo_00_reference", "op": "crop", "src": "security_ref", "start": 0, "dur": 30, "save_as": "ref_copy"}] + j


# ============================================================================== groups

def jobs(group):
    if group == "readA":
        return reading_jobs(ENGLISH, "rA") + reading_jobs(UNITS, "rA") + reading_jobs(NUMBERS, "rA")
    if group == "readB":
        return (reading_jobs(SYMBOLS, "rB") + reading_jobs(KANJI, "rB") + reading_jobs(HETERONYMS, "rB")
                + reading_jobs(NAMES, "rB"))
    if group == "tags":
        return tags_jobs()
    if group == "verify":
        return verify_jobs()
    if group == "long2":
        return long2_jobs()
    if group == "emotions":
        return emotions_jobs()
    if group == "voice":
        return voice_jobs()
    if group == "long":
        return long_jobs()
    if group in ("params", "params2"):
        p2 = ("par_split_", "par_bf16", "par_mf", "par_fp32_read")
        return [x for x in params_jobs() if x["id"].startswith(p2) == (group == "params2")]
    raise ValueError(group)
