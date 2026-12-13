---
title: "日本語TTS Irodori-TTS v5をDatabricksのサーバーレスGPUで動かしてみた"
emoji: "🧪"
type: "tech"
topics: ["databricks", "tts", "irodoritts", "python", "音声合成"]
published: false
---

この記事は個人の検証結果であり、所属組織の公式見解やサポートを示すものではありません。

## はじめに

2026年12月に、日本語 TTS の Irodori-TTS が v5 になりました。話者は「Voice caption」という文章か参照音声で決め、話し方は「Style caption」で決めます。さらに、文中に `[soft breathy giggle]` のようなタグを書いて、その場所だけの表現も変えられます。

ライセンスは MIT です。日本語の音声エージェントやナレーション生成の部品として使えそうなので、Databricks で動くかを確かめました。この記事でわかるのは次の 3 点です。

- AI Runtime（サーバーレス GPU）の A10 1 枚で、どのくらいの速さで合成できるか
- 最新の Databricks AI 環境に、何を足せば動くか
- 参照音声 1 本から、普通・笑い・怒鳴りなどの感情をどこまで演じ分けられるか

## Irodori-TTS v5 の概要

公式の [Model Card](https://huggingface.co/Aratako/Irodori-TTS-v5-Small) によると、v5-Small は約 1.19B パラメータの Rectified Flow Diffusion Transformer です。テキスト、参照音声、Voice caption、Style caption、直前の音声（continuation）の 5 つを条件にでき、1 回で最大 60 秒の音声を 48kHz で出力します。テキストと caption のエンコーダには、日本語の ModernBERT を微調整したものが使われています。

v4 からは、caption が「誰が話すか」と「どう話すか」の 2 つに分かれました。絵文字による制御はなくなり、`[...]` 形式の自由なタグと、`<whisper>...</whisper>` のような範囲指定のタグに置き換わっています。生成した音声には、SilentCipher による聞こえない透かしが入ります。

ここまでは開発者の説明です。第三者による品質評価は、調べた範囲では見つかりませんでした。

## 検証環境

| 項目 | 内容 |
|---|---|
| 日付 | 2026-12-10 |
| GPU | AI Runtime: NVIDIA A10G x1（`GPU_1xA10`） |
| 環境 | Databricks AI 環境 `databricks_ai_v6`（torch 2.11.0+cu130） |
| モデル | `Aratako/Irodori-TTS-v5-Small` @ `3cb234a8`、コード @ `8761685d`（感情の検証のみ `671c62b0`） |
| 精度 | fp32 |

最新の AI 環境には、torch、torchaudio、MLflow、databricks-sdk などが最初から入っています。今回 torch と CUDA 周りは一切入れ替えていません。足したのは次のものだけです。

- `transformers==5.27.0`（上流が 5.12.1 以上を要求し、AI v6 は 5.8.1 のため）
- codec の `dacvae` と透かしの `silentcipher`、その依存の `descript-audiotools`（いずれも `--no-deps`）
- `tensorboard==2.20.0` と、audiotools が import 時に読み込む小さなパッケージ群

torch を入れ替えないので、依存関係の衝突で何時間も悩むことはありませんでした。torch のバージョンを固定する constraints を付けて pip を走らせるだけで済みます。

## AI Runtime で動かす

ジョブは YAML 1 つで定義します。`environment.version` を書き忘れると Standard 環境になるので、明示しておきます。

```yaml
compute:
  num_accelerators: 1
  accelerator_type: GPU_1xA10
environment:
  version: databricks_ai_v6
command: |
  bash "$CODE_SOURCE_PATH/common/install.sh"
  python "$CODE_SOURCE_PATH/air/infer.py"
```

推論は上流の `InferenceRuntime` を直接呼びます。

```python
from irodori_tts.inference_runtime import InferenceRuntime, RuntimeKey, SamplingRequest

rt = InferenceRuntime.from_key(RuntimeKey(checkpoint=ckpt, model_device="cuda", codec_repo=codec_pth,
                                          codec_device="cuda"))
res = rt.synthesize(SamplingRequest(
    text="[calm, measured narration]本日は、新しいデータ基盤の導入について説明します。",
    voice_caption="落ち着いた響きの、澄んだ声の大人の女性。",
    style_caption="落ち着いたナレーション。一定のペースで、明瞭に話す。",
    seed=1234))
```

スモークテストは 5 種類です。Voice caption による声の設計、Style caption とタグ、英語の caption、1 件目の出力を参照音声にした声のクローン、1 件目の続きを話す continuation です。出力を Whisper（`openai/whisper-large-v3-turbo`）で書き起こし、原文との文字誤り率（CER）を見ました。

| テスト | 音声長 | 合成時間 | RTF | CER |
|---|---|---|---|---|
| Voice caption で声を設計 | 5.52 秒 | 1.59 秒 | 0.29 | 0.0 |
| Style caption とタグ | 4.16 秒 | 1.36 秒 | 0.33 | 0.0 |
| 英語の caption | 4.44 秒 | 1.47 秒 | 0.33 | 0.0 |
| 声のクローン | 4.84 秒 | 1.46 秒 | 0.30 | 0.0 |
| continuation | 2.96 秒 | 1.38 秒 | 0.47 | 0.0 |

5 件とも書き起こしは原文と一致しました。ただし CER は「読み間違いがないか」の目安にすぎません。声質や感情表現が指示どおりかは、自分の耳で確かめてください。GPU メモリのピークは約 7.4 GB で、A10 の 24 GB には十分な余裕があります。

## ハマりどころと回避策

### tensorboard と protobuf
codec の dacvae が読み込む descript-audiotools は、import した時点で `torch.utils.tensorboard` を使います。最新の tensorboard を入れると、今度は「protobuf の生成コード 6.33.6 に対して実行環境が 6.33.5 で古い」というエラーで止まりました。AI v6 の protobuf を上げると MLflow や databricks-sdk に影響しかねないので、tensorboard を 2.20.0 に固定して回避しました。

### torchaudio が TorchCodec を要求する
声のクローンと continuation だけが `TorchCodec is required` で失敗しました。torchaudio 2.11 はファイルの読み込みを TorchCodec に任せるためです。上流のコードには soundfile へのフォールバックがありますが、`RuntimeError` のときしか発動しません。TorchCodec と FFmpeg を足す代わりに、ラッパー側で `ImportError` を `RuntimeError` に読み替えて、上流のフォールバックを効かせました。

### Hugging Face の匿名ダウンロード上限
検証中、AI Runtime のログに「この IP から未ログインで大量にダウンロードされているので、上限に達すると制限する」という警告が出ました。サーバーレス GPU の送信元 IP はほかの利用者と共有されることがあるので、トークンなしのダウンロードはいつ制限されてもおかしくありません。

そこで、モデル・codec・透かしモデルを固定した版で一度だけ取得し、Unity Catalog の Volume に置くようにしました。2 回目以降のジョブは Volume から展開し、`HF_HUB_OFFLINE=1` で読み込みます。Hub に一切アクセスしないので、制限を気にせず何十回でもジョブを回せます。透かしの SilentCipher は、実行時に Hub から自分のモデルを取りに行くので、キャッシュから漏れやすい点に注意が必要です。

## 参照音声 1 本で感情を演じ分ける

声のクローンは、参照音声の声質だけでなく話し方も引き継ぎます。では、落ち着いた声の参照音声から、笑い声や怒鳴り声まで作れるでしょうか。デモ用に用意した架空の人物（50 代の男性会社員という設定）の、落ち着いた声の約 7 秒の見本を参照音声にして試しました。

生成した音声は、動画にまとめました。この章の表と同じ順番で、参照音声、7 つの感情、怒鳴りの聴き比べを流しています。

@[youtube](pk6t6tO-Wx4)

### 書き方

感情は、本文の先頭と途中に書くタグで指定しました。Voice caption は参照音声と同時に使えないので、声質は参照音声に任せ、話し方はタグで変えます。

| 感情 | 本文 |
|---|---|
| 普通 | `[calm, matter-of-fact]本日のセキュリティ点検の結果をお伝えします。大きな問題は見つかりませんでした。` |
| 笑い | `[laughing]あははは![laughing through speech]いやあ、まさかそんな理由だったとはね。[soft breathy chuckle][amused, smiling tone]……はあ、笑った。` |
| 喜び | `[cheerful, energetic]やった!監査、一発で通ったぞ![breathy chuckle]みんな、本当によくやってくれた。` |
| 怒鳴り | `[furious, shouting]<forceful>ふざけるな!</forceful>[sharp inhale]<forceful>誰の権限でこのエージェントを本番につないだんだ!</forceful>` |
| 低く怒る | `[low, menacing]……もう一度だけ聞く。[pause]誰の権限で、動かしたんだ。` |
| 悲しみ | `[tearful, trembling]すまない……[shaky inhale]私が、もっと早く気づいていれば……` |
| くつろぎ | `[relaxed, conversational]まあ、今日くらいはのんびりしようか。[soft breathy chuckle]たまにはね。` |

感情の強いものは、参照音声に寄せる強さ `cfg_scale_speaker` を既定の 5 と、弱めの 3 の 2 通りで作りました。seed を固定して各 4 本ずつ、合計 52 本です。

### 結果

生成した音声について、声の高さ（基本周波数の中央値）、参照音声との声の似かた（WavLM の話者埋め込みのコサイン類似度）、書き起こしを測りました。参照音声の声の高さは約 118 Hz です。

| 感情 | 声の高さ | 声の似かた | 書き起こし |
|---|---|---|---|
| 普通 | 99〜105 Hz | 0.95〜0.97 | 原文どおり |
| 笑い | 150〜177 Hz | 0.95〜0.96 | 「あははは」「はは」と笑い声が入る |
| 喜び | 148〜163 Hz | 0.97〜0.98 | 原文どおり |
| 怒鳴り（既定の 5） | 181〜229 Hz | 0.95〜0.99 | 原文どおり |
| 怒鳴り（3） | 227〜299 Hz | 0.92〜0.97 | 原文どおり |
| 低く怒る | 107〜118 Hz | 約 0.97 | 原文どおり |
| 悲しみ | 205〜279 Hz | 0.90〜0.95 | 原文どおり |
| くつろぎ | 116〜143 Hz | 0.92〜0.95 | 原文どおり |

落ち着いた参照音声からでも、タグだけで声の高さや抑揚が数値ではっきり変わりました。怒鳴りでは声の高さが参照音声の 2 倍前後まで上がり、それでも声の似かたは 0.9 以上を保っています。気づいた点は次のとおりです。

- **激しい感情は `cfg_scale_speaker` を下げる:** 3 にすると参照音声の落ち着いた話し方に引っ張られにくくなり、怒鳴りがいちばん激しくなりました。その分、声の似かたは少し下がります。
- **怒鳴りに Style caption を足すと弱くなる:** 「激しく怒鳴る。大きな声で、力強く、早口に詰め寄る。」を足した版は、声の高さが 150〜177 Hz にとどまりました。タグだけのほうが強く出ます。
- **笑いは本数を多めに作る:** 4 本のうち 1 本は笑い声がほとんど入らず、声の高さも外れていました。笑い声の量は seed によってばらつくので、何本か作って選ぶのが確実です。
- **悲しみは声質が離れやすい:** 涙声で声が高く揺れるため、ほかの感情より参照音声から離れやすくなります。`cfg_scale_speaker` を 3 にすると、似かたは 0.84〜0.91 まで下がりました。
- **`[笑い]` のような日本語のタグは使わない:** 別の検証で、日本語で書いたタグは本文として読み上げられました。タグは英語で書きます。

声の大きさは、参照音声に合わせて出力の音量がそろう傾向があり、数値では比べられませんでした。怒鳴りの迫力は耳で確かめてください。

## 計測結果のまとめ

AI Runtime（A10G x1、fp32、`databricks_ai_v6`）で、30〜40 字の日本語 12 文を固定の caption と seed で合成しました。runtime は内部で呼び出しを直列化するため、並列度 N は「N 件を 1 回のバッチにまとめる」形で測っています。

| 1 バッチの件数 | req/s | レイテンシ p50 / p95 | RTFx | エラー率 |
|---|---|---|---|---|
| 1 | 0.59 | 1.42 / 1.44 秒 | 3.3 | 0 |
| 4 | 1.30 | 3.09 / 3.12 秒 | 7.1 | 0 |
| 16 | 1.41 | 11.32 / 11.32 秒 | 7.8 | 0 |

件数 1 の req/s と RTFx には、CER を測るための書き起こし時間も含まれます。バッチを 4 件にするとスループットは約 2 倍になり、16 件ではほとんど伸びませんでした。A10 では 4〜8 件あたりが目安になりそうです。12 文の書き起こし CER の平均は 1.9% でした。

## まとめ

Irodori-TTS v5-Small は、最新の Databricks AI 環境の A10 1 枚で、torch を入れ替えずに動きました。1 文あたり約 1.4 秒、リアルタイムの 3 倍以上の速さで合成でき、声の設計・クローン・continuation のどれも書き起こしは原文と一致しました。落ち着いた声の参照音声 1 本からでも、タグを書くだけで笑い・喜び・怒鳴り・悲しみまで演じ分けられます。

日本語の音声エージェントの読み上げや、資料のナレーション、デモ動画のキャラクターの声に向いていそうです。声のクローンを使うときは、本人の同意を得たうえで利用してください。

## 今後の TODO

- Model Serving のエンドポイントで公開し、REST から呼べるようにしてみたい
- 60 秒を超える長い文章を continuation でつなぐコツと、英字・数字・難読漢字の読みを直す前処理を、別の記事にまとめたい

## 参考リンク

### Irodori-TTS と関連モデル
- [Aratako/Irodori-TTS-v5-Small（Model Card）](https://huggingface.co/Aratako/Irodori-TTS-v5-Small)
- [Aratako/Irodori-TTS（推論コード、GitHub）](https://github.com/Aratako/Irodori-TTS)
- [Aratako/Semantic-DACVAE-Japanese-32dim（codec）](https://huggingface.co/Aratako/Semantic-DACVAE-Japanese-32dim)
- [facebookresearch/dacvae（codec のコード）](https://github.com/facebookresearch/dacvae)
- [SesameAILabs/silentcipher（透かし）](https://github.com/SesameAILabs/silentcipher)

### Databricks のドキュメント
- [AI Runtime](https://docs.databricks.com/aws/en/machine-learning/ai-runtime)
- [Use the Databricks CLI with AI Runtime（`databricks air run` と YAML）](https://docs.databricks.com/aws/en/machine-learning/ai-runtime/connecting/cli/)
- [Set up your AI Runtime environment（Standard と AI 環境）](https://docs.databricks.com/aws/en/machine-learning/ai-runtime/develop-workloads/environment)
- [AI Runtime environment version 6（同梱ライブラリの一覧）](https://docs.databricks.com/aws/en/release-notes/serverless/environment-version/six-gpu)
- [What are Unity Catalog volumes?](https://docs.databricks.com/aws/en/volumes/)

### 評価に使ったモデル
- [openai/whisper-large-v3-turbo（書き起こし）](https://huggingface.co/openai/whisper-large-v3-turbo)
- [microsoft/wavlm-base-plus-sv（声の似かた）](https://huggingface.co/microsoft/wavlm-base-plus-sv)
