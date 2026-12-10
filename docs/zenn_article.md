---
title: "日本語TTS Irodori-TTS v5をDatabricksのサーバーレスGPUで動かしてみた"
emoji: "🧪"
type: "tech"
topics: ["databricks", "tts", "irodoritts", "python", "mlflow"]
published: false
---

この記事は個人の検証結果であり、所属組織の公式見解やサポートを示すものではありません。

## はじめに

2026年12月に、日本語 TTS の Irodori-TTS が v5 になりました。話者は「Voice caption」という文章か参照音声で決め、話し方は「Style caption」で決めます。さらに、文中に `[soft breathy giggle]` のようなタグを書いて、その場所だけの表現も変えられます。

ライセンスは MIT です。日本語の音声エージェントやナレーション生成の部品として使えそうなので、Databricks で動くかを確かめました。この記事でわかるのは次の 3 点です。

- AI Runtime（サーバーレス GPU）の A10 1 枚で、どのくらいの速さで合成できるか
- 最新の Databricks AI 環境に、何を足せば動くか
- Model Serving のエンドポイントにどう載せたか、そこで何が起きたか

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
| モデル | `Aratako/Irodori-TTS-v5-Small` @ `3cb234a8`、コード @ `8761685d` |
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

## Model Serving にデプロイする

TTS は vLLM の OpenAI 互換サーバーに載らないので、MLflow の PyFunc として登録しました。リクエストは `params_json` という JSON 文字列 1 列にまとめ、上流の `SamplingRequest` の項目をそのまま渡せるようにしています。

登録には `env_pack="databricks_model_serving"` を使います。AI Runtime の run の環境をそのままエンドポイントに持ち込むので、Serving 側で torch などを組み直す必要がありません。

```python
info = mlflow.pyfunc.log_model(name="irodori_tts_v5_small", python_model="serving/irodori_pyfunc.py",
                               artifacts={"hf_cache": bundle_dir}, code_paths=[...])
mlflow.register_model(info.model_uri, uc_model,
                      env_pack=EnvPackConfig(name="databricks_model_serving", install_dependencies=False))
```

重みは artifact として同梱しました。理由は「ハマりどころ」で説明します。

結果から書くと、**エンドポイントは起動しませんでした**。GPU_MEDIUM（A10）で 3 回作成し、3 回とも served entity が `DEPLOYMENT_ABORTED`、メッセージは「リソースが時間内に確保できなかった」でした。1 回目は「Uploading model artifacts」から「Provisioning resources for served entities.」に進んだまま、62 分後に失敗しています。replica のログは空で、モデルサーバーは一度も起動していません。

過去に別のモデルで「AI 環境の run から env_pack で log したモデルだけが起動しない」という事象を見ていたので、3 回目は environment 4（torch 2.10 に入れ替え）で log したモデルも試しました。結果は同じでした。つまり今回の失敗は、モデルや環境の違いではなく、GPU を確保する段階で起きています。同じ日に同じワークスペースで検証した別のモデルも、GPU_MEDIUM の確保で同じ失敗をしていました。製品の不具合とは断定できず、時間帯やワークスペースの GPU の空き状況による可能性が高いと考えています。

なお、登録したモデルそのものは、Hub にアクセスしない別プロセスで読み込み、音声を生成できることを登録前に確かめています。

## ハマりどころと回避策

### tensorboard と protobuf
codec の dacvae が読み込む descript-audiotools は、import した時点で `torch.utils.tensorboard` を使います。最新の tensorboard を入れると、今度は「protobuf の生成コード 6.33.6 に対して実行環境が 6.33.5 で古い」というエラーで止まりました。AI v6 の protobuf を上げると MLflow や databricks-sdk に影響しかねないので、tensorboard を 2.20.0 に固定して回避しました。

### torchaudio が TorchCodec を要求する
声のクローンと continuation だけが `TorchCodec is required` で失敗しました。torchaudio 2.11 はファイルの読み込みを TorchCodec に任せるためです。上流のコードには soundfile へのフォールバックがありますが、`RuntimeError` のときしか発動しません。TorchCodec と FFmpeg を足す代わりに、ラッパー側で `ImportError` を `RuntimeError` に読み替えて、上流のフォールバックを効かせました。

### Hugging Face の匿名ダウンロード上限
検証中、AI Runtime のログに「この IP から未ログインで大量にダウンロードされているので、上限に達すると制限する」という警告が出ました。サーバーレス GPU の送信元 IP はほかの利用者と共有されることがあるので、トークンなしのダウンロードはいつ制限されてもおかしくありません。

そこで Serving のモデルには、モデル・codec・透かしモデルを固定した版で取得し、合計約 5.25 GB を artifact として同梱しました。エンドポイントは `HF_HUB_OFFLINE=1` で読み込みます。登録の前に、空のキャッシュとオフライン設定の別プロセスでモデルを読み込み、音声が生成できることを確かめています。透かしの SilentCipher は、実行時に Hub から自分のモデルを取りに行くので、同梱から漏れやすい点に注意が必要です。

## 計測結果のまとめ

AI Runtime（A10G x1、fp32、`databricks_ai_v6`）で、30〜40 字の日本語 12 文を固定の caption と seed で合成しました。runtime は内部で呼び出しを直列化するため、並列度 N は「N 件を 1 回のバッチにまとめる」形で測っています。

| 1 バッチの件数 | req/s | レイテンシ p50 / p95 | RTFx | エラー率 |
|---|---|---|---|---|
| 1 | 0.59 | 1.42 / 1.44 秒 | 3.3 | 0 |
| 4 | 1.30 | 3.09 / 3.12 秒 | 7.1 | 0 |
| 16 | 1.41 | 11.32 / 11.32 秒 | 7.8 | 0 |

件数 1 の req/s と RTFx には、CER を測るための書き起こし時間も含まれます。バッチを 4 件にするとスループットは約 2 倍になり、16 件ではほとんど伸びませんでした。A10 では 4〜8 件あたりが目安になりそうです。12 文の書き起こし CER の平均は 1.9% でした。

Model Serving は、エンドポイントが READY にならなかったため計測できていません。

## まとめ

Irodori-TTS v5-Small は、最新の Databricks AI 環境の A10 1 枚で、torch を入れ替えずに動きました。Model Serving は GPU の確保に失敗して起動まで確認できなかったので、再挑戦の結果は別途追記する予定です。1 文あたり約 1.4 秒、リアルタイムの 3 倍以上の速さで合成でき、声の設計・クローン・continuation のどれも書き起こしは原文と一致しました。

日本語の音声エージェントの読み上げや、資料のナレーション生成に向いていそうです。一方で、声質や感情表現の品質、長い文章を continuation でつないだときの自然さ、業務で使う専門用語の読みは、まだ確かめていません。声のクローンを使うときは、本人の同意を得たうえで利用してください。
